# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""
Implementation of Cox's proportional hazards model.
"""

import numbers
from typing import NamedTuple
import warnings

import numpy as np
from scipy.linalg import solve
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_array, check_is_fitted, validate_data

from .._dataframe import ensure_eager_dataframe
from .._docstrings import append_cumulative_hazard_example, append_survival_function_example
from ..base import SurvivalAnalysisMixin
from ..functions import StepFunction
from ..nonparametric import _compute_counts
from ..util import _argsort_descending, check_array_survival

__all__ = ["CoxPHSurvivalAnalysis"]


class _TimeGroups(NamedTuple):
    """Index arrays describing the groups of samples sharing a unique time.

    The grouping only depends on the times, which must be sorted in
    descending order; the event counts in `events_per_group` are derived
    from the event indicator passed alongside the times.

    Attributes
    ----------
    group_starts : ndarray, shape=(n_groups,)
        Index of the first sample of each unique-time group.

    group_sizes : ndarray, shape=(n_groups,)
        Number of samples per group.

    group_ends : ndarray, shape=(n_groups,)
        Index of the last sample of each group.

    events_per_group : ndarray, shape=(n_groups,), dtype=np.intp
        Number of events per group.
    """

    group_starts: np.ndarray
    group_sizes: np.ndarray
    group_ends: np.ndarray
    events_per_group: np.ndarray

    @classmethod
    def from_sorted_survival_data(cls, time, event):
        """Derive the group boundaries and event counts from survival data sorted in descending time order.

        Parameters
        ----------
        time : ndarray, shape=(n_samples,)
            Event/censoring times, sorted in descending order.

        event : ndarray, shape=(n_samples,)
            Boolean event indicator, sorted with `time`.

        Returns
        -------
        _TimeGroups
            The group boundaries and event counts; see `_TimeGroups`.
        """
        n_samples = time.shape[0]
        starts_new_group = np.empty(n_samples, dtype=bool)
        starts_new_group[0] = True
        starts_new_group[1:] = time[1:] != time[:-1]
        group_starts = np.flatnonzero(starts_new_group)
        group_sizes = np.diff(group_starts, append=n_samples)
        group_ends = group_starts + group_sizes - 1
        events_per_group = np.add.reduceat(event, group_starts, dtype=np.intp)
        return cls(group_starts, group_sizes, group_ends, events_per_group)


class _EfronTies(NamedTuple):
    """Index arrays shared by the Efron loss, gradient, and Hessian.

    Attributes
    ----------
    group_starts : ndarray, shape=(n_groups,)
        Index of the first sample of each unique-time group.

    group_sizes : ndarray, shape=(n_groups,)
        Number of samples per group.

    group_ends : ndarray, shape=(n_groups,)
        Index of the last sample of each group.

    group_has_events : ndarray, shape=(n_groups,)
        Boolean mask of groups that contain at least one event.

    ``n_event_groups`` is the number of groups containing at least one event.

    tie_counts : ndarray, shape=(n_event_groups,)
        Number of events of each group that contains events.

    event_block_starts : ndarray, shape=(n_event_groups,)
        Index of the first event term of each group in the concatenated list
        of event terms.

    efron_fraction : ndarray, shape=(n_total_events,)
        ``rank / tie_count`` where rank is the zero-based position of an event
        term within its tied group.
    """

    group_starts: np.ndarray
    group_sizes: np.ndarray
    group_ends: np.ndarray
    group_has_events: np.ndarray
    tie_counts: np.ndarray
    event_block_starts: np.ndarray
    efron_fraction: np.ndarray

    @classmethod
    def from_sorted_survival_data(cls, time, event):
        """Derive the index arrays from survival data sorted in descending time order.

        Parameters
        ----------
        time : ndarray, shape=(n_samples,)
            Event/censoring times, sorted in descending order.

        event : ndarray, shape=(n_samples,)
            Boolean event indicator, sorted with `time`.

        Returns
        -------
        _EfronTies
            The index arrays needed to expand Efron's tied-event terms.
        """
        groups = _TimeGroups.from_sorted_survival_data(time, event)
        group_has_events = groups.events_per_group > 0
        tie_counts = groups.events_per_group[group_has_events]
        block_starts = np.cumsum(tie_counts) - tie_counts  # exclusive prefix sum: start offset of each block
        group_of_event = np.repeat(
            np.arange(tie_counts.size), tie_counts
        )  # index of the tie-group each event belongs to
        tie_rank = np.arange(tie_counts.sum()) - block_starts[group_of_event]
        efron_fraction = tie_rank / tie_counts[group_of_event]
        return cls(
            group_starts=groups.group_starts,
            group_sizes=groups.group_sizes,
            group_ends=groups.group_ends,
            group_has_events=group_has_events,
            tie_counts=tie_counts,
            event_block_starts=block_starts,
            efron_fraction=efron_fraction,
        )


def _rescaled_risk_scores(linear_predictor):
    """Return ``exp(linear_predictor)`` shifted by its maximum.

    The global shift prevents overflow when linear predictors are large. It is
    only used in ratios, where the shift cancels exactly; logarithms are formed
    from `linear_predictor` directly instead. Scores that underflow to zero are
    floored at the smallest positive normal float, so a risk set whose members
    all underflow cannot produce a division by zero. The flooring only affects
    weights that are below floating-point precision anyway.
    """
    shifted = linear_predictor - linear_predictor.max()
    risk_scores = np.exp(shifted)
    return np.maximum(risk_scores, np.finfo(risk_scores.dtype).tiny)


class BreslowEstimator:
    """
    Breslow's non-parametric estimator for the cumulative baseline hazard.

    This class is used by :class:`CoxPHSurvivalAnalysis` to estimate the
    cumulative baseline hazard and baseline survival function after the
    coefficients of the Cox model have been fitted.

    Attributes
    ----------
    cum_baseline_hazard_ : :class:`sksurv.functions.StepFunction`
        Estimated cumulative baseline hazard function.

    baseline_survival_ : :class:`sksurv.functions.StepFunction`
        Estimated baseline survival function.

    unique_times_ : ndarray, shape=(n_unique_times,)
        Unique event times.
    """

    def fit(self, linear_predictor, event, time):
        """
        Compute baseline cumulative hazard function.

        Parameters
        ----------
        linear_predictor : array-like, shape = (n_samples,)
            Linear predictor of risk: `X @ coef`.

        event : array-like, shape = (n_samples,)
            Contains binary event indicators.

        time : array-like, shape = (n_samples,)
            Contains event/censoring times.

        Returns
        -------
        object
            Fitted estimator.
        """
        risk_score = np.exp(linear_predictor)
        order = np.argsort(time, kind="mergesort")
        risk_score = risk_score[order]
        uniq_times, n_events, n_at_risk, _ = _compute_counts(event, time, order)

        divisor = np.empty(n_at_risk.shape, dtype=float)
        value = np.sum(risk_score)
        divisor[0] = value
        k = 0
        for i in range(1, len(n_at_risk)):
            d = n_at_risk[i - 1] - n_at_risk[i]
            value -= risk_score[k : (k + d)].sum()
            k += d
            divisor[i] = value

        assert k == n_at_risk[0] - n_at_risk[-1]

        y = np.cumsum(n_events / divisor)
        self.cum_baseline_hazard_ = StepFunction(uniq_times, y)
        self.baseline_survival_ = StepFunction(uniq_times, np.exp(-y))
        self.unique_times_ = uniq_times
        return self

    def get_cumulative_hazard_function(self, linear_predictor):
        """
        Predict cumulative hazard function.

        Parameters
        ----------
        linear_predictor : array-like, shape = (n_samples,)
            Linear predictor of risk: `X @ coef`.

        Returns
        -------
        ndarray, shape = (n_samples,)
            Predicted cumulative hazard functions.
        """
        risk_score = np.exp(linear_predictor)
        n_samples = risk_score.shape[0]
        funcs = np.empty(n_samples, dtype=object)
        for i in range(n_samples):
            funcs[i] = StepFunction(x=self.cum_baseline_hazard_.x, y=self.cum_baseline_hazard_.y, a=risk_score[i])
        return funcs

    def get_survival_function(self, linear_predictor):
        """
        Predict survival function.

        Parameters
        ----------
        linear_predictor : array-like, shape = (n_samples,)
            Linear predictor of risk: `X @ coef`.

        Returns
        -------
        ndarray, shape = (n_samples,)
            Predicted survival functions.
        """
        risk_score = np.exp(linear_predictor)
        n_samples = risk_score.shape[0]
        funcs = np.empty(n_samples, dtype=object)
        for i in range(n_samples):
            funcs[i] = StepFunction(x=self.baseline_survival_.x, y=np.power(self.baseline_survival_.y, risk_score[i]))
        return funcs


class _CoxPHOptimizer:
    """
    Helper class for fitting the Cox proportional hazards model.

    This class computes the negative log-likelihood, its gradient, and the
    Hessian matrix for the Cox model. It is used internally by
    :class:`CoxPHSurvivalAnalysis`.

    Parameters
    ----------
    X : ndarray, shape=(n_samples, n_features)
        The feature matrix.

    event : ndarray, shape=(n_samples,)
        The event indicator.

    time : ndarray, shape=(n_samples,)
        The event/censoring times.

    alpha : ndarray, shape=(n_features,)
        The regularization parameters.

    ties : {'breslow', 'efron'}
        The method to handle tied event times.
    """

    def __init__(self, X, event, time, alpha, ties):
        # sort descending
        o = _argsort_descending(time)
        self.x = X[o, :]
        self.event = event[o].astype(bool)
        self.time = time[o]
        self.alpha = alpha
        self.no_alpha = np.all(self.alpha < np.finfo(self.alpha.dtype).eps)
        self._is_breslow = ties == "breslow"
        if self._is_breslow:
            groups = _TimeGroups.from_sorted_survival_data(self.time, self.event)
            self._group_sizes = groups.group_sizes
            self._group_ends = groups.group_ends
            self._events_per_group = groups.events_per_group
        else:
            self._ties = _EfronTies.from_sorted_survival_data(self.time, self.event)

    def _linear_predictor(self, w, offset=0):
        linear_predictor = offset + np.dot(self.x, w)
        if not np.isfinite(linear_predictor).all():  # pragma: no cover
            raise ValueError("linear predictor contains non-finite values")
        return linear_predictor

    def nlog_likelihood(self, w):
        """
        Compute negative partial log-likelihood.

        Parameters
        ----------
        w : array, shape = (n_features,)
            Estimate of coefficients.

        Returns
        -------
        float
            Average negative partial log-likelihood.
        """
        n_samples = self.x.shape[0]
        linear_predictor = self._linear_predictor(w)

        if self._is_breslow:
            loss = self._nll_breslow(linear_predictor)
        else:
            loss = self._nll_efron(linear_predictor)

        # add regularization term to log-likelihood
        return loss + np.sum(self.alpha * np.square(w)) / (2.0 * n_samples)

    def _nll_breslow(self, linear_predictor):
        n_samples = linear_predictor.shape[0]

        # Running log-sum-exp of linear predictor at each unique time.
        # The risk set at a unique time is the prefix of descending-time samples.
        log_risk_set = np.logaddexp.accumulate(linear_predictor)[self._group_ends]

        group_has_events = self._events_per_group > 0
        loss = np.sum(self._events_per_group[group_has_events] * log_risk_set[group_has_events]) / n_samples
        loss -= np.sum(linear_predictor[self.event]) / n_samples

        return loss

    def _nll_efron(self, linear_predictor):
        n_samples = linear_predictor.shape[0]
        ties = self._ties
        group_has_events = ties.group_has_events

        # log S_t: running log-sum-exp of linear predictor at each unique time.
        # The risk set at a unique time is the prefix of descending-time samples.
        log_risk_set = np.logaddexp.accumulate(linear_predictor)[ties.group_ends]
        # log D_t: log-sum-exp of linear predictor over the tied events of each unique-time group,
        # `-inf` for groups without events, filtered below.
        log_tied_event_risk = np.logaddexp.reduceat(np.where(self.event, linear_predictor, -np.inf), ties.group_starts)

        # r_t = D_t / S_t: D_t <= S_t, so the ratio is at most 1 up to rounding
        # clip to guard against slight numerical differences in `accumulate` vs `reduceat` above,
        # so that the `log1p` argument stays in `(-1, 0]`.
        tied_event_risk_set_share = np.exp(
            np.clip(
                log_tied_event_risk[group_has_events] - log_risk_set[group_has_events],
                -np.inf,
                0.0,
            )
        )

        # d_t * log S_t + Σ_{k=0}^{d_t-1} log(1 - (k/d_t) * r_t)
        # equivalent to log ∏_{k=0}^{d_t-1}(S_t - (k/d_t) * D_t)
        log_denominator = np.repeat(log_risk_set[group_has_events], ties.tie_counts)
        log_denominator += np.log1p(-ties.efron_fraction * np.repeat(tied_event_risk_set_share, ties.tie_counts))

        return (log_denominator.sum() - linear_predictor[self.event].sum()) / n_samples

    def update(self, w, offset=0):
        """Compute gradient and Hessian matrix with respect to `w`."""

        # inputs are sorted by time in descending order
        x = self.x
        linear_predictor = self._linear_predictor(w, offset)

        if self._is_breslow:
            gradient, hessian = self._update_breslow(x, linear_predictor)
        else:
            gradient, hessian = self._update_efron(x, linear_predictor)

        if not self.no_alpha:
            inv_n_samples = 1.0 / x.shape[0]
            gradient += self.alpha * inv_n_samples * w
            hessian[np.diag_indices_from(hessian)] += self.alpha * inv_n_samples

        self.gradient = gradient
        self.hessian = hessian

    def _update_breslow(self, x, linear_predictor):
        n_samples = x.shape[0]
        inv_n_samples = 1.0 / n_samples

        risk_scores = _rescaled_risk_scores(linear_predictor)
        group_sizes = self._group_sizes
        group_ends = self._group_ends
        events_per_group = self._events_per_group

        risk_set_sum = np.cumsum(risk_scores)[group_ends]
        risk_scores_x = risk_scores[:, np.newaxis] * x
        risk_set_x_sum = np.cumsum(risk_scores_x, axis=0)[group_ends]

        # swap order of sums such that each subject j collects a weight
        # cumulative_weight_j = Σ_{i : t_i ≤ t_j} events_per_group_i / [Σ_{k : t_k ≥ t_i} exp(x_k * w)]
        group_has_events = events_per_group > 0
        event_to_risk_ratio = np.zeros_like(risk_set_sum)
        event_to_risk_ratio[group_has_events] = events_per_group[group_has_events] / risk_set_sum[group_has_events]
        # cumulative sum ordered by ascending time
        cumulative_weight_by_group = np.cumsum(event_to_risk_ratio[::-1])[::-1]
        # expand to match number of samples
        cumulative_weight = np.repeat(cumulative_weight_by_group, group_sizes)
        weighted_risk_scores = risk_scores * cumulative_weight

        gradient = (x.T @ weighted_risk_scores - x[self.event].sum(axis=0)) * inv_n_samples

        hessian = (x * weighted_risk_scores[:, np.newaxis]).T @ x
        risk_set_mean_x = risk_set_x_sum[group_has_events] / risk_set_sum[group_has_events, np.newaxis]
        risk_set_mean_x *= np.sqrt(events_per_group[group_has_events])[:, np.newaxis]
        hessian = (hessian - risk_set_mean_x.T @ risk_set_mean_x) * inv_n_samples

        return gradient, hessian

    def _update_efron(self, x, linear_predictor):
        n_samples = x.shape[0]
        inv_n_samples = 1.0 / n_samples
        ties = self._ties
        group_has_events = ties.group_has_events
        tie_counts = ties.tie_counts

        risk_scores = _rescaled_risk_scores(linear_predictor)
        efron_fraction = ties.efron_fraction.astype(risk_scores.dtype, copy=False)

        # S_t: running sum of risk scores at each unique time
        # Σ_{k : t_k ≥ t} exp(x_k * w)
        risk_set_sum = np.cumsum(risk_scores)[ties.group_ends]
        risk_scores_x = risk_scores[:, np.newaxis] * x
        # Sx_t = Σ_{k : t_k ≥ t} exp(x_k * w) * x_k
        risk_set_x_sum = np.cumsum(risk_scores_x, axis=0)[ties.group_ends]
        risk_scores_events = risk_scores[self.event]
        risk_scores_x_events = risk_scores_x[self.event]
        # D_t: sum of risk scores of the events occurring at unique time t
        # (one value per group with at least one event)
        tied_event_risk_sum = np.add.reduceat(risk_scores_events, ties.event_block_starts)
        # Dx_t = Σ_{k : t_k = t ∧ δ_k = 1} exp(x_k * w) * x_k
        tied_event_risk_x_sum = np.add.reduceat(risk_scores_x_events, ties.event_block_starts, axis=0)

        # w_{t,j} = S_t - (j / d_t) * D_t: j-th term of denominator of Efron's partial likelihood
        # j = 0, …, d_t - 1
        efron_denominator = np.repeat(risk_set_sum[group_has_events], tie_counts)
        efron_denominator -= efron_fraction * np.repeat(tied_event_risk_sum, tie_counts)

        # sum over values within each event group:
        # Σ_j 1/w_{t,j} and Σ_j (j/d_t)/w_{t,j}
        sum_inverse_denominator = np.add.reduceat(1.0 / efron_denominator, ties.event_block_starts)
        sum_fraction_over_denominator = np.add.reduceat(efron_fraction / efron_denominator, ties.event_block_starts)

        event_covariates = x[self.event]
        # for each event time t:
        # Σ_{j=0}^{d_t-1} (1 / w_{t,j}) * Sx_t - Σ_{j=0}^{d_t-1} (1 / w_{t,j}) * (j / d_t) * Dx_t
        gradient_term_by_event_group = (
            sum_inverse_denominator[:, np.newaxis] * risk_set_x_sum[group_has_events]
            - sum_fraction_over_denominator[:, np.newaxis] * tied_event_risk_x_sum
        )
        gradient = (gradient_term_by_event_group.sum(axis=0) - event_covariates.sum(axis=0)) * inv_n_samples

        # for the j-th Efron fractional sub-term of event-time group t:
        # M_{t,j} = (1 / w_{t,j}) * Sx_t - (1 / w_{t,j}) * (j / d_t) * Dx_t
        mean_covariate_by_event_term = np.repeat(risk_set_x_sum[group_has_events], tie_counts, axis=0)
        mean_covariate_by_event_term -= efron_fraction[:, np.newaxis] * np.repeat(
            tied_event_risk_x_sum, tie_counts, axis=0
        )
        mean_covariate_by_event_term /= efron_denominator[:, np.newaxis]
        # sum over event-time/sub-term rows, result at entry [p,q] = Σ_t Σ_{j=0}^{d_t-1} [M_{t,j,p} * M_{t,j,q}]
        mean_covariate_outer_sum = mean_covariate_by_event_term.T @ mean_covariate_by_event_term

        # term for risk-set sum with entry [p,q]
        # = Σ_t Σ_{j=0}^{d_t-1} Σ_{k : t_k ≥ t} (1 / w_{t,j}) * exp(x_k * w) * x_{k,p} * x_{k,q}
        inverse_denominator_by_group = np.zeros_like(risk_set_sum)
        inverse_denominator_by_group[group_has_events] = sum_inverse_denominator
        cumulative_inverse_denominator_by_group = np.cumsum(inverse_denominator_by_group[::-1])[::-1]
        inverse_denominator_weight = np.repeat(cumulative_inverse_denominator_by_group, ties.group_sizes)
        hessian_risk_set_term = (x * (risk_scores * inverse_denominator_weight)[:, np.newaxis]).T @ x

        # term for tied-event sum with entry [p,q]
        # = Σ_t Σ_{j=0}^{d_t-1} Σ_{k : t_k = t ∧ δ_k = 1}
        #   (1 / w_{t,j}) * (j / d_t) * exp(x_k * w) * x_{k,p} * x_{k,q}
        fraction_weight_by_event = np.repeat(sum_fraction_over_denominator, tie_counts)
        hessian_event_term = (
            event_covariates * (risk_scores_events * fraction_weight_by_event)[:, np.newaxis]
        ).T @ event_covariates

        hessian = (hessian_risk_set_term - hessian_event_term - mean_covariate_outer_sum) * inv_n_samples

        return gradient, hessian


class _VerboseReporter:
    """
    Helper class to report optimization progress.

    This class is used by :class:`CoxPHSurvivalAnalysis` to print
    optimization progress depending on the verbosity level.

    Parameters
    ----------
    verbose : int
        The verbosity level.
    """

    def __init__(self, verbose):
        self.verbose = verbose

    def end_max_iter(self, i):
        if self.verbose > 0:
            print(f"iter {i + 1:>6d}: reached maximum number of iterations. Stopping.")

    def end_converged(self, i):
        if self.verbose > 0:
            print(f"iter {i + 1:>6d}: optimization converged")

    def update(self, i, delta, loss_new):
        if self.verbose > 2:
            print(f"iter {i + 1:>6d}: update = {delta}")
        if self.verbose > 1:
            print(f"iter {i + 1:>6d}: loss = {loss_new:.10f}")

    def step_halving(self, i, loss):
        if self.verbose > 1:
            print(f"iter {i:>6d}: loss increased, performing step-halving. loss = {loss:.10f}")


class CoxPHSurvivalAnalysis(BaseEstimator, SurvivalAnalysisMixin):
    """
    The Cox proportional hazards model, also known as Cox regression.

    This model is a semi-parametric model that can be used to model the
    relationship between a set of features and the time to an event.
    The model is fitted by maximizing the partial likelihood
    using Newton-Raphson optimization.

    There are two possible choices for handling tied event times.
    The default is Breslow's method, which considers each of the
    events at a given time as distinct. Efron's method is more
    accurate if there are a large number of ties. When the number
    of ties is small, the estimated coefficients by Breslow's and
    Efron's method are quite close.

    See [1]_, [2]_, [3]_ for further description.

    Parameters
    ----------
    alpha : float or ndarray, shape = (n_features,), optional, default: 0
        Regularization parameter for ridge regression penalty.
        If a single float, the same penalty is used for all features.
        If an array, there must be one penalty for each feature.
        If you want to include a subset of features without penalization,
        set the corresponding entries to 0.

    ties : {'breslow', 'efron'}, optional, default: 'breslow'
        The method to handle tied event times. If there are
        no tied event times, all the methods are equivalent.

    n_iter : int, optional, default: 100
        The maximum number of iterations taken for the solver to converge.

    tol : float, optional, default: 1e-9
        Convergence criterion based on the negative log-likelihood::

            |1 - (new neg. log-likelihood / old neg. log-likelihood)| < tol

        If the condition is not satisfied before `n_iter` iterations,
        a `ConvergenceWarning` is raised.

    verbose : int, optional, default: 0
        Specifies the amount of additional debug information
        during optimization.

    Attributes
    ----------
    coef_ : ndarray, shape = (n_features,)
        Coefficients of the model.

    cum_baseline_hazard_ : :class:`sksurv.functions.StepFunction`
        Estimated baseline cumulative hazard function.

    baseline_survival_ : :class:`sksurv.functions.StepFunction`
        Estimated baseline survival function.

    n_features_in_ : int
        Number of features seen during ``fit``.

    feature_names_in_ : ndarray, shape = (`n_features_in_`,)
        Names of features seen during ``fit``. Defined only when `X`
        has feature names that are all strings.

    unique_times_ : ndarray, shape = (n_unique_times,)
        Unique time points.

    See Also
    --------
    sksurv.linear_model.CoxnetSurvivalAnalysis
        Cox proportional hazards model with l1 (LASSO) and l2 (ridge) penalty.

    References
    ----------
    .. [1] Cox, D. R. (1972). "Regression models and life tables (with discussion)".
           Journal of the Royal Statistical Society. Series B, 34, 187–220.
    .. [2] Breslow, N. E. (1974). "Covariance Analysis of Censored Survival Data". Biometrics, 30, 89–99.
    .. [3] Efron, B. (1977). "The Efficiency of Cox’s Likelihood Function for Censored Data".
           Journal of the American Statistical Association, 72, 557–565.
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(numbers.Real, 0, None, closed="left"), np.ndarray],
        "ties": [StrOptions({"breslow", "efron"})],
        "n_iter": [Interval(numbers.Integral, 1, None, closed="left")],
        "tol": [Interval(numbers.Real, 0, None, closed="left")],
        "verbose": ["verbose"],
    }

    def __init__(self, alpha=0, *, ties="breslow", n_iter=100, tol=1e-9, verbose=0):
        self.alpha = alpha
        self.ties = ties
        self.n_iter = n_iter
        self.tol = tol
        self.verbose = verbose

        self._baseline_model = BreslowEstimator()

    @property
    def cum_baseline_hazard_(self):
        return self._baseline_model.cum_baseline_hazard_

    @property
    def baseline_survival_(self):
        return self._baseline_model.baseline_survival_

    @property
    def unique_times_(self):
        return self._baseline_model.unique_times_

    def fit(self, X, y):
        """
        Fit the model to the given data.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_features)
            Data matrix.

        y : structured array, shape = (n_samples,)
            A structured array with two fields. The first field is a boolean
            where ``True`` indicates an event and ``False`` indicates right-censoring.
            The second field is a float with the time of event or time of censoring.

        Returns
        -------
        object
            Fitted estimator.
        """
        self._validate_params()

        X = validate_data(self, ensure_eager_dataframe(X), ensure_min_samples=2, dtype=np.float64)
        event, time = check_array_survival(X, y)

        if isinstance(self.alpha, numbers.Real | numbers.Integral):
            alphas = np.empty(X.shape[1], dtype=float)
            alphas[:] = self.alpha
        else:
            alphas = self.alpha

        alphas = check_array(alphas, ensure_2d=False, ensure_min_samples=0, estimator=self, input_name="alpha")
        if np.any(alphas < 0):
            raise ValueError(f"alpha must be positive, but was {self.alpha!r}")
        if alphas.shape[0] != X.shape[1]:
            raise ValueError(f"Length alphas ({alphas.shape[0]}) must match number of features ({X.shape[1]}).")

        optimizer = _CoxPHOptimizer(X, event, time, alphas, self.ties)

        verbose_reporter = _VerboseReporter(self.verbose)
        w = np.zeros(X.shape[1])
        w_prev = w
        i = 0
        loss = float("inf")
        while True:
            if i >= self.n_iter:
                verbose_reporter.end_max_iter(i)
                warnings.warn(
                    ("Optimization did not converge: Maximum number of iterations has been exceeded."),
                    stacklevel=2,
                    category=ConvergenceWarning,
                )
                break

            optimizer.update(w)
            delta = solve(
                optimizer.hessian, optimizer.gradient, overwrite_a=False, overwrite_b=False, check_finite=False
            )

            if not np.all(np.isfinite(delta)):
                raise ValueError("search direction contains NaN or infinite values")

            w_new = w - delta
            loss_new = optimizer.nlog_likelihood(w_new)
            verbose_reporter.update(i, delta, loss_new)
            if loss_new > loss:
                # perform step-halving if negative log-likelihood does not decrease
                w = (w_prev + w) / 2
                loss = optimizer.nlog_likelihood(w)
                verbose_reporter.step_halving(i, loss)
                i += 1
                continue

            w_prev = w
            w = w_new

            res = np.abs(1 - (loss_new / loss))
            if res < self.tol:
                verbose_reporter.end_converged(i)
                break

            loss = loss_new
            i += 1

        self.coef_ = w
        self._baseline_model.fit(np.dot(X, self.coef_), event, time)
        return self

    def predict(self, X):
        """
        Predict risk scores.

        The risk score is the linear predictor of the model,
        computed as the dot product of the input features `X` and the
        estimated coefficients `coef_`. A higher score indicates a
        higher risk of experiencing the event.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_features)
            Data matrix.

        Returns
        -------
        ndarray, shape = (n_samples,)
            Predicted risk scores.
        """
        check_is_fitted(self, "coef_")

        X = validate_data(self, ensure_eager_dataframe(X), reset=False)

        return np.dot(X, self.coef_)

    @append_cumulative_hazard_example(estimator_mod="linear_model", estimator_class="CoxPHSurvivalAnalysis")
    def predict_cumulative_hazard_function(self, X, return_array=False):
        r"""
        Predict cumulative hazard function.

        The cumulative hazard function for an individual
        with feature vector :math:`x` is defined as

        .. math::

            H(t \mid x) = \exp(x^\top \beta) H_0(t) ,

        where :math:`H_0(t)` is the baseline hazard function,
        estimated by Breslow's estimator.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_features)
            Data matrix.

        return_array : bool, default: False
            Whether to return a single array of cumulative hazard values
            or a list of step functions.

            If `False`, a list of :class:`sksurv.functions.StepFunction`
            objects is returned.

            If `True`, a 2d-array of shape `(n_samples, n_unique_times)` is
            returned, where `n_unique_times` is the number of unique
            event times in the training data. Each row represents the cumulative
            hazard function of an individual evaluated at `unique_times_`.

        Returns
        -------
        ndarray
            If `return_array` is `False`, an array of `n_samples`
            :class:`sksurv.functions.StepFunction` instances is returned.

            If `return_array` is `True`, a numeric array of shape
            `(n_samples, n_unique_times_)` is returned.

        Examples
        --------
        """
        return self._predict_cumulative_hazard_function(self._baseline_model, self.predict(X), return_array)

    @append_survival_function_example(estimator_mod="linear_model", estimator_class="CoxPHSurvivalAnalysis")
    def predict_survival_function(self, X, return_array=False):
        r"""
        Predict survival function.

        The survival function for an individual
        with feature vector :math:`x` is defined as

        .. math::

            S(t \mid x) = S_0(t)^{\exp(x^\top \beta)} ,

        where :math:`S_0(t)` is the baseline survival function,
        estimated by Breslow's estimator.

        Parameters
        ----------
        X : array-like, shape = (n_samples, n_features)
            Data matrix.

        return_array : bool, default: False
            Whether to return a single array of survival probabilities
            or a list of step functions.

            If `False`, a list of :class:`sksurv.functions.StepFunction`
            objects is returned.

            If `True`, a 2d-array of shape `(n_samples, n_unique_times)` is
            returned, where `n_unique_times` is the number of unique
            event times in the training data. Each row represents the survival
            function of an individual evaluated at `unique_times_`.

        Returns
        -------
        ndarray
            If `return_array` is `False`, an array of `n_samples`
            :class:`sksurv.functions.StepFunction` instances is returned.

            If `return_array` is `True`, a numeric array of shape
            `(n_samples, n_unique_times_)` is returned.

        Examples
        --------
        """
        return self._predict_survival_function(self._baseline_model, self.predict(X), return_array)
