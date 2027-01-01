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
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import _safe_indexing
from sklearn.utils._indexing import _get_column_indices
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_array, check_is_fitted, validate_data

from .._dataframe import ensure_eager_dataframe
from .._docstrings import append_cumulative_hazard_example, append_survival_function_example
from ..base import SurvivalAnalysisMixin
from ..functions import StepFunction
from ..nonparametric import _compute_counts
from ..util import _argsort_descending, check_array_survival

__all__ = ["CoxPHSurvivalAnalysis"]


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
        self.event = event[o]
        self.time = time[o]
        self.alpha = alpha
        self.no_alpha = np.all(self.alpha < np.finfo(self.alpha.dtype).eps)
        self._is_breslow = ties == "breslow"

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
        time = self.time
        n_samples = self.x.shape[0]
        breslow = self._is_breslow
        xw = np.dot(self.x, w)

        loss = 0
        risk_set = 0
        k = 0
        while k < n_samples:
            ti = time[k]
            numerator = 0
            n_events = 0
            risk_set2 = 0
            while k < n_samples and ti == time[k]:
                if self.event[k]:
                    numerator += xw[k]
                    risk_set2 += np.exp(xw[k])
                    n_events += 1
                else:
                    risk_set += np.exp(xw[k])
                k += 1

            if n_events > 0:
                if breslow:
                    risk_set += risk_set2
                    loss -= (numerator - n_events * np.log(risk_set)) / n_samples
                else:
                    numerator /= n_events
                    for _ in range(n_events):
                        risk_set += risk_set2 / n_events
                        loss -= (numerator - np.log(risk_set)) / n_samples

        # add regularization term to log-likelihood
        return loss + np.sum(self.alpha * np.square(w)) / (2.0 * n_samples)

    def update(self, w, offset=0):
        """Compute gradient and Hessian matrix with respect to `w`."""
        time = self.time
        x = self.x
        breslow = self._is_breslow
        exp_xw = np.exp(offset + np.dot(x, w))
        n_samples, n_features = x.shape

        gradient = np.zeros((1, n_features), dtype=w.dtype)
        hessian = np.zeros((n_features, n_features), dtype=w.dtype)

        inv_n_samples = 1.0 / n_samples
        risk_set = 0
        risk_set_x = np.zeros((1, n_features), dtype=w.dtype)
        risk_set_xx = np.zeros((n_features, n_features), dtype=w.dtype)
        k = 0
        # iterate time in descending order
        while k < n_samples:
            ti = time[k]
            n_events = 0
            numerator = 0
            risk_set2 = 0
            risk_set_x2 = np.zeros_like(risk_set_x)
            risk_set_xx2 = np.zeros_like(risk_set_xx)
            while k < n_samples and ti == time[k]:
                # preserve 2D shape of row vector
                xk = x[k : k + 1]

                # outer product
                xx = np.dot(xk.T, xk)

                if self.event[k]:
                    numerator += xk
                    risk_set2 += exp_xw[k]
                    risk_set_x2 += exp_xw[k] * xk
                    risk_set_xx2 += exp_xw[k] * xx
                    n_events += 1
                else:
                    risk_set += exp_xw[k]
                    risk_set_x += exp_xw[k] * xk
                    risk_set_xx += exp_xw[k] * xx
                k += 1

            if n_events > 0:
                if breslow:
                    risk_set += risk_set2
                    risk_set_x += risk_set_x2
                    risk_set_xx += risk_set_xx2

                    z = risk_set_x / risk_set
                    gradient -= (numerator - n_events * z) * inv_n_samples

                    a = risk_set_xx / risk_set
                    # outer product
                    b = np.dot(z.T, z)

                    hessian += n_events * (a - b) * inv_n_samples
                else:
                    numerator /= n_events
                    for _ in range(n_events):
                        risk_set += risk_set2 / n_events
                        risk_set_x += risk_set_x2 / n_events
                        risk_set_xx += risk_set_xx2 / n_events

                        z = risk_set_x / risk_set
                        gradient -= (numerator - z) * inv_n_samples

                        a = risk_set_xx / risk_set
                        # outer product
                        b = np.dot(z.T, z)

                        hessian += (a - b) * inv_n_samples

        if not self.no_alpha:
            gradient += self.alpha * inv_n_samples * w

            diag_idx = np.diag_indices(n_features)
            hessian[diag_idx] += self.alpha * inv_n_samples

        self.gradient = gradient.ravel()
        self.hessian = hessian


class _StratifiedCoxPHOptimizer:
    """
    Combine one :class:`_CoxPHOptimizer` per stratum.

    The partial log-likelihood of a stratified Cox model is the sum
    of the partial log-likelihoods of the individual strata.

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

    strata : dict
        Maps each stratum to the row indices of its samples.
    """

    def __init__(self, X, event, time, alpha, ties, strata):
        # Every optimizer averages over its own samples, the weights turn this into
        # an average over all samples. Every optimizer also adds the penalty,
        # dividing alpha by the number of strata ensures it is counted only once.
        self.weights = [len(idx) / X.shape[0] for idx in strata.values()]
        self.optimizers = [
            _CoxPHOptimizer(X[idx], event[idx], time[idx], alpha / len(strata), ties) for idx in strata.values()
        ]

    def nlog_likelihood(self, w):
        """Compute negative partial log-likelihood with respect to `w`."""
        return sum(f * opt.nlog_likelihood(w) for f, opt in zip(self.weights, self.optimizers))

    def update(self, w):
        """Compute gradient and Hessian matrix with respect to `w`."""
        for opt in self.optimizers:
            opt.update(w)
        self.gradient = sum(f * opt.gradient for f, opt in zip(self.weights, self.optimizers))
        self.hessian = sum(f * opt.hessian for f, opt in zip(self.weights, self.optimizers))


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

    strata : str, int, array-like of str or int, or None, optional, default: None
        Names (dataframes only) or indices of the columns in `X` that define
        the strata. Samples are only compared to samples in the same stratum,
        and each stratum has its own baseline hazard function, whereas
        coefficients are shared. Columns in `strata` are not used as features.

    Attributes
    ----------
    coef_ : ndarray, shape = (n_features,)
        Coefficients of the model. Columns in `strata` do not have a coefficient.

    cum_baseline_hazard_ : :class:`sksurv.functions.StepFunction` or dict
        Estimated baseline cumulative hazard function.
        If `strata` is set, a dict with one function for each stratum.
        Keys are the values of the strata column, or tuples of values
        if there are multiple strata columns.

    baseline_survival_ : :class:`sksurv.functions.StepFunction` or dict
        Estimated baseline survival function.
        If `strata` is set, a dict with one function for each stratum.

    n_features_in_ : int
        Number of features seen during ``fit``.

    feature_names_in_ : ndarray, shape = (`n_features_in_`,)
        Names of features seen during ``fit``. Defined only when `X`
        has feature names that are all strings.

    unique_times_ : ndarray, shape = (n_unique_times,) or dict
        Unique time points.
        If `strata` is set, a dict with one array for each stratum.

    See Also
    --------
    sksurv.linear_model.CoxnetSurvivalAnalysis
        Cox proportional hazards model with l1 (LASSO) and l2 (ridge) penalty.

    Notes
    -----
    If `strata` is set, each stratum has its own follow-up period, and survival
    and cumulative hazard functions are unknown after the last time point in
    a stratum. Evaluating a predicted :class:`sksurv.functions.StepFunction`
    at a later time raises an error, and the corresponding values are NaN
    if ``return_array=True``. Therefore, metrics that evaluate predictions at
    specific time points, such as :func:`sksurv.metrics.brier_score` and
    :func:`sksurv.metrics.integrated_brier_score`, should only use times
    up to the end of the stratum with the shortest follow-up (see Examples).
    When using cross-validation, this time can differ between folds.

    Risk scores returned by :meth:`predict` do not include differences between
    strata, because those are part of the baseline hazard functions. Hence, metrics
    based on risk scores, such as the concordance index returned by :meth:`score`,
    should be interpreted with care if they compare samples from different strata.

    References
    ----------
    .. [1] Cox, D. R. (1972). "Regression models and life tables (with discussion)".
           Journal of the Royal Statistical Society. Series B, 34, 187–220.
    .. [2] Breslow, N. E. (1974). "Covariance Analysis of Censored Survival Data". Biometrics, 30, 89–99.
    .. [3] Efron, B. (1977). "The Efficiency of Cox’s Likelihood Function for Censored Data".
           Journal of the American Statistical Association, 72, 557–565.

    Examples
    --------
    Fit a model with a separate baseline hazard function for each cell type.

    >>> import numpy as np
    >>> from sksurv.datasets import load_veterans_lung_cancer
    >>> from sksurv.linear_model import CoxPHSurvivalAnalysis
    >>> from sksurv.metrics import integrated_brier_score
    >>> X, y = load_veterans_lung_cancer()
    >>> X = X[["Age_in_years", "Karnofsky_score", "Celltype"]]
    >>> estimator = CoxPHSurvivalAnalysis(strata="Celltype").fit(X, y)
    >>> sorted(estimator.baseline_survival_)
    ['adeno', 'large', 'smallcell', 'squamous']

    Compute the integrated Brier score using times that are covered by all strata.

    >>> end = min(times[-1] for times in estimator.unique_times_.values())
    >>> times = np.arange(30, end, 5)
    >>> surv_funcs = estimator.predict_survival_function(X)
    >>> estimates = np.vstack([fn(times) for fn in surv_funcs])
    >>> score = integrated_brier_score(y, y, estimates, times)

    Alternatively, assume that functions remain constant after the last time point
    in a stratum. This can be severely biased if follow-up differs between strata.

    >>> import pandas as pd
    >>> surv = estimator.predict_survival_function(X, return_array=True)
    >>> surv_filled = pd.DataFrame(surv).ffill(axis=1).to_numpy()
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(numbers.Real, 0, None, closed="left"), np.ndarray],
        "ties": [StrOptions({"breslow", "efron"})],
        "n_iter": [Interval(numbers.Integral, 1, None, closed="left")],
        "tol": [Interval(numbers.Real, 0, None, closed="left")],
        "verbose": ["verbose"],
        "strata": [str, numbers.Integral, "array-like", None],
    }

    def __init__(self, alpha=0, *, ties="breslow", n_iter=100, tol=1e-9, verbose=0, strata=None):
        self.alpha = alpha
        self.ties = ties
        self.n_iter = n_iter
        self.tol = tol
        self.verbose = verbose
        self.strata = strata

        self._baseline_model = BreslowEstimator()

    def _get_baseline_attribute(self, name):
        if isinstance(self._baseline_model, dict):
            return {key: getattr(model, name) for key, model in self._baseline_model.items()}
        return getattr(self._baseline_model, name)

    @property
    def cum_baseline_hazard_(self):
        return self._get_baseline_attribute("cum_baseline_hazard_")

    @property
    def baseline_survival_(self):
        return self._get_baseline_attribute("baseline_survival_")

    @property
    def unique_times_(self):
        return self._get_baseline_attribute("unique_times_")

    def _validate_X(self, X, reset, **kwargs):
        """Return the features and a dict with the row indices of each stratum (None without strata)."""
        X = ensure_eager_dataframe(X)
        if self.strata is None:
            return validate_data(self, X, reset=reset, **kwargs), None

        validate_data(self, X, reset=reset, skip_check_array=True)
        if not hasattr(X, "shape"):
            X = np.asarray(X, dtype=object)

        strata_idx = _get_column_indices(X, self.strata)
        feature_idx = [i for i in range(X.shape[1]) if i not in strata_idx]

        values = np.asarray(_safe_indexing(X, strata_idx, axis=1), dtype=object)
        if pd.isna(values).any():
            raise ValueError("strata must not contain missing values")

        strata = {}
        for i, row in enumerate(values):
            key = row[0] if len(row) == 1 else tuple(row)
            strata.setdefault(key, []).append(i)

        X = check_array(_safe_indexing(X, feature_idx, axis=1), estimator=self, input_name="X", **kwargs)
        return X, strata

    def _fit_baseline_model(self, risk_scores, event, time, strata):
        if strata is None:
            return BreslowEstimator().fit(risk_scores, event, time)
        return {key: BreslowEstimator().fit(risk_scores[idx], event[idx], time[idx]) for key, idx in strata.items()}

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

        X, strata = self._validate_X(X, reset=True, ensure_min_samples=2, dtype=np.float64)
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

        if strata is None:
            optimizer = _CoxPHOptimizer(X, event, time, alphas, self.ties)
        else:
            optimizer = _StratifiedCoxPHOptimizer(X, event, time, alphas, self.ties, strata)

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
        self._baseline_model = self._fit_baseline_model(np.dot(X, self.coef_), event, time, strata)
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

        X, _ = self._validate_X(X, reset=False)

        return np.dot(X, self.coef_)

    def _predict_stratified_function(self, func_name, X, return_array, initial_value):
        """Predict functions using the baseline model of each sample's stratum."""
        check_is_fitted(self, "coef_")

        X, strata = self._validate_X(X, reset=False)
        unknown = [key for key in strata if key not in self._baseline_model]
        if unknown:
            raise ValueError(f"X contains strata that were not seen during fit: {unknown}")

        risk_scores = np.dot(X, self.coef_)
        fns = np.empty(X.shape[0], dtype=object)
        for key, idx in strata.items():
            fns[idx] = getattr(self._baseline_model[key], func_name)(risk_scores[idx])

        if not return_array:
            return fns

        times = np.unique(np.concatenate(list(self.unique_times_.values())))
        # values after the last time point of a stratum are unknown
        arr = np.full((X.shape[0], times.shape[0]), np.nan)
        for i, fn in enumerate(fns):
            arr[i, times < fn.x[0]] = initial_value
            observed = (times >= fn.x[0]) & (times <= fn.x[-1])
            arr[i, observed] = fn(times[observed])
        return arr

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
            If `strata` is set, columns are the sorted unique times of all strata
            combined, and values after the last time of a sample's stratum are NaN.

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
        if self.strata is not None:
            return self._predict_stratified_function(
                "get_cumulative_hazard_function", X, return_array, initial_value=0.0
            )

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
            If `strata` is set, columns are the sorted unique times of all strata
            combined, and values after the last time of a sample's stratum are NaN.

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
        if self.strata is not None:
            return self._predict_stratified_function("get_survival_function", X, return_array, initial_value=1.0)

        return self._predict_survival_function(self._baseline_model, self.predict(X), return_array)
