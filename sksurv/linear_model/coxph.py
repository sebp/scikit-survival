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
        event = self.event
        n_samples = self.x.shape[0]
        xw = np.dot(self.x, w)

        if self._is_breslow:
            loss = self._nll_breslow(time, event, xw)
        else:
            loss = self._nll_efron(time, event, xw)

        # add regularization term to log-likelihood
        return loss + np.sum(self.alpha * np.square(w)) / (2.0 * n_samples)

    def _nll_breslow(self, time, event, xw):
        n_samples = time.shape[0]

        is_change = np.empty(n_samples, dtype=bool)
        is_change[0] = True
        is_change[1:] = time[1:] != time[:-1]
        starts_idx = np.flatnonzero(is_change)
        sizes = np.diff(np.r_[starts_idx, n_samples])
        last_idx = starts_idx + sizes - 1  # defines risk set at each unique time

        n_events = np.add.reduceat(event.astype(np.float64), starts_idx)

        risk_set = np.cumsum(np.exp(xw))[last_idx]

        event_groups = n_events > 0
        loss = np.sum(n_events[event_groups] * np.log(risk_set[event_groups])) / n_samples
        loss -= np.sum(xw[event]) / n_samples

        return loss

    def _nll_efron(self, time, event, xw):
        n_samples = time.shape[0]

        loss = 0
        risk_set = 0
        k = 0
        while k < n_samples:
            ti = time[k]
            numerator = 0
            n_events = 0
            risk_set2 = 0
            while k < n_samples and ti == time[k]:
                if event[k]:
                    numerator += xw[k]
                    risk_set2 += np.exp(xw[k])
                    n_events += 1
                else:
                    risk_set += np.exp(xw[k])
                k += 1

            if n_events > 0:
                numerator /= n_events
                for _ in range(n_events):
                    risk_set += risk_set2 / n_events
                    loss -= (numerator - np.log(risk_set)) / n_samples
        return loss

    def update(self, w, offset=0):
        """Compute gradient and Hessian matrix with respect to `w`."""

        # inputs are sorted by time in descending order
        time = self.time
        event = self.event
        x = self.x
        exp_xw = np.exp(offset + np.dot(x, w))

        if self._is_breslow:
            gradient, hessian = self._update_breslow(x, time, event, exp_xw)
        else:
            gradient, hessian = self._update_efron(x, time, event, exp_xw)

        if not self.no_alpha:
            inv_n_samples = 1.0 / x.shape[0]
            gradient += self.alpha * inv_n_samples * w
            hessian[np.diag_indices_from(hessian)] += self.alpha * inv_n_samples

        self.gradient = gradient
        self.hessian = hessian

    def _update_breslow(self, x, time, event, exp_xw):
        n_samples = x.shape[0]
        inv_n_samples = 1.0 / n_samples

        is_change = np.empty(n_samples, dtype=bool)
        is_change[0] = True
        is_change[1:] = time[1:] != time[:-1]
        starts_idx = np.flatnonzero(is_change)
        sizes = np.diff(np.r_[starts_idx, n_samples])
        last_idx = starts_idx + sizes - 1  # defines risk set at each unique time

        n_events = np.add.reduceat(event.astype(np.float64), starts_idx)

        risk_set = np.cumsum(exp_xw)[last_idx]
        risk_set_x = np.cumsum(exp_xw[:, np.newaxis] * x, axis=0)[last_idx]

        # swap order of sums such that each subject j collects a weight
        # c_j = Σ_{i : t_i ≤ t_j} n_events_i / [Σ_{k : t_k ≥ t_i} exp(x_k * w)]
        event_groups = n_events > 0
        q = np.zeros_like(risk_set)
        q[event_groups] = n_events[event_groups] / risk_set[event_groups]
        c_group = np.cumsum(q[::-1])[::-1]  # cumulative sum ordered by ascending time
        c = np.repeat(c_group, sizes)  # expand to match number of samples
        # rows with c == 0 enter no event's risk set; exp(x * w) may be inf there - multiply only where c != 0
        wgt = np.zeros_like(c)
        wgt = np.multiply(exp_xw, c, out=wgt, where=c != 0.0)

        gradient = (x.T @ wgt - x[event].sum(axis=0)) * inv_n_samples

        hessian = (x * wgt[:, np.newaxis]).T @ x
        z = risk_set_x[event_groups] / risk_set[event_groups, np.newaxis]
        z *= np.sqrt(n_events[event_groups])[:, np.newaxis]
        hessian = (hessian - z.T @ z) * inv_n_samples

        return gradient, hessian

    def _update_efron(self, x, time, event, exp_xw):
        n_samples, n_features = x.shape

        gradient = np.zeros((1, n_features), dtype=exp_xw.dtype)
        hessian = np.zeros((n_features, n_features), dtype=exp_xw.dtype)

        inv_n_samples = 1.0 / n_samples
        risk_set = 0
        risk_set_x = np.zeros((1, n_features), dtype=exp_xw.dtype)
        risk_set_xx = np.zeros((n_features, n_features), dtype=exp_xw.dtype)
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

                if event[k]:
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

        return gradient.ravel(), hessian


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
