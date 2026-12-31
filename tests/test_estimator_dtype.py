import numpy as np
import pytest

from sksurv.datasets import load_whas500
from sksurv.preprocessing import OneHotEncoder
from sksurv.testing import make_survival_estimator_constructors

ESTIMATORS = make_survival_estimator_constructors()


@pytest.fixture(scope="module")
def survival_data():
    X, y = load_whas500()
    X = OneHotEncoder().fit_transform(X[:100])
    event = y["fstat"][:100]
    time = y["lenfol"][:100].astype(int)
    return X, event, time


@pytest.mark.filterwarnings("ignore:NaiveSurvivalSVM is deprecated.*:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:The 'ecos' solver will be removed in a future release.:FutureWarning")
@pytest.mark.parametrize("time_dtype", [np.uint16, np.uint64], ids=["uint16", "uint64"])
@pytest.mark.parametrize("name,ctor", ESTIMATORS, ids=[t[0] for t in ESTIMATORS])
def test_estimator_time_dtype_parity(name, ctor, time_dtype, survival_data, make_survival_array):
    X, event, time = survival_data

    y_signed = make_survival_array(event, time, np.int64)
    y_unsigned = make_survival_array(event, time, time_dtype)

    est_signed = ctor().fit(X, y_signed)
    est_unsigned = ctor().fit(X, y_unsigned)

    pred_signed = est_signed.predict(X)
    pred_unsigned = est_unsigned.predict(X)

    assert pred_signed.shape == (X.shape[0],)
    np.testing.assert_array_almost_equal(pred_signed, pred_unsigned)
    assert est_signed.score(X, y_signed) == pytest.approx(est_unsigned.score(X, y_unsigned))
