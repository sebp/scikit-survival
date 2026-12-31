from contextlib import nullcontext as does_not_raise

import numpy as np
from numpy.testing import assert_array_equal
import pandas as pd
import polars as pl
import pytest

from sksurv.testing import FixtureParameterFactory
from sksurv.util import (
    Surv,
    _argsort_descending,
    _PropertyAvailableIfDescriptor,
    check_array_survival,
    property_available_if,
)


class SurvCases(FixtureParameterFactory):
    @property
    def event_and_time(self):
        rng = np.random.default_rng()
        event = rng.binomial(1, 0.5, size=100)
        time = np.exp(rng.standard_normal(100))
        return event, time


class SurvArrayCases(SurvCases):
    def get_surv_arrays(self, event_name="event", time_name="time"):
        event, time = self.event_and_time

        expected = np.empty(dtype=[(event_name, bool), (time_name, float)], shape=event.shape[0])
        expected[event_name] = event.astype(bool)
        expected[time_name] = time

        return (event, time), expected

    def data_list(self):
        (event, time), expected = self.get_surv_arrays()

        inputs = (list(event.astype(bool)), list(time))
        return inputs, {}, expected, does_not_raise()

    def data_bool(self):
        (event, time), expected = self.get_surv_arrays()

        inputs = (event.astype(bool), time)
        return inputs, {}, expected, does_not_raise()

    def data_with_names(self):
        (event, time), expected = self.get_surv_arrays("death", "survival_time")

        inputs = (event.astype(bool), time)
        kwargs = {"name_time": "survival_time", "name_event": "death"}
        return inputs, kwargs, expected, does_not_raise()

    def data_with_one_name_1(self):
        (event, time), expected = self.get_surv_arrays("death")

        inputs = (event.astype(bool), time)
        kwargs = {"name_event": "death"}
        return inputs, kwargs, expected, does_not_raise()

    def data_with_one_name_2(self):
        (event, time), expected = self.get_surv_arrays("event", "survival_time")

        inputs = (event.astype(bool), time)
        kwargs = {"name_time": "survival_time"}
        return inputs, kwargs, expected, does_not_raise()

    def data_array_int_event(self):
        inputs, expected = self.get_surv_arrays()

        return inputs, {}, expected, does_not_raise()

    def data_int_time(self):
        event, time = self.event_and_time
        time += 1
        time *= time

        expected = np.empty(dtype=[("event", bool), ("time", float)], shape=event.shape[0])
        expected["event"] = event.astype(bool)
        expected["time"] = time.astype(int)

        inputs = (event.astype(bool), time.astype(int))
        return inputs, {}, expected, does_not_raise()

    def data_float(self):
        (event, time), expected = self.get_surv_arrays()

        inputs = (event.astype(float), time)
        return inputs, {}, expected, does_not_raise()

    def data_shape_mismatch_0(self):
        event, time = self.event_and_time

        msg = "Found input variables with inconsistent numbers of samples"
        err = pytest.raises(ValueError, match=msg)
        inputs = (event[1:], time)
        return inputs, {}, None, err

    def data_shape_mismatch_1(self):
        event, time = self.event_and_time
        msg = "Found input variables with inconsistent numbers of samples"
        err = pytest.raises(ValueError, match=msg)
        inputs = (event, time[1:])
        return inputs, {}, None, err

    def data_event_value_wrong_1(self):
        event, time = self.event_and_time
        event += 1

        err = pytest.raises(ValueError, match="non-boolean event indicator must contain 0 and 1 only")
        return (event, time), {}, None, err

    def data_event_value_wrong_2(self):
        event, time = self.event_and_time
        event -= 1

        err = pytest.raises(ValueError, match="non-boolean event indicator must contain 0 and 1 only")
        return (event, time), {}, None, err

    def data_event_value_wrong_3(self):
        event, time = self.event_and_time
        event[event == 0] = 3

        err = pytest.raises(ValueError, match="non-boolean event indicator must contain 0 and 1 only")

        return (event, time), {}, None, err

    def data_event_value_wrong_4(self):
        event, time = self.event_and_time
        event[1] = 3

        err = pytest.raises(ValueError, match="event indicator must be binary")
        return (event, time), {}, None, err

    def data_event_value_wrong_5(self):
        event, time = self.event_and_time
        event = np.arange(event.shape[0])

        err = pytest.raises(ValueError, match="event indicator must be binary")
        return (event, time), {}, None, err

    def data_names_match(self):
        event, time = self.event_and_time

        err = pytest.raises(ValueError, match="name_time must be different from name_event")
        kwargs = {"name_event": "time_and_event", "name_time": "time_and_event"}
        return (event, time), kwargs, None, err


@pytest.mark.parametrize("args,kwargs,expected,expected_error", SurvArrayCases().get_cases())
def test_from_arrays(args, kwargs, expected, expected_error):
    with expected_error:
        y = Surv.from_arrays(*args, **kwargs)

    if expected is not None:
        assert_array_equal(y, expected, strict=True)


class SurvDataFrameCases(SurvCases):
    def get_surv_data_frame(self, backend, event_name="event", time_name="time", event_dtype=np.int64):
        event, time = self.event_and_time
        data = backend.make_frame({event_name: event.astype(event_dtype), time_name: time})

        expected = np.empty(dtype=[(event_name, bool), (time_name, float)], shape=event.shape[0])
        expected[event_name] = event.astype(bool)
        expected[time_name] = time

        return data, expected

    def data_bool(self, backend):
        data, expected = self.get_surv_data_frame(backend, event_dtype=bool)
        return ("event", "time", data), expected, does_not_raise()

    def data_int(self, backend):
        data, expected = self.get_surv_data_frame(backend)
        return ("event", "time", data), expected, does_not_raise()

    def data_float(self, backend):
        data, expected = self.get_surv_data_frame(backend, event_dtype=float)
        return ("event", "time", data), expected, does_not_raise()

    def data_column_names(self, backend):
        data, expected = self.get_surv_data_frame(
            backend, event_name="death", time_name="time_to_death", event_dtype=bool
        )
        return ("death", "time_to_death", data), expected, does_not_raise()

    def data_no_such_column_event(self, backend):
        data, _ = self.get_surv_data_frame(backend, event_dtype=bool)

        err = pytest.raises(backend.missing_column_error, match="unknown")
        return ("unknown", "time", data), None, err

    def data_no_such_column_time(self, backend):
        data, _ = self.get_surv_data_frame(backend, event_dtype=bool)

        err = pytest.raises(backend.missing_column_error, match="unknown")
        return ("event", "unknown", data), None, err


@pytest.mark.parametrize("case", SurvDataFrameCases().get_cases_func())
def test_from_dataframe(case, dataframe_backend):
    args, expected, expected_error = case(dataframe_backend)

    with expected_error:
        y = Surv.from_dataframe(*args)

    if expected is not None:
        assert_array_equal(y, expected, strict=True)


class SurvInvalidDataFrameCases(SurvCases):
    def data_dict(self):
        event, time = self.event_and_time

        err = pytest.raises(
            TypeError,
            match=r"expected pandas\.DataFrame or polars\.DataFrame, but got <class 'dict'>",
        )
        return ("event", "time", {"event": event, "time": time}), err

    def data_numpy_array(self):
        event, time = self.event_and_time

        err = pytest.raises(
            TypeError,
            match=r"expected pandas\.DataFrame or polars\.DataFrame, but got <class 'numpy.ndarray'>",
        )
        return ("event", "time", np.column_stack((event, time))), err

    def data_polars_series(self):
        err = pytest.raises(
            TypeError,
            match=r"expected pandas\.DataFrame or polars\.DataFrame, but got <class 'polars\.series\.series\.Series'>",
        )
        return ("event", "time", pl.Series("event", [True, False, True])), err


@pytest.mark.parametrize("args,expected_error", SurvInvalidDataFrameCases().get_cases())
def test_from_dataframe_invalid_input(args, expected_error):
    with expected_error:
        Surv.from_dataframe(*args)


def test_from_dataframe_integer_column_names():
    # polars requires string column names, so this is pandas-specific
    event, time = SurvDataFrameCases().event_and_time
    data = pd.DataFrame({0: event.astype(np.int64), 1: time})

    expected = np.empty(dtype=[("0", bool), ("1", float)], shape=event.shape[0])
    expected["0"] = event.astype(bool)
    expected["1"] = time

    y = Surv.from_dataframe(0, 1, data)
    assert_array_equal(y, expected, strict=True)


def test_from_dataframe_polars_lazyframe_rejected():
    event, time = SurvDataFrameCases().event_and_time
    event = event.astype(bool)
    lf = pl.DataFrame({"event": event, "time": time}).lazy()
    with pytest.raises(TypeError, match=r"polars\.LazyFrame is not supported"):
        Surv.from_dataframe("event", "time", lf)


def test_cond_avail_property():
    class WithCondProp:
        def __init__(self, val):
            self.avail = False
            self._prop = val

        @property_available_if(lambda self: self.avail)
        def prop(self):
            return self._prop

        no_prop = _PropertyAvailableIfDescriptor(lambda self: self.avail, fget=None)

    testval = 43
    msg = "has no attribute 'prop'"

    assert WithCondProp.prop is not None

    test_obj = WithCondProp(testval)
    with pytest.raises(AttributeError, match=msg):
        _ = test_obj.prop
    assert test_obj.avail is False

    test_obj.avail = True
    assert test_obj.prop == testval

    test_obj.avail = False
    with pytest.raises(AttributeError, match=msg):
        _ = test_obj.prop

    test_obj.avail = True
    with pytest.raises(AttributeError, match="has no getter"):
        _ = test_obj.no_prop


@pytest.mark.parametrize("dtype", [np.int64, float, np.uint8, np.uint16, np.uint32, np.uint64])
def test_argsort_descending_handles_unsigned_and_signed(dtype):
    values = np.array([1, 0, 3, 2, 0], dtype=dtype)
    expected = np.array([3, 2, 1, 0, 0], dtype=dtype)

    order = _argsort_descending(values)
    assert_array_equal(order, [2, 3, 0, 1, 4])
    assert_array_equal(values[order], expected)

    values_2d = np.column_stack([values, values[::-1]])
    order_2d = _argsort_descending(values_2d, axis=0)
    sorted_2d = np.take_along_axis(values_2d, order_2d, axis=0)
    assert_array_equal(sorted_2d, np.column_stack([expected, expected]))


@pytest.mark.parametrize("time_dtype", [np.int64, np.uint8])
def test_check_array_survival_dtype(make_survival_array, time_dtype):
    X = np.zeros((3, 2))
    y = make_survival_array([True, False, True], [0, 1, 2], time_dtype)

    event, time = check_array_survival(X, y)
    assert event.dtype == np.bool_
    assert time.dtype == time_dtype
    assert_array_equal(time, [0, 1, 2])

    event_cast, time_cast = check_array_survival(X, y, dtype=np.float64)
    assert event_cast.dtype == np.bool_
    assert time_cast.dtype == np.float64
    assert_array_equal(time_cast, [0.0, 1.0, 2.0])
