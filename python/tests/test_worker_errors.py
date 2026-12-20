"""A failed run raises; it never looks like a program without rows (#170)."""

import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe, nc_to_rows

PROGRAM = "G1 X1 F100\nX2\n"


def run_dataframe(**kwargs):
    return nc_to_dataframe(PROGRAM, **kwargs)[0]


def run_batches(**kwargs):
    return list(nc_to_batches(PROGRAM, **kwargs))


def run_rows(**kwargs):
    return list(nc_to_rows(PROGRAM, **kwargs))


RUNS = [run_dataframe, run_batches, run_rows]


@pytest.mark.parametrize("run", RUNS)
def test_an_axis_index_map_key_that_is_not_an_axis_is_an_error(run):
    with pytest.raises(NcError, match="'AX1' is not an axis") as excinfo:
        run(axis_index_map={"AX1": 1})
    assert excinfo.value.kind == "invalid_input"
    assert isinstance(excinfo.value, ValueError)


@pytest.mark.parametrize("run", RUNS)
def test_axis_index_map_keys_match_axes_without_case(run):
    run(axis_index_map={"x": 1})
    run(extra_axes=["ELX"], axis_index_map={"elx": 4})


@pytest.mark.parametrize("run", RUNS)
def test_a_panic_in_the_worker_raises(run, monkeypatch):
    monkeypatch.setenv("NC_TEST_WORKER_PANIC", "1")
    with pytest.raises(RuntimeError, match="the interpreter thread panicked: NC_TEST_WORKER_PANIC is set"):
        run()
