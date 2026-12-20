"""A failed run raises; it never looks like a program without rows (#170)."""

import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe, nc_to_rows
from nc_gcode_interpreter._internal import _test_stream_failure

PROGRAM = "G1 X1 F100\nX2\n"
# R1 is 10 only when axis_index_map gives the axis as written the index 3.
INDEXING = "FL[{axis}]=10\nR1=FL[3]\n"


def run_dataframe(program=PROGRAM, **kwargs):
    return nc_to_dataframe(program, **kwargs)[1]


def run_batches(program=PROGRAM, **kwargs):
    batches = nc_to_batches(program, **kwargs)
    list(batches)
    return batches.state


def run_rows(program=PROGRAM, **kwargs):
    rows = nc_to_rows(program, **kwargs)
    list(rows)
    return rows.state


RUNS = [run_dataframe, run_batches, run_rows]
STREAMS = [nc_to_batches, nc_to_rows]


@pytest.mark.parametrize("run", RUNS)
def test_an_axis_index_map_key_that_is_not_an_axis_is_an_error(run):
    with pytest.raises(NcError, match="'AX1' is not an axis") as excinfo:
        run(axis_index_map={"AX1": 1})
    assert excinfo.value.kind == "invalid_input"
    assert isinstance(excinfo.value, ValueError)


@pytest.mark.parametrize("stream", STREAMS)
def test_a_bad_axis_index_map_raises_before_the_run_starts(stream):
    with pytest.raises(NcError, match="'AX1' is not an axis"):
        stream(PROGRAM, axis_index_map={"AX1": 1})


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize(
    ("key", "written"),
    [("X", "X"), ("x", "X"), ("X", "x"), ("x", "x"), ("elx", "ELX"), ("ELX", "elx"), ("Elx", "eLX")],
)
def test_axis_index_map_keys_match_axes_without_case(run, key, written):
    state = run(INDEXING.format(axis=written), extra_axes=["ELX"], axis_index_map={key: 3})
    assert state["symbol_table"]["R1"] == 10


@pytest.mark.parametrize("run", RUNS)
def test_an_axis_without_an_index_is_still_missing(run):
    with pytest.raises(NcError) as excinfo:
        run(INDEXING.format(axis="y"), axis_index_map={"x": 1})
    assert (excinfo.value.kind, excinfo.value.axis) == ("missing_axis_mapping", "y")


@pytest.mark.parametrize("run", RUNS)
def test_two_axis_index_map_keys_for_one_axis_are_an_error(run):
    with pytest.raises(NcError, match="'X' and 'x' name the same axis X") as excinfo:
        run(axis_index_map={"x": 1, "X": 2})
    assert excinfo.value.kind == "invalid_input"


ROWS = 5
FIVE_ROWS = "".join(f"G1 X{i} F100\n" for i in range(ROWS))
PANICS = {
    "panic_str": "the interpreter thread panicked: test panic with a str payload",
    "panic_string": "the interpreter thread panicked: test panic after the rows, run completed: true",
    "panic_other": "the interpreter thread panicked: a panic payload that is not a string",
}


@pytest.mark.parametrize("stream", ["rows", "batches"])
@pytest.mark.parametrize("end", [*PANICS, "no_result"])
def test_a_worker_that_fails_after_its_rows_raises(stream, end):
    message = PANICS.get(end, "the interpreter thread ended without a result")
    iterator = _test_stream_failure(stream, FIVE_ROWS, end)
    received = 0
    with pytest.raises(RuntimeError) as excinfo:
        for _ in iterator:
            received += 1
    assert str(excinfo.value) == message
    assert not isinstance(excinfo.value, NcError)
    # The batch stream of the test entry point holds one row per batch.
    assert received == ROWS
    assert next(iterator, None) is None


@pytest.mark.parametrize("stream", ["rows", "batches"])
def test_a_worker_that_fails_before_its_first_row_raises(stream):
    with pytest.raises(RuntimeError, match="the interpreter thread panicked: test panic with a str payload"):
        list(_test_stream_failure(stream, "", "panic_str"))


def test_the_test_entry_point_is_not_public():
    import nc_gcode_interpreter

    assert "_test_stream_failure" not in nc_gcode_interpreter.__all__
    assert not hasattr(nc_gcode_interpreter, "_test_stream_failure")
