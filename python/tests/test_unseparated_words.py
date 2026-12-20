"""A block whose words have no spaces between them is refused, not called (#140)."""

import polars as pl
import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe

WORK_OFFSETS = {"G54": [0, 0, 0, 0, 0, 0], "G55": [100, 0, 0, 0, 0, 0]}


@pytest.fixture(params=["0", "1"], ids=["grammar", "stage1"])
def stage1(request, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", request.param)


def refusal(program: str, **kwargs) -> NcError:
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(program, **kwargs)
    return excinfo.value


@pytest.mark.parametrize(
    "program, word, line",
    [
        ("G54\nN10G55\nG1 X1 Y0 Z0 F100", "N10G55", 2),
        ("G54 F100\nN20G1X3 Y0 Z0", "N20G1X3", 2),
        ("G1 X0 F100\nX10Y20", "X10Y20", 2),
        ("G1 F1000 X10 Y2O\nX5", "Y2O", 1),
        ("G1 X0 F100\nn10g55", "n10g55", 2),
    ],
)
def test_issue_examples_are_refused(stage1, program, word, line):
    error = refusal(program, work_offsets=WORK_OFFSETS)
    assert error.kind == "unsupported_statement"
    assert error.line == line
    assert f"The word '{word}' is not supported" in str(error)
    assert "N10 G55" in str(error)


def test_separated_words_still_run(stage1):
    df = pl.concat(
        list(nc_to_batches("G54\nN10 G55\nG1 X1 Y0 Z0 F100", work_offsets=WORK_OFFSETS, include_frame=True)),
        how="diagonal",
    )
    assert df["gg08_work_offset"].to_list()[-1] == "G55"
    assert df["X"].to_list()[-1] == 101.0


def test_refused_on_the_batch_iterator(stage1):
    with pytest.raises(NcError) as excinfo:
        list(nc_to_batches("G1 X0 F100\nN10G55\n"))
    assert excinfo.value.line == 2


def test_refused_inside_a_loop_and_a_subprogram():
    loop = "R1=0\nWHILE R1<2\nX10Y20\nR1=R1+1\nENDWHILE\n"
    assert refusal(loop).line == 3
    error = refusal("G1 X0 F100\nMOVE\n", subprograms={"MOVE": "PROC MOVE\nX1\nN10G1X2\nM17\n"})
    assert "N10G1X2" in str(error)


def test_a_block_that_does_not_run_is_not_refused(stage1):
    df, _ = nc_to_dataframe("G1 X0 F100\nGOTOF END\nN10G55\nEND:\nX2\n")
    assert df["X"].to_list() == [0.0, 2.0]


@pytest.mark.parametrize("program", ["L10\nX1", "MY_SUB\nX1", "_PART1\nX1", "SETAL(67037)\nX1", "R10\nX1"])
def test_names_that_can_be_calls_are_kept(stage1, program):
    df, _ = nc_to_dataframe(program)
    assert df["non_returning_function_call"][0] == program.split("\n")[0]
