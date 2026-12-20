"""A leading UTF-8 byte order mark is skipped, not parsed (#141)."""

import io

import polars as pl
import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe
from polars.testing import assert_frame_equal

BOM = "\ufeff"

PROGRAMS = {
    "flat": "G1 X10 F100\nX20 ; done\nM30\n",
    "crlf": "G1 X10 F100\r\nX20\r\n",
    "comment_first": "; header\nG1 X10 F100\nX20\n",
    "structures": "R1=0\nWHILE R1<2\nG1 X=R1 F100\nR1=R1+1\nENDWHILE\nM30\n",
    "jumps": "N10 G1 X1 F100\nGOTOF END\nX5\nEND:\nX2\n",
}


@pytest.fixture(params=["0", "1"], ids=["grammar", "stage1"])
def stage1(request, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", request.param)


def frame(program, **kwargs) -> pl.DataFrame:
    df, _ = nc_to_dataframe(program, include_line_numbers=True, **kwargs)
    return df


@pytest.mark.parametrize("name", PROGRAMS)
def test_string_input_matches_the_program_without_the_mark(stage1, name):
    program = PROGRAMS[name]
    assert_frame_equal(frame(BOM + program), frame(program))


def test_issue_example(stage1):
    df = frame(BOM + "G1 X10 F100\n")
    assert df["X"].to_list() == [10.0]
    assert df["line_no"].to_list() == [1]


def test_batches_match_the_program_without_the_mark(stage1):
    program = PROGRAMS["flat"]
    with_mark = pl.concat(list(nc_to_batches(BOM + program, include_line_numbers=True)), how="diagonal")
    without = pl.concat(list(nc_to_batches(program, include_line_numbers=True)), how="diagonal")
    assert_frame_equal(with_mark, without)


def test_path_input(tmp_path, stage1):
    path = tmp_path / "program.mpf"
    path.write_bytes(b"\xef\xbb\xbf" + PROGRAMS["flat"].encode())
    assert_frame_equal(frame(path), frame(PROGRAMS["flat"]))


def test_file_like_input(stage1):
    text = io.StringIO(BOM + PROGRAMS["flat"])
    assert_frame_equal(frame(text), frame(PROGRAMS["flat"]))


def test_subprogram_text(stage1):
    program = "G1 X0 F100\nMOVE\nX9\n"
    move = "PROC MOVE\nX1\nM17\n"
    with_mark = frame(program, subprograms={"MOVE": BOM + move})
    assert_frame_equal(with_mark, frame(program, subprograms={"MOVE": move}))


def test_subprogram_error_keeps_its_line_number():
    move = "PROC MOVE\nX1\nX=UNKNOWN_NAME\nM17\n"
    with pytest.raises(NcError) as with_mark:
        frame("G1 X0 F100\nMOVE\n", subprograms={"MOVE": BOM + move})
    with pytest.raises(NcError) as without:
        frame("G1 X0 F100\nMOVE\n", subprograms={"MOVE": move})
    assert str(with_mark.value) == str(without.value)


def test_definition_file(tmp_path):
    definitions = "DEF NCK REAL OFFSET=5\nM30\n"
    path = tmp_path / "mgud.def"
    path.write_bytes(b"\xef\xbb\xbf" + definitions.encode())
    for given in (BOM + definitions, path):
        df, _ = nc_to_dataframe("G1 X=OFFSET F100", definitions=[given])
        assert df["X"].to_list() == [5.0]


def test_error_on_a_later_line_keeps_its_line_number_and_preview(stage1):
    with pytest.raises(NcError) as with_mark:
        frame(BOM + "G1 X1 F100\nX2\nX=UNKNOWN_NAME\n")
    with pytest.raises(NcError) as without:
        frame("G1 X1 F100\nX2\nX=UNKNOWN_NAME\n")
    assert with_mark.value.line == without.value.line == 3
    assert str(with_mark.value) == str(without.value)


def test_only_one_leading_mark_is_skipped(stage1):
    # A second mark, or one inside the program, is a character of the text and still refused.
    for program in (BOM + BOM + "G1 X1 F100\n", "G1 X1 F100\n" + BOM + "X2\n"):
        with pytest.raises(NcError):
            frame(program)
