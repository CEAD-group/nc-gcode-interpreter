"""A leading UTF-8 byte order mark is skipped, not parsed (#141)."""

import io
import subprocess
import sys

import polars as pl
import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe, nc_to_rows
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




def test_rows_match_the_program_without_the_mark(stage1):
    for program in PROGRAMS.values():
        assert list(nc_to_rows(BOM + program)) == list(nc_to_rows(program))


def test_rows_path_input(tmp_path, stage1):
    path = tmp_path / "program.mpf"
    path.write_bytes(b"\xef\xbb\xbf" + PROGRAMS["flat"].encode())
    assert list(nc_to_rows(path)) == list(nc_to_rows(PROGRAMS["flat"]))


# Program, 1-based line and column of a mark that is not the first character of the text.
MISPLACED = {
    "later_line": ("; a\n" + BOM + "G1 X10 F100\n", 2, 1),
    "doubled": (BOM + BOM + "G1 X10 F100\n", 1, 1),
    "after_a_space": (" " + BOM + "G1 X10 F100\n", 1, 2),
    "inside_a_block": ("G1 X1 F100\nX2" + BOM + " Y3\n", 2, 3),
    "on_a_blank_line": ("G1 X1 F100\n" + BOM + "\nX2\n", 2, 1),
    "before_a_label": ("G1 X1 F100\nGOTOF L1\n" + BOM + "L1:\nX2\n", 3, 1),
    "inside_a_loop": ("R1=0\nWHILE R1<1\n" + BOM + "G1 X1 F100\nR1=R1+1\nENDWHILE\n", 3, 1),
    "before_an_opener": ("R1=1\n" + BOM + "IF R1==1\nG1 X1 F100\nENDIF\n", 2, 1),
    "before_a_closer": ("R1=1\nIF R1==1\nG1 X1 F100\n" + BOM + "ENDIF\n", 4, 1),
    "after_a_block_number_before_an_opener": ("R1=1\nN10 " + BOM + "IF R1==1\nG1 X1 F1\nENDIF\n", 2, 5),
    "after_a_block_number_before_a_closer": ("R1=1\nIF R1==1\nG1 X1 F1\nN20 " + BOM + "ENDIF\n", 4, 5),
    "after_a_mark_in_a_string": ('MSG("' + BOM + '") ' + BOM + "G1 X1\n", 1, 10),
    "before_else": ("R1=1\nIF R1==1\nG1 X1 F100\n" + BOM + "ELSE\nX2\nENDIF\n", 4, 1),
}


def names_the_mark(error: NcError, column: int) -> bool:
    return f"byte order mark (U+FEFF) at column {column}" in str(error) and "start of the text" in str(error)


@pytest.mark.parametrize("name", MISPLACED)
def test_a_misplaced_mark_is_named_in_the_error(stage1, name):
    program, line, column = MISPLACED[name]
    for run in (frame, lambda text: list(nc_to_rows(text)), lambda text: list(nc_to_batches(text))):
        with pytest.raises(NcError) as raised:
            run(program)
        assert raised.value.kind == "parse_context"
        assert raised.value.line == line
        assert names_the_mark(raised.value, column), str(raised.value)


def test_a_misplaced_mark_in_a_subprogram_is_named(stage1):
    for move, column in (("PROC MOVE\n" + BOM + "X1\nM17\n", 1), ("PROC MOVE\nX1" + BOM + "\nM17\n", 3)):
        with pytest.raises(NcError) as raised:
            frame("G1 X0 F100\nMOVE\n", subprograms={"MOVE": move})
        assert "line 2 of the subprogram" in str(raised.value)
        assert names_the_mark(raised.value, column), str(raised.value)


def test_a_misplaced_mark_in_a_definition_file_is_named(tmp_path):
    definitions = "DEF NCK REAL A=1\n" + BOM + "DEF NCK REAL B=2\n"
    path = tmp_path / "mgud.def"
    path.write_text(definitions, encoding="utf-8")
    for given in (definitions, path):
        with pytest.raises(NcError) as raised:
            nc_to_dataframe("G1 X1 F100", definitions=[given])
        assert raised.value.line == 2
        assert names_the_mark(raised.value, 1), str(raised.value)


def test_a_mark_in_a_comment_is_text(stage1):
    assert frame("G1 X1 F100 ; " + BOM + "note\n")["X"].to_list() == [1.0]


def test_an_error_beside_a_mark_in_a_comment_does_not_name_it(stage1, tmp_path):
    # The mark in the comment is text; the cause is the empty value.
    with pytest.raises(NcError) as raised:
        frame("G1 X= ; " + BOM + "\n")
    assert raised.value.line == 1
    assert "byte order mark" not in str(raised.value)

    definitions = "DEF NCK REAL A= ; " + BOM + "\n"
    path = tmp_path / "mgud.def"
    path.write_text(definitions, encoding="utf-8")
    for given in (definitions, path):
        with pytest.raises(NcError) as raised:
            nc_to_dataframe("G1 X1 F100", definitions=[given])
        assert "byte order mark" not in str(raised.value)


def test_an_error_on_a_line_without_a_mark_does_not_name_one(stage1):
    with pytest.raises(NcError) as raised:
        frame(BOM + "G1 X1 F100\nX2 ((\n")
    assert "byte order mark" not in str(raised.value)


def test_a_definition_path_is_read_as_utf8(tmp_path):
    # Python reports a read that falls back to the locale encoding only under -X warn_default_encoding.
    path = tmp_path / "mgud.def"
    path.write_text("; Vorschub für Düse\nDEF NCK REAL OFFSET=5\nM30\n", encoding="utf-8")
    script = (
        "import sys; from pathlib import Path; from nc_gcode_interpreter import nc_to_dataframe\n"
        "df, _ = nc_to_dataframe('G1 X=OFFSET F100', definitions=[Path(sys.argv[1])])\n"
        "assert df['X'].to_list() == [5.0]\n"
    )
    run = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding", "-W", "error::EncodingWarning", "-c", script, str(path)],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
