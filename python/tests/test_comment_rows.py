"""A comment-only line gives no row with `comment_rows=False` (#151)."""

import itertools

import polars as pl
import pytest
from nc_gcode_interpreter import nc_to_batches, nc_to_dataframe, nc_to_rows
from polars.testing import assert_frame_equal

# `{c}` marks a whole line. With comment_rows=False the program with a comment
# there must give the rows of the same program with an empty line there.
TEMPLATES = {
    "start": "{c}\n{c}\nG1 X0 F1000\nX1 ; trailing\n",
    "between_moves": "G1 X0 F1000\n{c}\nX1\n{c}\n   {c}\nX2 ; trailing\n",
    "loop": "G1 X0 F1000\nR1=0\nWHILE R1<3 ; head\n{c}\nX=R1\n{c}\nR1=R1+1\nENDWHILE\n{c}\nX9\n",
    "for_if_else": (
        "G1 X0 F1000\nFOR R2=1 TO 2\n{c}\nIF R2==1\n{c}\nX=R2\nELSE\n{c}\nY=R2\nENDIF\n{c}\nENDFOR\n"
    ),
    "variables": (
        "{c}\nDEF REAL Q=5\n{c}\nR1=2\n{c}\nG1 X=Q+R1 F100\n{c}\nQ=7\n{c}\nX=Q\nDEF INT KK\n{c}\n"
    ),
    "jumps": "N10 G1 X1 F100\n{c}\nGOTOF SKIP\n{c}\nX5\nSKIP:\n{c}\nX2\n",
    "frames": "G1 X0 F100\n{c}\nTRANS X10\n{c}\nX1\nAROT Z=30\n{c}\nX2\n",
    "after_end": "G1 X0 F100\nX1\n{c}\nM30\n{c}\n{c}",
    "subprogram": "G1 X0 F100\n{c}\nMOVE\n{c}\nX9\n",
}
MOVE = "PROC MOVE\n{c}\nX1\n\n{c}\nR5=1\nTRANS X3\n{c}\nX2 ; kept\nM17\n"
PATHS = list(itertools.product("01", "01"))


def variants(name: str) -> tuple[tuple[str, dict], tuple[str, dict]]:
    """The program and its options with a comment at each mark, and with an empty line."""

    def fill(line: str) -> tuple[str, dict]:
        extra = {"subprograms": {"MOVE": MOVE.replace("{c}", line)}} if name == "subprogram" else {}
        return TEMPLATES[name].replace("{c}", line), extra

    return fill("; note"), fill("")


@pytest.fixture(params=PATHS, ids=[f"stage1={s},vm={v}" for s, v in PATHS])
def execution_path(request, monkeypatch):
    stage1, vm = request.param
    monkeypatch.setenv("NC_STAGE1", stage1)
    monkeypatch.setenv("NC_VM", vm)


def test_issue_example():
    program = "G1 X0 F1000\n; a comment\n\nG1 X1\nG1 X2 ; trailing\n"
    df, _ = nc_to_dataframe(program, comment_rows=False, include_line_numbers=True)
    assert df["line_no"].to_list() == [1, 4, 5]
    assert df["X"].to_list() == [0.0, 1.0, 2.0]
    assert df["comment"].to_list() == [None, None, "; trailing"]
    default, _ = nc_to_dataframe(program, include_line_numbers=True)
    assert default["line_no"].to_list() == [1, 2, 4, 5]
    assert default["comment"].to_list() == [None, "; a comment", None, "; trailing"]


@pytest.mark.parametrize("name", TEMPLATES)
def test_dataframe_rows_equal_the_blank_line_program(execution_path, name):
    (commented, with_comments), (blank, without) = variants(name)
    df, state = nc_to_dataframe(commented, comment_rows=False, include_line_numbers=True, **with_comments)
    expected, expected_state = nc_to_dataframe(blank, include_line_numbers=True, **without)
    assert_frame_equal(df, expected)
    assert state == expected_state
    kept, _ = nc_to_dataframe(commented, include_line_numbers=True, **with_comments)
    if name != "after_end":
        assert kept.height > df.height


@pytest.mark.parametrize("name", TEMPLATES)
def test_events_land_where_they_land_for_a_blank_line(execution_path, name):
    def run(text: str, **extra):
        it = nc_to_batches(
            text,
            batch_size=2,
            include_line_numbers=True,
            include_variables=True,
            include_frame_events=True,
            work_offsets={"G54": [100, 0, 0, 0, 0, 0]},
            **extra,
        )
        df = pl.concat(list(it), how="diagonal")
        return df, it.variable_events, it.variable_names, it.frame_events

    (commented, with_comments), (blank, without) = variants(name)
    got = run(commented, comment_rows=False, **with_comments)
    expected = run(blank, **without)
    assert_frame_equal(got[0], expected[0])
    assert_frame_equal(got[1], expected[1])
    assert got[2] == expected[2]
    assert_frame_equal(got[3], expected[3])


def test_frame_restore_after_g53_lands_on_the_next_row(execution_path):
    template = "G54 G1 F1000 X0 Y0 Z0\nG53 X5\n{c}\nX6\n"

    def frame_events(text: str, **extra):
        it = nc_to_batches(
            text,
            include_frame_events=True,
            work_offsets={"G54": [100, 0, 0, 0, 0, 0]},
            **extra,
        )
        list(it)
        return it.frame_events

    omitted = frame_events(template.replace("{c}", "; note"), comment_rows=False)
    assert_frame_equal(omitted, frame_events(template.replace("{c}", "")))
    assert omitted.filter(pl.col("kind") == "restore")["row_idx"].to_list() == [2]
    kept = frame_events(template.replace("{c}", "; note"))
    assert kept.filter(pl.col("kind") == "restore")["row_idx"].to_list() == [2]


@pytest.mark.parametrize("name", [n for n in TEMPLATES if n != "subprogram"])
def test_row_stream_equals_the_blank_line_program(execution_path, name):
    (commented, _), (blank, _) = variants(name)
    rows = list(nc_to_rows(commented, comment_rows=False, include_variables=True))
    assert rows == list(nc_to_rows(blank, include_variables=True))


def test_first_row_takes_the_start_state():
    start = {"g_groups": {"gg01_motion": "G1"}, "feed": 500.0}
    df, _ = nc_to_dataframe("; header\nX1\n", start=start, comment_rows=False, disable_forward_fill=True)
    assert df["gg01_motion"].to_list() == ["G1"]
    assert df["F"].to_list() == [500.0]
    kept, _ = nc_to_dataframe("; header\nX1\n", start=start, disable_forward_fill=True)
    assert kept["gg01_motion"].to_list() == ["G1", None]
    assert kept["comment"].to_list() == ["; header", None]


def test_trailing_comments_keep_their_rows():
    program = (
        "G1 X0 F100 ; a\nN10 ; b\nLB: ; c\nDEF REAL Q=1 ; d\nR1=0\nWHILE R1<1 ; e\n"
        "R1=R1+1\nENDWHILE\nIF R1==1 ; f\nX2\nENDIF\n; g\n"
    )
    df, _ = nc_to_dataframe(program, comment_rows=False)
    assert df["comment"].drop_nulls().to_list() == ["; a", "; b", "; c", "; d", "; e", "; f"]
    default, _ = nc_to_dataframe(program)
    assert default["comment"].drop_nulls().to_list()[-1] == "; g"
