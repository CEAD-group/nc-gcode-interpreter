"""Names a program assigns without declaring them (#137, alarm 12550)."""

import polars as pl
import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe
from polars.testing import assert_frame_equal

COLUMNS = ["name", "line_no", "col_no", "subprogram", "assignments", "indexed_assignments", "reads"]


@pytest.fixture(params=["0", "1"], ids=["tree", "lines"])
def driver(request, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", request.param)


def summary(text, **options):
    it = nc_to_batches(text, include_undeclared_names=True, **options)
    list(it)
    return it.undeclared_names


def names(text, **options):
    return summary(text, **options)["name"].to_list()


def test_the_summary_is_absent_by_default(driver):
    it = nc_to_batches("G1 F1000 X0\nLAYER=1\n")
    list(it)
    assert it.undeclared_names is None


def test_one_row_per_name_with_its_first_use_and_counts(driver):
    text = "G1 F1000 X0\nLAYER=1\nN10 X1 EXL=-300\nN20 X2 exl=-301 LAYER=LAYER+1\nX=LAYER*2\n"
    table = summary(text)
    assert table.columns == COLUMNS
    assert table.rows() == [
        ("LAYER", 2, 1, None, 2, 0, 2),
        # First written on line 3, at the column of the name.
        ("EXL", 3, 8, None, 2, 0, 0),
    ]


def test_the_rows_do_not_depend_on_the_option(driver):
    text = "G1 F1000 X0\nLAYER=1\nX=LAYER*2\nEXL=3\nX4\n"
    plain = pl.concat(list(nc_to_batches(text)), how="diagonal")
    it = nc_to_batches(text, include_undeclared_names=True)
    assert_frame_equal(pl.concat(list(it), how="diagonal"), plain)


def test_declared_and_predefined_names_are_not_listed(driver):
    text = (
        "DEF REAL HEIGHT = 2, WIDTH\n"
        "DEF REAL ARR[3]\n"
        'DEF STRING[10] TXT = "a"\n'
        "G1 F1000 X0\n"
        "HEIGHT=3 WIDTH=HEIGHT ARR[1]=2\n"
        'TXT="b"\n'
        "GUD1=4 SETTING=5\n"
        "R1=5 R[2]=6\n"
        "$AC_MARKER[1]=2\n"
        "CTOL=0.1 OVR=80 SPOS=90 LIMS=3000\n"
        "ELX=7\n"
        "X=GUD1+R1\n"
    )
    assert (
        names(
            text,
            definitions=["DEF REAL SETTING\nDEF REAL GUD1\n"],
            variables={"GUD1": 1.0},
            extra_axes=["ELX"],
            axis_index_map={"X": 0},
        )
        == []
    )


def test_an_axis_that_is_not_configured_is_listed(driver):
    text = "G1 F1000 X0\nX1 ELX=10\nX2 ELX=20\n"
    assert summary(text).rows() == [("ELX", 2, 4, None, 2, 0, 0)]
    assert names(text, extra_axes=["ELX"]) == []


def test_an_indexed_assignment_is_counted_apart(driver):
    table = summary("G1 F1000 X0\nPOSE[3]=1\nPOSE[4]=2\nX=POSE[3]\n")
    assert table.rows() == [("POSE", 2, 1, None, 0, 2, 1)]


def test_an_index_outside_a_declared_array_is_no_undeclared_name(driver):
    assert names("DEF REAL ARR[3]\nG1 F1000 X0\nARR[5]=1\n") == []


def test_a_string_assigned_to_a_new_name_is_listed(driver):
    assert summary('G1 F1000 X0\nNOTE="hello"\n').rows() == [("NOTE", 2, 1, None, 1, 0, 0)]


def test_a_use_inside_a_loop_counts_once_per_pass(driver):
    text = "G1 F1000 X0\nFOR COUNT=1 TO 3\nSTEP=COUNT\nENDFOR\n"
    assert summary(text).rows() == [
        ("COUNT", 2, 5, None, 1, 0, 3),
        ("STEP", 3, 1, None, 3, 0, 0),
    ]


def test_an_undefined_read_is_listed_when_reads_are_allowed(driver):
    text = "G1 F1000 X0\nX=MISSING+1\nY=MISSING\nX=$AC_TIME\n"
    table = summary(text, allow_undefined_variables=True)
    assert table.rows() == [("MISSING", 2, 3, None, 0, 0, 2)]


def test_a_name_inside_a_subprogram_reports_the_subprogram(driver):
    move = "PROC MOVE(REAL DIST)\nDEF REAL LOCAL1=1\nX=DIST+LOCAL1\nSTEP=DIST\nLAYER=LAYER+1\nM17\n"
    table = summary("G1 F1000 X0\nLAYER=1\nMOVE(3)\nX=LAYER\n", subprograms={"MOVE": move})
    assert table.rows() == [
        ("LAYER", 2, 1, None, 2, 0, 2),
        # Line 4 of the subprogram text; parameters and locals are declared.
        ("STEP", 4, 1, "MOVE", 1, 0, 0),
    ]


def test_a_name_from_a_definition_file_is_declared(driver):
    text = "G1 F1000 X0\nPRESET=PRESET+1\nX=PRESET\n"
    assert names(text, definitions=["DEF REAL PRESET\nPRESET=3\n"]) == []


def test_rejecting_raises_after_the_last_row_with_every_name(driver):
    text = "G1 F1000 X0\nLAYER=1\nN10 X1 EXL=-300\nX=LAYER\n"
    with pytest.raises(NcError) as exc:
        nc_to_dataframe(text, allow_undeclared_assignments=False)
    error = exc.value
    assert (error.kind, error.line, error.column, error.line_text) == ("undeclared_name", 2, 1, "LAYER=1")
    assert "alarm 12550" in str(error)
    assert "LAYER, EXL" in str(error)
    assert error.undeclared_names == [
        {
            "name": "LAYER",
            "line": 2,
            "column": 1,
            "subprogram": None,
            "assignments": 1,
            "indexed_assignments": 0,
            "reads": 1,
        },
        {
            "name": "EXL",
            "line": 3,
            "column": 8,
            "subprogram": None,
            "assignments": 1,
            "indexed_assignments": 0,
            "reads": 0,
        },
    ]

    # The batch iterator yields every row before it raises.
    it = nc_to_batches(text, batch_size=1, allow_undeclared_assignments=False)
    batches = []
    with pytest.raises(NcError) as exc:
        for batch in it:
            batches.append(batch)
    # LAYER=1 gives no row.
    assert len(batches) == 3
    assert exc.value.kind == "undeclared_name"


def test_rejecting_accepts_a_program_without_undeclared_names(driver):
    df, _ = nc_to_dataframe("DEF REAL LAYER\nG1 F1000 X0\nLAYER=1\nX=LAYER\n", allow_undeclared_assignments=False)
    assert df.height == 2
    it = nc_to_batches("G1 F1000 X0\nR1=1\n", allow_undeclared_assignments=False)
    list(it)
    assert it.undeclared_names.height == 0


def test_other_errors_carry_no_summary(driver):
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("X=R99\n", allow_undeclared_assignments=False)
    assert exc.value.kind == "undefined_variable"
    assert exc.value.undeclared_names is None


def test_string_assignment_and_comparison_count_reads(driver):
    text = 'LABELTEXT="abc"\nCOPYTEXT=LABELTEXT\nIF LABELTEXT=="abc"\nR1=1\nENDIF\n'
    assert summary(text).select("name", "reads").rows() == [("LABELTEXT", 2), ("COPYTEXT", 0)]
