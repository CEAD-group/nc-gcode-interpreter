"""The words of a block are separated by blanks; words written together are refused (#140)."""

import polars as pl
import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe

WORK_OFFSETS = {"G54": [0, 0, 0, 0, 0, 0], "G55": [100, 0, 0, 0, 0, 0]}
SEPARATE = "must be separated by a space (N10 G55 instead of N10G55)"
NO_NAME = "neither a registered subprogram nor a valid name"
NO_VARIABLE = "neither a declared variable nor a valid name"


@pytest.fixture(params=["0", "1"], ids=["grammar", "stage1"])
def stage1(request, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", request.param)


def refusal_on_both_paths(monkeypatch, program: str, **kwargs) -> NcError:
    """The error of `program`, after checking that both paths raise the same one."""
    errors = []
    for stage1 in ("0", "1"):
        monkeypatch.setenv("NC_STAGE1", stage1)
        with pytest.raises(NcError) as excinfo:
            nc_to_dataframe(program, **kwargs)
        errors.append(excinfo.value)
    grammar, fast = errors
    assert (grammar.kind, grammar.line, str(grammar)) == (fast.kind, fast.line, str(fast))
    return grammar


@pytest.mark.parametrize(
    "program, word, line",
    [
        # the issue's examples
        ("G54\nN10G55\nG1 X1 Y0 Z0 F100", "N10G55", 2),
        ("G54 F100\nN20G1X3 Y0 Z0", "N20G1X3", 2),
        ("G1 X0 F100\nX10Y20", "X10Y20", 2),
        # an M word first
        ("M3S1000", "M3S1000", 1),
        ("M8G1 X1 F100", "M8G1", 1),
        ("G0 X0\nM30X5", "M30X5", 2),
        ("M17X5", "M17X5", 1),
        ("M3M8", "M3M8", 1),
        ("G1 X1M3 F100", "X1M3", 1),
        ("M3 S1000M5", "S1000M5", 1),
        ("M5X10Y20", "M5X10Y20", 1),
        # decimal, negative and leading-dot values
        ("G1 F100\nX10.5Y20.5", "X10.5Y20.5", 2),
        ("X-10Y-20", "X-10Y-20", 1),
        ("X.5Y1", "X.5Y1", 1),
        ("X+1.5Y2 ;comment", "X+1.5Y2", 1),
        ("G1X10.5 F100", "G1X10.5", 1),
        ("M3X-5", "M3X-5", 1),
        ("N10 X1EX3Y2", "X1EX3Y2", 1),
        # the = forms
        ("X=10Y=20", "X=10Y=20", 1),
        ("R1 = 5X10 ;c", "R1 = 5X10", 1),
        ("R1=5X10", "R1=5X10", 1),
        ("SPOS=90M3", "SPOS=90M3", 1),
        # a word run into the target of an assignment
        ("X10Y=20", "X10Y", 1),
        ("G1X=5 F100", "G1X", 1),
        ("M30B=-2", "M30B", 1),
        ("M3 M3Y=(3)", "M3Y", 1),
        ("M3X=5 G1", "M3X", 1),
        ("S1000X5X=IC(5)", "S1000X5X", 1),
        ("D1G1x7X=5", "D1G1x7X", 1),
        # an underscore is no word boundary
        ("X1_OFS=5", "X1_OFS", 1),
        ("X10_Y20", "X10_Y20", 1),
        ("N10_X5", "N10_X5", 1),
        ("F100_X5", "F100_X5", 1),
        ("B=-2_V", "B=-2_V", 1),
        # the hint is there when something follows the digits of a DIN word
        ("M2X", "M2X", 1),
        ("M3_", "M3_", 1),
        # lowercase
        ("G1 X0 F100\nn10g55", "n10g55", 2),
        ("m3s1000", "m3s1000", 1),
        ("x10.5y20.5", "x10.5y20.5", 1),
        ("x=10y=20", "x=10y=20", 1),
        # with parentheses
        ("N10G55(1)", "N10G55(1)", 1),
        ("G1 X10Y20(1, 2)", "X10Y20(1, 2)", 1),
        # other addresses, and frame instructions
        ("L100P3", "L100P3", 1),
        ("T1D1", "T1D1", 1),
        ("G4F1", "G4F1", 1),
        ("TRANS X10Y20", "X10Y20", 1),
        ("ATRANS X1.5Z2", "X1.5Z2", 1),
    ],
)
def test_unseparated_words_are_refused(monkeypatch, program, word, line):
    error = refusal_on_both_paths(monkeypatch, program, work_offsets=WORK_OFFSETS)
    assert error.kind == "unsupported_statement"
    assert error.line == line
    assert f"The word '{word}' is not supported" in str(error)
    assert SEPARATE in str(error)


@pytest.mark.parametrize(
    "program, word",
    [
        ("G1 F1000 X10 Y2O\nX5", "Y2O"),
        ("G1 F100 X1Y", "X1Y"),
        ("X1MSG(1)", "X1MSG(1)"),
    ],
)
def test_a_mistyped_axis_word_is_refused(monkeypatch, program, word):
    error = refusal_on_both_paths(monkeypatch, program)
    assert error.kind == "unsupported_statement"
    assert f"The word '{word}' is not supported" in str(error)
    assert NO_NAME in str(error)
    assert "Y20 instead of Y2O" in str(error)
    assert SEPARATE in str(error)


@pytest.mark.parametrize(
    "program, word",
    [
        ("R10\nX1", "R10"),
        ("X1 Y", "Y"),
        ("Q7(1)", "Q7(1)"),
        ("_1", "_1"),
        ("X=(5)N10", "N10"),
        ("N10 N20", "N20"),
        ("DEF REAL Q7\nQ7", "Q7"),
    ],
)
def test_a_word_that_is_no_valid_name_is_not_called(monkeypatch, program, word):
    error = refusal_on_both_paths(monkeypatch, program)
    assert error.kind == "unsupported_statement"
    assert f"The word '{word}' is not supported" in str(error)
    assert SEPARATE not in str(error)
    assert NO_NAME in str(error) and "manual 3.15.5" in str(error) and "L100" in str(error)


@pytest.mark.parametrize(
    "program, word, separate",
    [
        ("M30B=-2", "M30B", True),
        ("X10Y=20", "X10Y", True),
        ('Q7="a"', "Q7", False),
        ("Q7=5", "Q7", False),
        ("P1=2", "P1", False),
        ("L1=3", "L1", False),
    ],
)
def test_an_undeclared_target_that_starts_with_a_din_word_is_not_assigned(monkeypatch, program, word, separate):
    error = refusal_on_both_paths(monkeypatch, program)
    assert error.kind == "unsupported_statement"
    assert f"The word '{word}' is not supported" in str(error)
    assert (SEPARATE in str(error)) == separate
    assert NO_VARIABLE in str(error) and "manual 3.15.5" in str(error)


def test_the_first_refused_word_of_a_block_is_reported(monkeypatch):
    error = refusal_on_both_paths(monkeypatch, "A1B A1B S1000 IC(2) IC(2)")
    assert "The word 'A1B' is not supported" in str(error)


@pytest.mark.parametrize("name", ["A1B", "X1A", "R1X", "N10G55", "X10Y20", "Y2O"])
@pytest.mark.parametrize("arguments", ["", "(1)"])
def test_a_registered_subprogram_takes_precedence(stage1, name, arguments):
    body = "PROC SUB(REAL P1)\nX7\nM17\n" if arguments else "X7\nM17\n"
    df, _ = nc_to_dataframe(f"G0 X0\n{name}{arguments}\nX2", subprograms={name: body})
    assert 7.0 in df["X"].to_list()
    calls = df["non_returning_function_call"].drop_nulls().unique().to_list()
    assert calls == [f"{name}{arguments}"]


def test_an_unregistered_word_is_refused_next_to_registered_ones(monkeypatch):
    error = refusal_on_both_paths(monkeypatch, "G0 X0\nN10G55", subprograms={"A1B": "X7\nM17\n"})
    assert NO_NAME in str(error) and SEPARATE in str(error)


def test_separated_words_still_run(stage1):
    df = pl.concat(
        list(nc_to_batches("G54\nN10 G55\nG1 X1 Y0 Z0 F100", work_offsets=WORK_OFFSETS, include_frame=True)),
        how="diagonal",
    )
    assert df["gg08_work_offset"].to_list()[-1] == "G55"
    assert df["X"].to_list()[-1] == 101.0


def rows(program: str, **kwargs) -> list[dict]:
    df, _ = nc_to_dataframe(program, **kwargs)
    return [{key: value for key, value in row.items() if value is not None} for row in df.to_dicts()]


@pytest.mark.parametrize(
    "program, expected",
    [
        ("M3 S1000", [{"M": ["M3"], "S": 1000.0}]),
        ("M17", [{"M": ["M17"]}]),
        ("M3;on", [{"M": ["M3"], "comment": ";on"}]),
        ("X1EX3", [{"X": 1000.0}]),
        ("R1=5\nX=R1", [{"X": 5.0}]),
        ("RA1=5", [{"RA1": 5.0}]),
        ("G0 X0\nELX=5", [{"gg01_motion": "G0", "X": 0.0}]),
        ("DEF REAL _X1=2\nX=_X1", [{"X": 2.0}]),
        ("DEF REAL X1A=2, R1X=3\nX1A=4\nX=X1A+R1X", [{"X": 7.0}]),
        ("G0 X5\nR1=$AA_IW[X]\nY=R1", [{"gg01_motion": "G0", "X": 5.0}, {"gg01_motion": "G0", "X": 5.0, "Y": 5.0}]),
        ("GOTOF LBL1\nX1\nLBL1:\nX2", [{"X": 2.0}]),
        ("GOTOF N20\nX1\nN20 X2", [{"N": 20, "X": 2.0}]),
        ("TRANS X10\nX1", [{"X": 11.0}]),
        (";X10Y20", [{"comment": ";X10Y20"}]),
        ("X1 ;X10Y20", [{"X": 1.0, "comment": ";X10Y20"}]),
        # A closing parenthesis ends a word: real programs write these without a blank.
        ("G1 F100 Z=IC(-10)E=IC(2)", [{"gg01_motion": "G1", "F": 100.0, "Z": -10.0, "E": 2.0}]),
        ('T="A"M6', [{"T": "A", "M": ["M6"]}]),
        ("X1EX2 Y=1EX2", [{"X": 100.0, "Y": 100.0}]),
        ("G0 X0\nR1=2 R2=R1 O=3 _1=4", [{"gg01_motion": "G0", "X": 0.0}]),
    ],
)
def test_separated_forms_still_run(stage1, program, expected):
    assert rows(program) == expected


@pytest.mark.parametrize(
    "call",
    ["L100", "AB12C", "MY_SUB", "_PART1", "E_ON", "SETAL(67037)", 'MSG("X10Y20")', "CYCLE800(1,,57,0,0,0)"],
)
def test_names_that_can_be_calls_are_kept(stage1, call):
    assert rows(f"{call}\nX1")[0] == {"non_returning_function_call": call}


def test_a_call_keeps_its_repeat_count(stage1):
    df, _ = nc_to_dataframe("L100 P3\nX1", subprograms={"L100": "X9\nM17\n"})
    assert df["X"].to_list().count(9.0) == 6


def test_refused_on_the_batch_iterator(stage1):
    with pytest.raises(NcError) as excinfo:
        list(nc_to_batches("G1 X0 F100\nX10.5Y20.5\n"))
    assert excinfo.value.line == 2
    assert excinfo.value.kind == "unsupported_statement"


def test_refused_inside_a_loop_and_a_subprogram():
    for words in ("X10Y20", "X10.5Y20.5", "M3S1000"):
        loop = f"R1=0\nWHILE R1<2\n{words}\nR1=R1+1\nENDWHILE\n"
        with pytest.raises(NcError) as excinfo:
            nc_to_dataframe(loop)
        assert (excinfo.value.kind, excinfo.value.line) == ("unsupported_statement", 3)
        with pytest.raises(NcError) as excinfo:
            nc_to_dataframe("G1 X0 F100\nMOVE\n", subprograms={"MOVE": f"PROC MOVE\nX1\n{words}\nM17\n"})
        assert f"The word '{words}' is not supported" in str(excinfo.value)


@pytest.mark.parametrize("words", ["N10G55", "X10.5Y20.5", "X=10Y=20", "M3S1000"])
def test_a_block_that_does_not_run_is_not_refused(stage1, words):
    df, _ = nc_to_dataframe(f"G1 X0 F100\nGOTOF END\n{words}\nEND:\nX2\n")
    assert df["X"].to_list() == [0.0, 2.0]


@pytest.mark.parametrize(
    "program",
    ["G0 X0\nR1=M30B\nM30B=-2\nX9\n", "G0 X0\nM30B=M30B+1\nX9\n"],
)
def test_an_undefined_read_does_not_declare_the_name(stage1, program):
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(program, allow_undefined_variables=True)
    assert excinfo.value.kind == "unsupported_statement"
    assert "The word 'M30B' is not supported" in str(excinfo.value)


def test_a_declared_or_supplied_name_stays_assignable(stage1, tmp_path):
    program = "G0 X0\nR1=M30B\nM30B=M30B-2\nX=M30B\n"
    kwargs = {"allow_undefined_variables": True}
    df, _ = nc_to_dataframe("DEF REAL M30B=1\n" + program, **kwargs)
    assert df["X"].to_list() == [0.0, -1.0]
    definitions = tmp_path / "names.def"
    definitions.write_text("DEF REAL M30B=1\n", encoding="utf-8")
    df, _ = nc_to_dataframe(program, definitions=[definitions], variables={"M30B": 4}, **kwargs)
    assert df["X"].to_list() == [0.0, 2.0]
    df, _ = nc_to_dataframe(program, start={"symbol_table": {"M30B": 3}}, **kwargs)
    assert df["X"].to_list() == [0.0, 1.0]
    # A PROC parameter is declared, also when the caller read the name undefined.
    df, _ = nc_to_dataframe(
        "G0 X0\nR1=M30B\nSTEP(5)\n",
        subprograms={"STEP": "PROC STEP(REAL M30B)\nM30B=M30B+1\nX=M30B\nM17\n"},
        **kwargs,
    )
    assert df["X"].to_list()[-1] == 6.0
