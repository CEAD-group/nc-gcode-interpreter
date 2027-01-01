"""`$PI`, `TRUE` and `FALSE` are constants of the control: read in every expression, never written."""

import json
import math
import os
import subprocess
import sys

import pytest
from nc_gcode_interpreter import NcError, nc_source_map, nc_to_dataframe

PI = 3.1415927

# statement after "G1 F100" -> the last X
READS = {
    "X=$PI": PI,
    "X=$pi": PI,
    "X=2*$PI+1": 2 * PI + 1,
    "X=SIN($PI)+POT($PI)": None,
    "X1\nX=IC($PI)": 1 + PI,
    "DEF REAL LEN=$PI\nX=LEN": PI,
    "DEF INT CNT\nCNT=$PI\nX=CNT": 3.0,
    "R[TRUNC($PI)]=5\nX=R[3]": 5.0,
    "IF $PI>3\nX1\nELSE\nX2\nENDIF": 1.0,
    "FOR R1=$PI-$PI TO $PI\nX=R1\nENDFOR": 3.0,
    "IF $PI<3 GOTOF DONE\nX7\nDONE: Y1": 7.0,
    "ARC($PI)": PI,
}
WRITES = [
    "$PI=3",
    "$pi = R1+1",
    '$PI="a"',
    "$PI[1]=3",
    "$PI[0]=SET(1,2)",
    "$PI[0]=REP(1)",
    "FOR $PI=1 TO 3\nENDFOR",
]
SUBPROGRAMS = {"ARC": "PROC ARC(REAL LEN)\nX=LEN\n", "BYREF": "PROC BYREF(VAR REAL LEN)\nLEN=1\n"}


def last_x(statement):
    rows, state = nc_to_dataframe(f"G1 F100\n{statement}\n", subprograms=SUBPROGRAMS)
    assert "$PI" not in state["symbol_table"]
    return rows["X"].drop_nulls()[-1]


@pytest.mark.parametrize("statement", READS)
def test_pi_is_read_in_every_expression(statement):
    expected = READS[statement]
    if expected is None:
        expected = math.sin(math.radians(PI)) + PI**2
    assert last_x(statement) == pytest.approx(expected, abs=1e-12)


def test_pi_in_text_and_in_a_per_axis_setting():
    program = 'G1 F100\nDEF STRING[30] TXT\nTXT="pi "<<$PI\nFGREF[X]=360/(2*$PI)\nX1\n'
    rows, state = nc_to_dataframe(program)
    assert state["string_table"] == {"TXT": "pi 3.1415927"}
    assert rows["FGREF[X]"][-1] == pytest.approx(57.2957787, abs=1e-6)


@pytest.mark.parametrize("statement", WRITES)
def test_pi_cannot_be_assigned(statement):
    program = f"G1 F100\n{statement}\n"
    with pytest.raises(NcError, match=r"\$PI is a constant \(3.1415927\); it cannot be assigned") as error:
        nc_to_dataframe(program, allow_undefined_variables=True)
    assert (error.value.kind, error.value.line) == ("parse_context", 2)
    diagnostics = nc_source_map(program).blocks["diagnostic"].drop_nulls().to_list()
    assert len(diagnostics) == 1 and "$PI is a constant" in diagnostics[0]


def test_pi_cannot_be_declared_indexed_or_passed_by_reference():
    for declaration in ("DEF REAL $PI", "DEF REAL $PI=3", "DEF REAL $PI[2]"):
        with pytest.raises(NcError, match=r"is a constant \(3.1415927\)") as error:
            nc_to_dataframe(declaration)
        assert error.value.kind == "reserved_name_used_as_variable", declaration
    with pytest.raises(NcError, match="it takes no index"):
        nc_to_dataframe("R1=$PI[0]", allow_undefined_variables=True)
    with pytest.raises(NcError, match="VAR parameter"):
        nc_to_dataframe("BYREF($PI)", subprograms=SUBPROGRAMS, allow_undefined_variables=True)


def test_no_input_sets_pi():
    class Provider:
        names = ("$PI",)

        def read(self, name, indices):
            raise AssertionError("the name is refused before the run")

    for inputs in (
        {"variables": {"$PI": 3.0}},
        {"start": {"symbol_table": {"$PI": 0.0}}},
        {"external_variables": Provider()},
    ):
        with pytest.raises(NcError, match="is a constant") as error:
            nc_to_dataframe("X=$PI", **inputs)
        assert error.value.kind == "invalid_input", inputs


@pytest.mark.parametrize(
    "statement",
    [
        "TRUE=5",
        "true = R1",
        "FALSE=IC(1)",
        "FALSE=(R1*2)",
        'TRUE="a"',
        "TRUE[1]=3",
        "FALSE[0]=SET(1,2)",
        "FOR TRUE=1 TO 3\nENDFOR",
    ],
)
def test_the_logical_constants_cannot_be_assigned(statement):
    program = f"R1=1\n{statement}\nX=TRUE"
    with pytest.raises(NcError, match=r"(TRUE is a constant \(1\)|FALSE is a constant \(0\)); it cannot") as error:
        nc_to_dataframe(program, allow_undefined_variables=True)
    assert (error.value.kind, error.value.line) == ("parse_context", 2)
    assert len(nc_source_map(program).blocks["diagnostic"].drop_nulls()) == 1


def test_the_logical_constants_are_no_names_of_variables():
    for program in ("DEF BOOL TRUE", "DEF REAL FALSE=1", "DEF INT TRUE[2]"):
        with pytest.raises(NcError, match="is a constant") as error:
            nc_to_dataframe(program)
        assert error.value.kind == "reserved_name_used_as_variable", program
    subprograms = {"SETS": "PROC SETS(VAR BOOL FLAG)\nFLAG=FALSE\n", "NAMED": "PROC NAMED(BOOL TRUE)\nX=1\n"}
    for call in ("SETS(TRUE)", "NAMED(1)"):
        with pytest.raises(NcError, match=r"a constant \(1\)"):
            nc_to_dataframe(call, subprograms=subprograms)
    with pytest.raises(NcError, match="is a constant"):
        nc_to_dataframe("X=1", variables={"TRUE": 1.0})
    with pytest.raises(NcError, match="is a constant"):
        nc_to_dataframe("X=1", start={"symbol_table": {"FALSE": 1.0}})


def test_a_returned_state_with_the_logical_constants_starts_the_next_run():
    _, state = nc_to_dataframe("DEF BOOL FLAG=TRUE\nIF FLAG AND NOT FALSE\nR1=TRUE+1\nENDIF")
    rows, after = nc_to_dataframe("G1 F100 X=R1", start={"symbol_table": state["symbol_table"]})
    assert rows["X"].to_list() == [2.0]
    assert (after["symbol_table"]["TRUE"], after["symbol_table"]["FALSE"]) == (1.0, 0.0)


@pytest.mark.parametrize(("stage1", "vm"), [("0", "0"), ("0", "1"), ("1", "0")])
def test_pi_on_every_execution_path(stage1, vm):
    code = (
        "import json\nfrom nc_gcode_interpreter import NcError, nc_to_dataframe\n"
        "rows, _ = nc_to_dataframe('G1 F100\\nFOR R1=1 TO 2\\nX=R1*$PI\\nENDFOR\\nIF $PI>3 GOTOF DONE\\nX9\\nDONE: Y=$PI')\n"
        "try: nc_to_dataframe('X1\\nIF 1\\n$PI=3\\nENDIF')\n"
        "except NcError as error: refused = error.line\n"
        "print(json.dumps([rows['X'].to_list()[-1], rows['Y'].to_list()[-1], refused]))\n"
    )
    env = {**os.environ, "NC_STAGE1": stage1, "NC_VM": vm}
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == [pytest.approx(2 * PI), PI, 3]


@pytest.mark.parametrize(
    ("written", "value"),
    [
        ("'H7F'", 127),
        ("'B10000001'", 129),
        ("'h7f'", 127),
        ("'H 7F'", 127),
        ("'B1000 0001'", 129),
        ("-'H10'+1", -15),
        ("ABS('HF')", 15),
        ("'HFF' B_AND 'H0F'", 15),
        ("'H7FFFFFFF'", 2147483647),
    ],
)
def test_a_hexadecimal_or_binary_constant_is_a_number(written, value):
    for statement in (f"R1={written}", f"$MC_MASK={written}\nR1=$MC_MASK", f"DEF INT MASK={written}\nR1=MASK"):
        _, state = nc_to_dataframe(statement)
        assert state["symbol_table"]["R1"] == value, statement


def test_such_a_constant_stands_where_a_number_stands():
    program = (
        "DEF INT AA1[2]\nAA1[0]=SET('H1','B11')\nR[2]=AA1['H1']\nIF R[2]=='H3'\nG1 F100 X='HA' Y=2\nENDIF\n"
        "CASE(R[2]) OF 'H3' GOTOF DONE\nX=99\nDONE: Z='B101'"
    )
    rows, _ = nc_to_dataframe(program)
    assert rows.select("X", "Y", "Z").rows()[-1] == (10.0, 2.0, 5.0)
    assert nc_source_map(program).blocks["diagnostic"].drop_nulls().is_empty()


def test_a_constant_in_single_quotes_is_refused_by_its_own_reason():
    for written in ("'X1'", "'H7G'", "'B12'", "'H'", "''", "'7F'"):
        with pytest.raises(NcError, match="Single quotes hold a hexadecimal constant") as error:
            nc_to_dataframe(f"R1={written}")
        assert error.value.kind == "unsupported_statement", written
    # The manual limits the constant to the value range of INT.
    for written in ("'H80000000'", "'HFFFFFFFF'", "'B1" + "0" * 31 + "'"):
        with pytest.raises(NcError, match="at most 2147483647") as error:
            nc_to_dataframe(f"R1={written}")
        assert error.value.kind == "value_out_of_range", written
