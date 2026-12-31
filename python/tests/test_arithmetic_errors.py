"""An arithmetic fault stops the run on its line (alarms 14051 and 14096)."""

import itertools
import json
import math
import os
import subprocess
import sys

import pytest
from nc_gcode_interpreter import (
    NcError,
    nc_source_map,
    nc_to_batches,
    nc_to_dataframe,
    nc_to_rows,
)

INT_RANGE = "an INT variable holds a whole number from -2147483648 to 2147483647"

# name -> (program, kind, line, part of the message)
ERRORS = {
    "division": (
        "R1=0\nR3=100/R1\nG1 F100 X=R3\n",
        "arithmetic_error",
        2,
        "Division (/) by zero",
    ),
    "division in an axis word": (
        "R1=0\nG1 F100 X=100/R1\n",
        "arithmetic_error",
        2,
        "Division (/) by zero",
    ),
    "constant division": (
        "G1 F100 X=1/0\n",
        "arithmetic_error",
        1,
        "Division (/) by zero",
    ),
    "modulo": (
        "R1=0\nR2=7 MOD R1\n",
        "arithmetic_error",
        2,
        "Modulo division (MOD) by zero",
    ),
    "integer division": (
        "R1=0\nR2=7 DIV R1\n",
        "arithmetic_error",
        2,
        "Integer division (DIV) by zero",
    ),
    "division in a condition": (
        "R1=0\nIF 1/R1 > 0\nG1 X1 F1\nENDIF\n",
        "arithmetic_error",
        2,
        "Division (/) by zero",
    ),
    "overflow": (
        "R1=1EX308\nR2=R1*10\n",
        "arithmetic_error",
        2,
        "Multiplication (*) gives no finite number",
    ),
    "root of a negative number": (
        "R1=-1\nR2=SQRT(R1)\n",
        "arithmetic_error",
        2,
        "SQRT(-1) gives no finite number",
    ),
    "logarithm of zero": (
        "R2=LN(0)\n",
        "arithmetic_error",
        1,
        "LN(0) gives no finite number",
    ),
    "arc cosine out of range": (
        "R2=ACOS(2)\n",
        "arithmetic_error",
        1,
        "ACOS(2) gives no finite number",
    ),
    "exponential overflow": (
        "R2=EXP(1000)\n",
        "arithmetic_error",
        1,
        "EXP(1000) gives no finite number",
    ),
    # A count that passes through 0 while it is typed: the assignment fails, not the loop.
    "count typed in progress": (
        "DEF INT NN\nR1=0\nNN=ROUND(100/R1)\nFOR R2=1 TO NN\nG1 X=R2 F100\nENDFOR\n",
        "arithmetic_error",
        3,
        "Division (/) by zero",
    ),
    "INT above the range": (
        "DEF INT NN\nNN=3000000000\n",
        "value_out_of_range",
        2,
        f"NN is 3000000000; {INT_RANGE}",
    ),
    "INT below the range": (
        "DEF INT NN\nR1=-3EX9\nNN=R1\n",
        "value_out_of_range",
        3,
        f"NN is -3000000000; {INT_RANGE}",
    ),
    "INT initialiser": (
        "DEF INT NN=2147483648\n",
        "value_out_of_range",
        1,
        f"NN is 2147483648; {INT_RANGE}",
    ),
    "INT array element": (
        "DEF INT LIST[3]\nLIST[1]=1EX10\n",
        "value_out_of_range",
        2,
        f"LIST[1] is 10000000000; {INT_RANGE}",
    ),
    "literal outside the REAL range": (
        "R1=1EX400\nG1 F1 X=R1\n",
        "arithmetic_error",
        1,
        "the number 1EX400 is no finite number",
    ),
    "axis word outside the REAL range": (
        "G1 F1 X1EX400\n",
        "arithmetic_error",
        1,
        "the number 1EX400 is no finite number",
    ),
    "NUMBER outside the REAL range": (
        'R1=NUMBER("1EX999")\nG1 F1 X=R1\n',
        "arithmetic_error",
        1,
        "the number 1EX999 is no finite number",
    ),
    "increment beyond the REAL range": (
        "G1 F1 X=1EX308\nX=IC(1EX308)\n",
        "arithmetic_error",
        2,
        "Addition (+) gives no finite number",
    ),
    "INT counter of a FOR loop": (
        "DEF INT KK\nFOR KK=2147483647 TO 2147483647\nG1 F1 X1\nENDFOR\nG1 Y=KK\n",
        "value_out_of_range",
        2,
        f"KK is 2147483648; {INT_RANGE}",
    ),
    "INT count of a loop": (
        "DEF INT NN\nR1=0.00000001\nNN=ROUND(100/R1)\nFOR R2=1 TO NN\nENDFOR\n",
        "value_out_of_range",
        3,
        f"NN is 10000000000; {INT_RANGE}",
    ),
}

# name -> (program, the X, Y and Z of the last row)
LEGAL = {
    "INT rounds like ROUND": (
        "DEF INT NN=2.5, MM\nMM=-2.5\nG1 F1 X=NN Y=MM\nNN=2147483647.4\nZ=NN\n",
        [3.0, -3.0, 2147483647.0],
    ),
    "INT limits": (
        "DEF INT NN=-2147483648, MM=2147483647\nG1 F1 X=NN Y=MM Z=NN+MM\n",
        [-2147483648.0, 2147483647.0, -1.0],
    ),
    "REAL keeps a huge value and a fraction": (
        "DEF REAL BIG=1EX300\nBIG=BIG*1EX8\nR1=3000000000.5\nG1 F1 X=BIG Y=R1 Z=0\n",
        [1e308, 3000000000.5, 0.0],
    ),
    "divisions": (
        "R1=4\nG1 F1 X=7 MOD R1 Y=7 DIV R1 Z=7/R1\n",
        [3.0, 1.0, 1.75],
    ),
    "functions at the edge of their domain": (
        "G1 F1 X=SQRT(0) Y=LN(1) Z=ACOS(1)\n",
        [0.0, 0.0, 0.0],
    ),
    "typed count": (
        "DEF INT NN\nR1=0.5\nNN=ROUND(100/R1)\nG1 F1 X=NN Y=0 Z=0\n",
        [200.0, 0.0, 0.0],
    ),
}

APIS = {
    "nc_to_dataframe": lambda p: nc_to_dataframe(p)[0].to_dicts(),
    "nc_to_batches": lambda p: [
        row for batch in nc_to_batches(p, batch_size=2) for row in batch.to_dicts()
    ],
    "nc_to_rows": lambda p: [row for _, row in nc_to_rows(p)],
}


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("name", ERRORS)
def test_an_arithmetic_fault_is_an_error_on_its_line(name, api):
    program, kind, line, part = ERRORS[name]
    with pytest.raises(NcError) as excinfo:
        APIS[api](program)
    error = excinfo.value
    assert error.kind == kind
    assert error.line == line
    assert error.line_text == program.splitlines()[line - 1]
    assert part in " ".join(str(error).split())


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("name", LEGAL)
def test_legal_arithmetic_runs(name, api):
    program, expected = LEGAL[name]
    rows = APIS[api](program)
    last = {}
    for row in rows:
        last.update({key: value for key, value in row.items() if value is not None})
    assert [last["X"], last["Y"], last["Z"]] == expected
    for row in rows:
        assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))


@pytest.mark.parametrize("name", ERRORS)
def test_the_source_map_does_not_report_a_run_error(name):
    program = ERRORS[name][0]
    blocks = nc_source_map(program).blocks
    assert blocks["diagnostic"].to_list() == [None] * blocks.height


# Runs in a child process: the execution path is chosen by the environment.
CHILD = """
import json, sys
from nc_gcode_interpreter import NcError, nc_to_dataframe

results = {}
for name, program in json.load(sys.stdin).items():
    try:
        nc_to_dataframe(program)
        results[name] = None
    except NcError as error:
        results[name] = [error.kind, error.line, " ".join(str(error).split())]
json.dump(results, sys.stdout)
"""


@pytest.mark.parametrize(
    ("stage1", "vm", "stream"), list(itertools.product("01", "01", ("0", None)))
)
def test_arithmetic_errors_on_every_execution_path(stage1, vm, stream):
    env = {**os.environ, "NC_STAGE1": stage1, "NC_VM": vm}
    env.pop("NC_STREAM_MIN_BYTES", None)
    if stream is not None:
        env["NC_STREAM_MIN_BYTES"] = stream
    child = subprocess.run(
        [sys.executable, "-c", CHILD],
        input=json.dumps({name: case[0] for name, case in ERRORS.items()}),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    )
    results = json.loads(child.stdout)
    assert results.keys() == ERRORS.keys()
    for name, result in results.items():
        _, kind, line, part = ERRORS[name]
        assert result is not None, name
        assert result[:2] == [kind, line], name
        assert part in result[2], name


def test_a_var_parameter_takes_a_variable_of_its_own_type():
    subprograms = {"SUBA": "PROC SUBA(VAR INT PP)\nG1 F1 X=1\nM17\n"}
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe("R1=2.5\nSUBA(R1)\nG1 F1 Y=R1\n", subprograms=subprograms)
    assert excinfo.value.line == 2
    assert "is of type REAL, and the parameter of type INT" in str(excinfo.value)
    frame, _ = nc_to_dataframe(
        "DEF INT NN=2.5\nSUBA(NN)\nG1 F1 Y=NN\n", subprograms=subprograms
    )
    assert frame["Y"][-1] == 3.0


def test_a_message_shows_a_huge_value_in_exponent_form():
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe("R1=1EX200\nR2=POT(R1)\n")
    assert "POT(1e200) gives no finite number" in str(excinfo.value)


VAR_SUBPROGRAMS = {
    "SI": "PROC SI(VAR INT PP)\nPP=PP+1\nM17\n",
    "SR": "PROC SR(VAR REAL PP)\nPP=PP+0.5\nM17\n",
}


@pytest.mark.parametrize(("call", "expected"), [("SI", 3.0), ("SR", 2.5)])
def test_a_var_argument_of_unknown_type_is_not_refused(call, expected):
    # The type of a variable is not part of a resumed state, of `variables` or of a system variable.
    _, state = nc_to_dataframe(
        "DEF INT NN=2\nG1 F1 X=NN\n", subprograms=VAR_SUBPROGRAMS
    )
    _, resumed = nc_to_dataframe(
        f"{call}(NN)\n", start=state, subprograms=VAR_SUBPROGRAMS
    )
    assert resumed["symbol_table"]["NN"] == expected
    _, supplied = nc_to_dataframe(
        f"{call}(CNT)\n",
        variables={"CNT": 2},
        allow_undefined_variables=True,
        subprograms=VAR_SUBPROGRAMS,
    )
    assert supplied["symbol_table"]["CNT"] == expected
    _, marker = nc_to_dataframe(
        f"$AC_MARKER[1]=2\n{call}($AC_MARKER[1])\n", subprograms=VAR_SUBPROGRAMS
    )
    assert marker["symbol_table"]["$AC_MARKER[1]"] == expected


@pytest.mark.parametrize(
    ("program", "passed", "parameter"),
    [
        ("R1=1\nSI(R1)\n", "REAL", "INT"),
        ("DEF INT NN=1\nSR(NN)\n", "INT", "REAL"),
        ("DEF REAL QQ=1\nSI(QQ)\n", "REAL", "INT"),
    ],
)
def test_a_var_argument_of_a_known_other_type_is_refused(program, passed, parameter):
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(program, subprograms=VAR_SUBPROGRAMS)
    assert excinfo.value.line == 2
    expected = f"is of type {passed}, and the parameter of type {parameter}"
    assert expected in str(excinfo.value)


def test_an_arithmetic_error_has_its_own_kind_and_isnumber_is_false():
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe("R1=0\nR2=7 DIV R1\n")
    assert (excinfo.value.kind, excinfo.value.line) == ("arithmetic_error", 2)
    assert str(excinfo.value).lstrip().startswith("Arithmetic error on line 2")
    frame, _ = nc_to_dataframe('G1 F1 X=ISNUMBER("1EX999") Y=ISNUMBER("1EX9")\n')
    assert (frame["X"][0], frame["Y"][0]) == (0.0, 1.0)


def test_a_fault_in_a_subprogram_is_an_error_of_the_call():
    # The call wraps every error of the body: its kind, with the line of the call.
    subprograms = {"SUBD": "PROC SUBD(REAL PP)\nR2=1/PP\nM17\n"}
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe("G1 F1 X0\nSUBD(0)\n", subprograms=subprograms)
    error = excinfo.value
    assert (error.kind, error.line) == ("parse_context", 2)
    assert "Division (/) by zero" in str(error)
