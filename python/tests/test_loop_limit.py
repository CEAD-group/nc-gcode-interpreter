"""iteration_limit bounds every loop form on every execution path (#179)."""

import itertools
import json
import os
import subprocess
import sys

import pytest

LIMIT = 50
# Seconds a child may take; a run takes well under one.
TIMEOUT = 20

# name -> (program, line of the loop_limit error, or the row count of a full run)
CASES = {
    "counter reset": ("FOR R1=1 TO 2\nR1=1\nENDFOR\nG1 X1 F1\n", "error", 1),
    "counter reset with motion": (
        "G1 F1\nFOR R1=1 TO 2\nX=R1\nR1=1\nENDFOR\n",
        "error",
        2,
    ),
    "counter moves backwards": ("G1 F1\nFOR R1=1 TO 5\nR1=R1-2\nENDFOR\n", "error", 2),
    "inner counter reset": (
        "FOR R2=1 TO 3\nFOR R1=1 TO 2\nR1=1\nENDFOR\nENDFOR\n",
        "error",
        2,
    ),
    "outer counter reset": (
        "FOR R2=1 TO 3\nFOR R1=1 TO 2\nR2=1\nENDFOR\nENDFOR\n",
        "error",
        1,
    ),
    "as many passes as the limit": (
        f"G1 F1\nFOR R1=1 TO {LIMIT}\nX=R1\nENDFOR\n",
        "error",
        2,
    ),
    "one pass below the limit": (
        f"G1 F1\nFOR R1=1 TO {LIMIT - 1}\nX=R1\nENDFOR\n",
        "rows",
        LIMIT,
    ),
    # The limit holds per loop entry: 40 * 40 passes in total run with a limit of 50.
    "nested loops": (
        "G1 F1\nFOR R2=1 TO 40\nFOR R1=1 TO 40\nX=R1\nENDFOR\nENDFOR\n",
        "rows",
        1601,
    ),
    "while with the same reset": ("R1=1\nWHILE R1<2\nR1=1\nENDWHILE\n", "error", 2),
}

# Runs in a child process, so a loop that never ends fails on the timeout.
CHILD = """
import json, sys
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe, nc_to_rows

limit, cases = json.load(sys.stdin)
apis = {
    "nc_to_dataframe": lambda p: nc_to_dataframe(p, iteration_limit=limit)[0].height,
    "nc_to_batches": lambda p: sum(
        b.height for b in nc_to_batches(p, iteration_limit=limit, batch_size=7)
    ),
    "nc_to_rows": lambda p: sum(1 for _ in nc_to_rows(p, iteration_limit=limit)),
}
results = {}
for name, program in cases.items():
    for api, call in apis.items():
        try:
            results[f"{name} / {api}"] = ["rows", call(program), None]
        except NcError as error:
            results[f"{name} / {api}"] = [error.kind, error.line, error.line_text]
            results[f"{name} / {api}"] += [str(error)] if error.line is None else []
json.dump(results, sys.stdout)
"""


@pytest.mark.parametrize(
    ("stage1", "vm", "stream"), list(itertools.product("01", "01", ("0", None)))
)
def test_loop_limit_on_every_execution_path(stage1, vm, stream):
    env = {**os.environ, "NC_STAGE1": stage1, "NC_VM": vm}
    env.pop("NC_STREAM_MIN_BYTES", None)
    if stream is not None:
        env["NC_STREAM_MIN_BYTES"] = stream
    programs = {name: case[0] for name, case in CASES.items()}
    child = subprocess.run(
        [sys.executable, "-c", CHILD],
        input=json.dumps([LIMIT, programs]),
        capture_output=True,
        text=True,
        env=env,
        timeout=TIMEOUT,
        check=True,
    )
    results = json.loads(child.stdout)
    assert len(results) == 3 * len(CASES)
    for key, result in results.items():
        program, outcome, value = CASES[key.split(" / ")[0]]
        if outcome == "error":
            line_text = program.splitlines()[value - 1]
            assert result == ["loop_limit", value, line_text], key
        else:
            assert result == ["rows", value, None], key


def test_default_limit_runs_a_loop_of_a_thousand_passes():
    child = subprocess.run(
        [sys.executable, "-c", CHILD],
        input=json.dumps([10000, {"loop": "G1 F1\nFOR R1=1 TO 1000\nX=R1\nENDFOR\n"}]),
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=True,
    )
    assert set(map(tuple, json.loads(child.stdout).values())) == {("rows", 1001, None)}


def test_the_message_names_the_parameter_to_raise():
    from nc_gcode_interpreter import NcError, nc_to_dataframe

    with pytest.raises(NcError) as info:
        nc_to_dataframe("G1 F1\nFOR R1=1 TO 9\nX=R1\nENDFOR\n", iteration_limit=5)
    assert str(info.value) == (
        "Loop limit of 5 reached on line 2: FOR R1=1 TO 9"
        " (raise iteration_limit to allow more passes)"
    )


@pytest.mark.parametrize(("stage1", "vm"), [("0", "0"), ("1", "0"), ("1", "1")])
def test_an_iteration_limit_below_one_is_refused(stage1, vm):
    env = {**os.environ, "NC_STAGE1": stage1, "NC_VM": vm}
    programs = {"plain": "G1 X1 F1\n", "loop": "FOR R1=1 TO 2\nENDFOR\n"}
    child = subprocess.run(
        [sys.executable, "-c", CHILD],
        input=json.dumps([0, programs]),
        capture_output=True,
        text=True,
        env=env,
        timeout=TIMEOUT,
        check=True,
    )
    results = json.loads(child.stdout)
    assert len(results) == 6
    message = "Invalid iteration_limit: must be at least 1, got 0"
    for key, result in results.items():
        assert result == ["invalid_input", None, None, message], key
