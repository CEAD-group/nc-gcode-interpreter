"""Subprogram execution, M-function replacement and external variables (#48).

The cycles here are synthetic: they have the shapes of machine cycles (a
parameterised move with a position guard, a wait on an input, a tool change on
M6) and no relation to any real machine's files.
"""

import polars as pl
import pytest
from nc_gcode_interpreter import NcError, nc_source_map, nc_to_batches, nc_to_dataframe

GUARD = """PROC AT_POSE(VAR BOOL RESULT, VAR REAL POSE[2], REAL TOLERANCE)
RESULT = FALSE
IF (ABS($AA_IM[X] - POSE[0]) < TOLERANCE) AND (ABS($AA_IM[Y] - POSE[1]) < TOLERANCE)
RESULT = TRUE
ENDIF
RET
"""

GOTO_POSE = """PROC GOTO_POSE(INT TARGET) SAVE
DEF BOOL AT_START
AT_POSE(AT_START, HOME, 0.5)
IF NOT AT_START
SETAL(65000)
GOTOF DONE
ENDIF
TRAFOOF
IF TARGET == 1
G1 X=PARK[0] Y=PARK[1] F=PARK_FEED
ENDIF
DONE:
M17
"""

GUD = "DEF REAL HOME[2]=SET(0, 0)\nDEF REAL PARK[2]=SET(100, 50)\nDEF REAL PARK_FEED=3000\n"


class Machine:
    """Answers position and I/O variables; records what it is asked."""

    names = ("$AA_IM", "$A_IN", "$A_OUT")

    def __init__(self, position: dict[str, float], ready_after: int = 0):
        self.position = position
        self.ready_after = ready_after
        self.outputs: dict[int, float] = {}
        self.rows_seen = 0
        self.log: list[tuple] = []

    def read(self, name, indices):
        self.log.append(("read", name, indices, self.rows_seen))
        if name == "$AA_IM":
            return self.position[indices[0]]
        self.ready_after -= 1
        return 1.0 if self.ready_after < 0 else 0.0

    def write(self, name, indices, value):
        self.log.append(("write", name, indices, value, self.rows_seen))
        self.outputs[indices[0]] = value


def test_pose_cycle_with_position_guard():
    machine = Machine({"X": 0.0, "Y": 0.2})
    df, _ = nc_to_dataframe(
        "G1 F1000 X0 Y0\nGOTO_POSE(1)\nG1 X5\n",
        definitions=[GUD],
        subprograms={"GOTO_POSE": GOTO_POSE, "AT_POSE": GUARD},
        external_variables=machine,
        include_line_numbers=True,
    )
    moves = df.filter(
        pl.col("subprogram") == "GOTO_POSE", pl.col("subprogram_line") == 10
    )
    assert moves.select("X", "Y", "F", "line_no").row(0) == (100.0, 50.0, 3000.0, 2)
    assert "TRAFOOF" in df["non_returning_function_call"].to_list()
    assert df["X"].to_list()[-1] == 5.0
    # The guard asked for the actual position by axis name.
    assert [entry[:3] for entry in machine.log] == [
        ("read", "$AA_IM", ("X",)),
        ("read", "$AA_IM", ("Y",)),
    ]


def test_guard_failure_takes_the_abort_branch():
    machine = Machine({"X": 30.0, "Y": 0.0})
    df, _ = nc_to_dataframe(
        "G1 F1000 X0 Y0\nGOTO_POSE(1)\n",
        definitions=[GUD],
        subprograms={"GOTO_POSE": GOTO_POSE, "AT_POSE": GUARD},
        external_variables=machine,
    )
    calls = df["non_returning_function_call"].to_list()
    assert "SETAL(65000)" in calls
    assert "TRAFOOF" not in calls
    assert 100.0 not in df["X"].to_list()


def test_provider_is_asked_after_the_preceding_rows_were_yielded():
    wait = "PROC CLAMP\n$A_OUT[3] = 1\nWHILE $A_IN[5] == 0\nG4 F0.5\nENDWHILE\nG1 Z10\n"
    machine = Machine({}, ready_after=2)
    heights = []
    for batch in nc_to_batches(
        "G1 F1000 X0 Z0\nCLAMP\nG1 X1\n",
        subprograms={"clamp": wait},
        external_variables=machine,
    ):
        machine.rows_seen += batch.height
        heights.append(batch.height)
    # Two rows precede the write; each failed poll adds one dwell row.
    assert machine.log == [
        ("write", "$A_OUT", (3,), 1.0, 2),
        ("read", "$A_IN", (5,), 2),
        ("read", "$A_IN", (5,), 3),
        ("read", "$A_IN", (5,), 4),
    ]
    assert machine.outputs == {3: 1.0}
    assert sum(heights) == 6


def test_m_function_runs_the_tool_change_cycle_also_from_inside_a_cycle():
    tool_change = "PROC TC\nG1 Z200\nM6\nG1 Z=T\n"
    attach = 'PROC ATTACH(STRING[16] KIND)\nT0 M6\nMSG("loading " << KIND)\n'
    df, _ = nc_to_dataframe(
        'G1 F1000 X0 Z0\nT2 M6\nATTACH("SPINDLE")\n',
        subprograms={"TC": tool_change, "ATTACH": attach},
        m_function_subprograms={6: "TC"},
    )
    assert df["subprogram"].drop_nulls().unique().sort().to_list() == [
        "ATTACH",
        "ATTACH/TC",
        "TC",
    ]
    assert df.filter(pl.col("subprogram") == "TC")["Z"].to_list() == [200.0, 200.0, 2.0]
    assert df.filter(pl.col("subprogram") == "ATTACH/TC")["Z"].to_list() == [
        200.0,
        200.0,
        0.0,
    ]


def test_unresolved_calls_and_plain_m_codes_are_unchanged():
    program = "G1 F1000 X0\nOTHER(1)\nM6\nG1 X1\n"
    plain, _ = nc_to_dataframe(program)
    with_subs, _ = nc_to_dataframe(program, subprograms={"UNUSED": "G1 F1000 X9\n"})
    assert with_subs.equals(plain)
    assert "subprogram" not in plain.columns


def test_locals_do_not_leak_between_levels():
    sub = "PROC BUMP(VAR REAL TOTAL)\nDEF REAL STEP=5\nTOTAL=TOTAL+STEP\n"
    df, state = nc_to_dataframe(
        "DEF REAL STEP=1, SUM=10\nBUMP(SUM)\nG1 F1000 X=SUM Y=STEP\n",
        subprograms={"BUMP": sub},
    )
    assert df.select("X", "Y").row(-1) == (15.0, 1.0)
    assert state["symbol_table"]["STEP"] == 1.0
    with pytest.raises(NcError, match="SECRET"):
        nc_to_dataframe(
            "DEF REAL SECRET=1\nPEEK\n", subprograms={"PEEK": "G1 F1000 X=SECRET\n"}
        )


def test_errors_name_the_call_and_the_subprogram_line():
    with pytest.raises(NcError) as raised:
        nc_to_dataframe(
            "G1 F1000 X0\nBROKEN\n", subprograms={"BROKEN": "G1 F1000 X1\nG1 X=UNDEFINED_NAME\n"}
        )
    message = str(raised.value)
    assert raised.value.line == 2
    assert (
        "subprogram BROKEN" in message
        and "UNDEFINED_NAME" in message
        and "line 2" in message
    )
    with pytest.raises(NcError, match="2 arguments passed, the PROC header declares 1"):
        nc_to_dataframe("ONE(1, 2)\n", subprograms={"ONE": "PROC ONE(INT COUNT)\n"})
    with pytest.raises(NcError, match="nested more than"):
        nc_to_dataframe("AGAIN\n", subprograms={"AGAIN": "AGAIN\n"})
    with pytest.raises(NcError, match="not among the supplied subprograms"):
        nc_to_dataframe("M6\n", m_function_subprograms={6: "MISSING"})


def test_provider_exception_propagates_unchanged():
    class Stopped(Exception):
        pass

    class NoPlc:
        names = ("$A_DBB",)

        def read(self, name, indices):
            raise Stopped(f"{name}{list(indices)} has no model")

    with pytest.raises(Stopped, match=r"\$A_DBB\[4\] has no model"):
        list(
            nc_to_batches(
                "G1 F1000 X0\nIF $A_DBB[4] == 1\nG1 X1\nENDIF\n", external_variables=NoPlc()
            )
        )
    # A write to a provider without `write` is an error, not a dropped value.
    with pytest.raises(AttributeError):
        nc_to_dataframe("$A_DBB[4] = 1\n", external_variables=NoPlc())


def test_header_declaration_and_return_are_not_calls():
    df, _ = nc_to_dataframe("PROC MAIN SAVE\nEXTERN HELPER(INT)\nG1 F1000 X1\nRET\nG1 X2\n")
    assert df["X"].to_list() == [1.0]
    assert "non_returning_function_call" not in df.columns


class Station:
    """Serves a STRING state, a frame variable and machine-axis positions."""

    names = ("STATION_STATE", "$P_UIFR", "$AA_IW")

    def __init__(self, state: str):
        self.state = state
        self.writes: list[tuple] = []
        self.reads: list[tuple] = []

    def read(self, name, indices):
        self.reads.append((name, indices))
        if name == "STATION_STATE":
            return self.state
        return 12.5

    def write(self, name, indices, value):
        self.writes.append((name, indices, value))


def test_definition_file_attributes_are_accepted_and_ignored():
    gud = (
        "DEF CHAN SYNRW REAL REACH[4]\n"
        "DEF NCK APW 4 INT COUNT\n"
        "DEF CHAN REAL APWB 7 LLI 0 ULI 100.5 PHU 4 LIMITED = 5\n"
        "DEF CHAN CHAR CODE\n"
        "REDEF COUNT APW 7\n"
        "REDEF LIMITED PRLOC\n"
    )
    _, state = nc_to_dataframe("COUNT = COUNT + 2\nREACH[3] = LIMITED\n", definitions=[gud])
    assert state["symbol_table"]["COUNT"] == 2
    assert state["symbol_table"]["REACH[3]"] == 5
    # A name that only starts like an attribute stays a variable.
    _, state = nc_to_dataframe("DEF REAL CHANNEL = 3\n")
    assert state["symbol_table"]["CHANNEL"] == 3


def test_redef_with_a_value_fails_loudly():
    with pytest.raises(NcError):
        nc_to_dataframe("DEF REAL A\nREDEF A INIPO(5)\n")


def test_string_comparison_in_conditions():
    program = (
        'DEF STRING[20] KIND = "MILL"\n'
        'IF (KIND == "MILL")\nX1\nENDIF\n'
        'IF KIND <> "MILL"\nX2\nENDIF\n'
        'IF ("MILL" == KIND) AND (KIND <> "mill")\nX3\nENDIF\n'
        'R1 = (KIND == "DRILL")\n'
    )
    df, state = nc_to_dataframe(program)
    assert df["X"].drop_nulls().to_list() == [1.0, 3.0]
    assert state["symbol_table"]["R1"] == 0


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('IF KIND < "MILL" GOTOF END', "== and <>"),
        ("IF KIND == 1 GOTOF END", "compared with a number"),
        ('R1 = 1 + "A"', "cannot be used as a number"),
    ],
)
def test_string_misuse_in_expressions_is_an_error(line, message):
    with pytest.raises(NcError, match=message):
        nc_to_dataframe(f'DEF STRING[20] KIND = "MILL"\n{line}\nEND:\n')


def test_served_string_variable_is_read_as_text_in_a_comparison():
    program = 'IF (STATION_STATE == "READY")\nX1\nELSE\nX2\nENDIF\n'
    station = Station("READY")
    df, _ = nc_to_dataframe(program, external_variables=station)
    assert df["X"].drop_nulls().to_list() == [1.0]
    assert station.reads == [("STATION_STATE", ())]
    # A number where the program needs text is the provider's error.
    station.read = lambda name, indices: 1.0
    with pytest.raises(TypeError):
        nc_to_dataframe(program, external_variables=station)


def test_frame_assignment_reaches_the_provider():
    station = Station("READY")
    program = "R1 = 90\n$P_UIFR[7] = CTRANS(X, 10, Y, R1 / 2) : CROT(Z, R1)\nX = $AA_IW[AX1]\n"
    df, _ = nc_to_dataframe(program, external_variables=station)
    assert station.writes == [("$P_UIFR", (7,), [("CTRANS", ("X", 10.0, "Y", 45.0)), ("CROT", ("Z", 90.0))])]
    assert station.reads == [("$AA_IW", ("AX1",))]
    assert df["X"].drop_nulls().to_list() == [12.5]
    with pytest.raises(NcError, match="external_variables"):
        nc_to_dataframe("$P_UIFR[7] = CTRANS(X, 10)\n")


def test_transformation_column_is_modal():
    program = "X1\nTRAORI(1)\nX2\nCALLED(1)\nX3\nTRAFOOF\nX4\n"
    df, _ = nc_to_dataframe(program)
    assert df["transformation"].to_list() == [None, "TRAORI(1)", "TRAORI(1)", "TRAORI(1)", "TRAORI(1)", "TRAFOOF", "TRAFOOF"]
    assert df["non_returning_function_call"].drop_nulls().to_list() == ["TRAORI(1)", "CALLED(1)", "TRAFOOF"]
    assert "transformation" not in nc_to_dataframe("X1\nCALLED(1)\n")[0].columns


def test_stop_on_setal_reports_the_alarm_and_the_call_path():
    cycles = {"OUTER": "PROC OUTER\nINNER\nM17\n", "INNER": 'PROC INNER\nX1\nSETAL(65010, "no tool")\nX2\nM17\n'}
    df, _ = nc_to_dataframe("OUTER\n", subprograms=cycles)
    assert df["X"].drop_nulls().unique(maintain_order=True).to_list() == [1.0, 2.0]
    with pytest.raises(NcError) as error:
        nc_to_dataframe("OUTER\n", subprograms=cycles, stop_on_setal=True)
    text = str(error.value)
    assert 'SETAL(65010, "no tool")' in text
    assert "OUTER" in text and "INNER" in text


def test_required_subprogram_that_is_not_supplied_is_an_error():
    cycles = {"OUTER": "PROC OUTER\nATTACH(2)\nM17\n"}
    df, _ = nc_to_dataframe("OUTER\n", subprograms=cycles)
    assert "ATTACH(2)" in df["non_returning_function_call"].to_list()
    with pytest.raises(NcError, match="ATTACH is a required subprogram") as error:
        nc_to_dataframe("OUTER\n", subprograms=cycles, required_subprograms=["attach"])
    assert "OUTER" in str(error.value)


def test_array_assignment_with_set_and_rep_outside_a_definition():
    program = (
        "DEF REAL POSE[8]\nDEF REAL GRID[2,3]\n"
        "POSE[0] = SET( 0.000, -30.000, -70.000, 0.000, 19.656, 0.000, 3000, 25000) ; taught\n"
        "POSE[2] = SET(7, , 9)\n"
        "GRID[0,2] = SET(1, 2, 3)\n"
        "POSE[6] = REP(5, 2)\n"
    )
    _, state = nc_to_dataframe(program)
    table = state["symbol_table"]
    assert [table[f"POSE[{i}]"] for i in range(8)] == [0, -30, 7, 0, 9, 0, 5, 5]
    assert (table["GRID[0,2]"], table["GRID[1,0]"], table["GRID[1,1]"]) == (1, 2, 3)
    with pytest.raises(NcError, match="not a defined array"):
        nc_to_dataframe("UNKNOWN[0,0] = SET(1, 2)\n")


@pytest.mark.parametrize("line", ["L6 P2", "L6 P=2", "L6 P = 1 + 1", "l6 p2"])
def test_repetition_count_without_a_body_keeps_name_and_count(line):
    df, state = nc_to_dataframe(f"G1 F1000 X0\n{line}\nX1\n")
    assert df["non_returning_function_call"].to_list() == [None, line[:2], None]
    assert df["call_repetitions"].to_list() == [None, 2, None]
    assert "P" not in state["symbol_table"]


def test_repetition_count_runs_the_body_that_many_times():
    sub = "PROC STEP(REAL DX, VAR REAL AT)\nAT = AT + DX\nG1 F1000 X=AT\nM17\n"
    df, _ = nc_to_dataframe(
        "DEF REAL POS = 0\nR1 = 5\nSTEP(R1, POS) P3\nG1 Y1\n",
        subprograms={"STEP": sub},
    )
    moves = df.filter(pl.col("subprogram") == "STEP", pl.col("subprogram_line") == 3)
    assert moves["X"].to_list() == [5.0, 10.0, 15.0]
    assert df["non_returning_function_call"].drop_nulls().to_list() == ["STEP(R1, POS)"]
    assert df["call_repetitions"].drop_nulls().to_list() == [3]
    assert df["Y"].to_list()[-1] == 1.0


def test_repetition_arguments_are_passed_once():
    # Manual 4.2.3.3: the parameters are transferred only on the first run.
    sub = "PROC SHIFT(REAL DX)\nR1 = R1 + 1\nG1 F1000 X=DX\n"
    df, state = nc_to_dataframe("R1 = 1\nSHIFT(R1) P=2\n", subprograms={"SHIFT": sub})
    moves = df.filter(pl.col("subprogram") == "SHIFT", pl.col("subprogram_line") == 3)
    assert moves["X"].to_list() == [1.0, 1.0]
    assert state["symbol_table"]["R1"] == 3


@pytest.mark.parametrize("count", ["P0", "P=0.5", "P=10000"])
def test_repetition_count_out_of_range_is_an_error(count):
    with pytest.raises(NcError, match="number of program repetitions"):
        nc_to_dataframe(f"L6 {count}\n")


def test_pcall_calls_the_named_subprogram(capfd):
    df, _ = nc_to_dataframe("G1 F1000 X0\nPCALL L6\nPCALL SHAFT(1, 2) P2\n")
    assert df["non_returning_function_call"].drop_nulls().to_list() == ["L6", "SHAFT(1, 2)"]
    assert df["call_repetitions"].drop_nulls().to_list() == [2]
    sub = "PROC SHAFT(REAL LEN)\nG1 F1000 X=LEN\n"
    df, _ = nc_to_dataframe(
        "PCALL/_N_WKS_DIR/_N_SHAFT_WPD/SHAFT(7)\n", subprograms={"SHAFT": sub}
    )
    assert df.filter(pl.col("subprogram") == "SHAFT")["X"].to_list() == [7.0]
    assert "PCALL path '/_N_WKS_DIR/_N_SHAFT_WPD/' (line 1) is not interpreted" in capfd.readouterr().err
    with pytest.raises(NcError):
        nc_to_dataframe("PCALL\n")


@pytest.mark.parametrize("line", ["FOO BAR", "FOO(1) BAR(2)", "G1 X1 FOO TRAFOOF", "FOO P2 BAR"])
def test_two_calls_in_one_block_are_an_error(line):
    with pytest.raises(NcError, match="in the same block"):
        nc_to_dataframe(f"G1 F100 X0\n{line}\n")
    with pytest.raises(NcError, match="in the same block"):
        nc_to_dataframe(f"G1 F100 X0\n{line}\n", subprograms={"FOO": "G1 X2\n"})


M_REPLACEMENTS = {
    "subprograms": {
        "FOO": "G1 F100 X2\n",
        "TC": "G0 Z50\nM07\nM07 FOO\n",
        "COOL": "G0 Z60\n",
    },
    "m_function_subprograms": {6: "TC", 7: "COOL"},
}


@pytest.mark.parametrize(
    "line",
    [
        "M06 FOO",
        "FOO M06",
        "G1 X1 M06 FOO",
        "M06 FOO P2",
        "M06 M06",
        "M06 M07",
        "M06 M30",
        "M30 M06",
        "M06 M17",
        "M06 M2",
    ],
)
@pytest.mark.parametrize("stage1", ["0", "1"])
def test_a_replaced_m_function_shares_its_block_with_no_call_return_or_end(line, stage1, monkeypatch):
    # Basic Functions 3.17.2.1, alarm 14016.
    monkeypatch.setenv("NC_STAGE1", stage1)
    with pytest.raises(NcError, match="alarm 14016") as raised:
        nc_to_dataframe(f"G1 F100 X0\n{line}\n", **M_REPLACEMENTS)
    assert raised.value.line == 2
    diagnostics = nc_source_map(f"G1 F100 X0\n{line}\n", **M_REPLACEMENTS).blocks["diagnostic"].to_list()
    assert diagnostics[0] is None
    assert "alarm 14016" in diagnostics[1]
    # Without the replacements the M functions are ordinary words.
    nc_to_dataframe(f"G1 F100 X0\n{line}\n", subprograms=M_REPLACEMENTS["subprograms"])


@pytest.mark.parametrize("line", ['M06 MSG("a")', 'MSG("a") M06', "M06 STOPRE", "M06 SETAL(1)", "M06 CYCLE9(1)"])
@pytest.mark.parametrize("stage1", ["0", "1"])
def test_a_replaced_m_function_runs_beside_a_call_that_only_reaches_the_output(line, stage1, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", stage1)
    df, _ = nc_to_dataframe(f"{line}\n", **M_REPLACEMENTS)
    assert df["subprogram"].to_list() == [None, "TC", "TC", "TC", "TC/FOO"]
    assert df["non_returning_function_call"][0] == line.replace("M06", "").strip()
    assert nc_source_map(f"{line}\n", **M_REPLACEMENTS).blocks["diagnostic"].drop_nulls().len() == 0


@pytest.mark.parametrize("stage1", ["0", "1"])
def test_no_m_function_is_replaced_within_a_replacement_subprogram(stage1, monkeypatch):
    # TC programs M07 and `M07 FOO`: COOL does not run there, and the call is valid.
    monkeypatch.setenv("NC_STAGE1", stage1)
    df, _ = nc_to_dataframe("M06\nM07\n", **M_REPLACEMENTS)
    assert df["subprogram"].to_list() == [None, "TC", "TC", "TC", "TC/FOO", None, "COOL"]


@pytest.mark.parametrize("vm", ["0", "1"])
@pytest.mark.parametrize("stage1", ["0", "1"])
def test_a_replacement_subprogram_called_by_its_name_is_an_ordinary_subprogram(stage1, vm, monkeypatch):
    # Only a level that a replacement opened suspends replacement, not a call of the same file.
    monkeypatch.setenv("NC_STAGE1", stage1)
    monkeypatch.setenv("NC_VM", vm)
    replacements = {
        "subprograms": {"TC": "G0 Z50\n", "COOL": "G0 Z60\nM06\n"},
        "m_function_subprograms": {6: "TC", 7: "COOL"},
    }
    df, _ = nc_to_dataframe("COOL\n", **replacements)
    assert df["subprogram"].to_list() == [None, "COOL", "COOL", "COOL/TC"]
    df, _ = nc_to_dataframe("M07\n", **replacements)
    assert df["subprogram"].to_list() == [None, "COOL", "COOL"]


@pytest.mark.parametrize("body", ["Z30\nM06 FOO\n", "Z30\nM06 M17\n", "Z30\nM08\n"])
def test_the_map_has_the_errors_of_a_replacement_subprogram_called_by_its_name(body):
    replacements = {
        "subprograms": {"TC": "G0 Z50\n", "COOL": body, "FOO": "Z1\n"},
        "m_function_subprograms": {6: "TC", 7: "COOL", 8: "MISSING"},
    }
    with pytest.raises(NcError) as raised:
        nc_to_dataframe("COOL\n", **replacements)
    blocks = nc_source_map("COOL\n", **replacements).blocks
    flagged = blocks.filter(pl.col("diagnostic").is_not_null())
    assert flagged["source"].to_list() == ["COOL"]
    assert flagged["line"].to_list() == [2]
    assert flagged["diagnostic"][0] in str(raised.value)


def test_a_replacement_subprogram_named_only_by_itself_replaces_no_m_function():
    # Its PROC line names it, and only a replacement reaches it, so `M07 FOO` there is valid.
    replacements = {
        "subprograms": {"TC": "PROC TC\nG0 Z50\nM07 FOO\nM17\n", "COOL": "G0 Z60\n", "FOO": "Z1\n"},
        "m_function_subprograms": {6: "TC", 7: "COOL"},
    }
    nc_to_dataframe("M06\n", **replacements)
    assert nc_source_map("M06\n", **replacements).blocks["diagnostic"].drop_nulls().len() == 0


def test_keyword_g_commands_next_to_a_call_stay_g_commands():
    df, _ = nc_to_dataframe("G1 F1000 X0\nSOFT FOO\n")
    assert df["non_returning_function_call"].drop_nulls().to_list() == ["FOO"]


class Recorder:
    """Serves the given names with one value and records every call."""

    def __init__(self, names, value=0.0):
        self.names = names
        self.value = value
        self.calls = []

    def read(self, name, indices):
        self.calls.append(("read", name, indices))
        return self.value

    def write(self, name, indices, value):
        self.calls.append(("write", name, indices, value))


@pytest.mark.parametrize(
    "definition, name",
    [
        ("DEF REAL APR1=3", "APR1"),
        ("DEF REAL CHAN=5", "CHAN"),
        ("DEF INT NCK=2", "NCK"),
        ("DEF REAL PHU2=1", "PHU2"),
        ("DEF REAL LLI5=3, ULI2=4", "LLI5"),
        ("DEF NCK REAL SYNR=1", "SYNR"),
    ],
)
def test_a_variable_may_be_spelled_like_a_definition_attribute(definition, name):
    df, state = nc_to_dataframe(f"{definition}\nG1 F1000 X={name}\n")
    assert "non_returning_function_call" not in df.columns
    assert df["X"].to_list() == [state["symbol_table"][name]]


def test_for_counter_and_local_names_cannot_be_external_variables():
    served = Recorder(["CNT"])
    with pytest.raises(NcError, match="FOR counter 'CNT' is an external variable"):
        nc_to_dataframe("FOR CNT=1 TO 2\nG1 X=CNT\nENDFOR\n", external_variables=served)
    assert served.calls == []
    with pytest.raises(NcError, match="parameter CNT of the PROC header has the name of an external variable"):
        nc_to_dataframe("FOO(3)\n", subprograms={"FOO": "PROC FOO(REAL CNT)\nG1 X=CNT\n"}, external_variables=served)
    with pytest.raises(NcError, match="'CNT' is an external variable; the program cannot define"):
        nc_to_dataframe("FOO\n", subprograms={"FOO": "DEF REAL CNT=1\nG1 X=CNT\n"}, external_variables=served)


def test_a_string_cannot_be_assigned_to_an_external_variable():
    served = Recorder(["MYS"])
    with pytest.raises(NcError, match="'MYS' is an external variable; a string cannot be assigned"):
        nc_to_dataframe('MYS="abc"\n', external_variables=served)


@pytest.mark.parametrize(
    "call, runs",
    [("FOO P3", 3), ("FOO P=3", 3), ("FOO(1) P2", 2), ("FOO P=R1", 2), ("FOO P=(2)", 2)],
)
def test_repeat_count_after_a_supplied_call_runs_it(call, runs):
    df, state = nc_to_dataframe(
        f"R1=2\n{call}\nG1 F1000 X1\n", subprograms={"FOO": "PROC FOO(REAL Q=0)\nG1 F1000 Y1\nM17\n"}
    )
    assert df.filter(pl.col("subprogram_line") == 2).height == runs
    assert df["call_repetitions"].drop_nulls().to_list() == [runs]
    assert "P" not in state["symbol_table"]


@pytest.mark.parametrize("line", ["P3 FOO", "P=3 FOO", "G1 X1 P2 FOO(1)"])
def test_repeat_count_before_the_name_is_an_error(line):
    # Manual 4.2.3.3: the syntax is <program name> P<value>.
    for subprograms in (None, {"FOO": "G1 Y1\n"}):
        with pytest.raises(NcError, match="a repeat count follows the subprogram name"):
            nc_to_dataframe(f"{line}\n", subprograms=subprograms)


def test_save_restores_the_modal_g_functions_of_the_caller():
    body = "PROC FOO SAVE\nG91 G18\nG0 X5\n"
    df, _ = nc_to_dataframe("G90 G17 G1 X0 F100\nFOO\nX1\n", subprograms={"FOO": body})
    after = df.filter(pl.col("subprogram").is_null())[-1]
    assert after["gg14_wp_measure_mode"].item() == "G90"
    assert after["gg06_plane_select"].item() == "G17"
    assert after["gg01_motion"].item() == "G1"
    inside = df.filter(pl.col("subprogram") == "FOO")
    assert inside["gg14_wp_measure_mode"].to_list()[-1] == "G91"
    # Without SAVE the subprogram's G functions stay active.
    df, _ = nc_to_dataframe("G90 G17 G1 X0 F100\nFOO\nX1\n", subprograms={"FOO": body.replace(" SAVE", "")})
    assert df["gg14_wp_measure_mode"].to_list()[-1] == "G91"


def test_save_warns_when_the_value_before_the_call_is_unknown(capfd):
    nc_to_dataframe("G1 F1000 X0 F100\nFOO\nX1\n", subprograms={"FOO": "PROC FOO SAVE\nG18\nG1 X5\n"})
    assert "the value of gg06_plane_select before the call is not known" in capfd.readouterr().err


def test_var_parameter_keeps_a_direct_write_to_the_callers_variable():
    program = "R1=1\nR2=1\nF(R1, R2)\nG1 F1000 X=R1 Y=R2\n"
    df, _ = nc_to_dataframe(program, subprograms={"F": "PROC F(VAR REAL PA, VAR REAL PB)\nR1=5\nPB=7\nM17\n"})
    assert (df["X"].to_list()[-1], df["Y"].to_list()[-1]) == (5.0, 7.0)
    both = "PROC F(VAR REAL PA)\nR1=5\nPA=PA+1\nM17\n"
    with pytest.raises(NcError, match="wrote R1 both directly and through its VAR parameter PA"):
        nc_to_dataframe("R1=1\nF(R1)\n", subprograms={"F": both})


def test_var_parameter_named_like_the_callers_variable():
    """The parameter shadows the caller's variable; writing it is not a direct write."""
    program = "DEF BOOL FLAG\nFLAG = FALSE\nSUB(FLAG)\nIF FLAG\nX1\nENDIF\n"
    for body in ("PROC SUB(VAR BOOL FLAG)\nFLAG = TRUE\nM17\n", "PROC SUB(VAR BOOL OUTV)\nOUTV = TRUE\nM17\n"):
        df, _ = nc_to_dataframe(program, subprograms={"SUB": body})
        assert df["X"].to_list()[-1] == 1.0
    # The same with a global the caller passes under its own name.
    df, _ = nc_to_dataframe("R1=1\nSUB(R1)\nG1 F1000 X=R1\n", subprograms={"SUB": "PROC SUB(VAR REAL R1)\nR1=4\nM17\n"})
    assert df["X"].to_list()[-1] == 4.0


def test_ret_with_a_return_target_is_an_error():
    with pytest.raises(NcError, match="RET with arguments"):
        nc_to_dataframe("FOO\nG1 X1\n", subprograms={"FOO": "G1 F1000 Y1\nRET(\"LBL\")\n"})


def test_parameter_with_an_axis_name_is_an_error():
    with pytest.raises(NcError, match="parameter A of the PROC header has the name of an axis"):
        nc_to_dataframe("FOO(5)\n", subprograms={"FOO": "PROC FOO(REAL A)\nG1 X=A\n"})


def test_flattened_rows_keep_the_subprogram_columns():
    body = "G2 X10 Y0 I5 J0\nBSPLINE X20 Y5\nX30 Y0\nX40 Y5\nG1 X50\n"
    df, _ = nc_to_dataframe("G1 F1000 X0 Y0 F100\nFOO\nG1 X0\n", subprograms={"FOO": body}, flatten_tolerance=0.5)
    inside = df.filter(pl.col("subprogram_line").is_not_null())
    assert inside.height > 6
    assert inside["subprogram"].unique().to_list() == ["FOO"]
    assert sorted(inside["subprogram_line"].unique().to_list()) == [1, 2, 3, 4, 5]
    assert df.filter(pl.col("subprogram").is_null()).height == 3


@pytest.mark.parametrize(
    "line, message",
    [
        ("QA[1]=SET(1,2,3,4,5)", "more values than 'QA' has elements"),
        ("QA[2]=REP(1,2)", "more values than 'QA' has elements"),
        ("QU[0]=SET(1,2)", "'QU' is not a defined array"),
        ("QB[1]=SET(1,2)", "'QB' is not a defined array of this dimension"),
    ],
)
def test_array_assignment_stays_inside_the_declared_array(line, message):
    with pytest.raises(NcError, match=message):
        nc_to_dataframe(f"DEF REAL QA[3]\nDEF REAL QB[2,2]\n{line}\n")


def test_subprogram_names_that_differ_only_in_case_are_refused():
    with pytest.raises(ValueError, match="more than one entry for FOO"):
        nc_to_dataframe("FOO\n", subprograms={"foo": "G1 F1000 X1\n", "FOO": "G1 F1000 X2\n"})


class InputAndSpeed:
    """Serves one input and one plain variable; logs every access."""

    names = ("$A_IN", "SPEED")

    def __init__(self):
        self.log: list[tuple] = []

    def read(self, name, indices):
        self.log.append(("read", name, indices))
        return 2.0

    def write(self, name, indices, value):
        self.log.append(("write", name, indices, value))


SAVING = "PROC KEEPS_PLANE SAVE\nG18\nG1 Z5\nM17\n"
STRAIGHT = (
    "G1 F1000 X0 Y0 Z0 F100\nG17\nGOTO_X(5, 2)\nX1\nKEEPS_PLANE\nG2 X2 Y1 I1 J0\n"
    "T2 M6\nSPEED=4\nG1 X=$A_IN[1]\nF=(SPEED*2)\nE=IC(SPEED*0.5)\nOPAQUE(1)\nG1 X3\nM30\n"
)


@pytest.mark.parametrize("path", ["lines", "streaming"])
def test_structure_free_program_matches_the_block_walker(monkeypatch, path):
    def run(stage1):
        monkeypatch.setenv("NC_STAGE1", stage1)
        if path == "streaming":
            monkeypatch.setenv("NC_STREAM_MIN_BYTES", "0")
        provider = InputAndSpeed()
        df, state = nc_to_dataframe(
            STRAIGHT,
            subprograms={
                "GOTO_X": "PROC GOTO_X(REAL TARGET, REAL SCALE)\nG1 X=TARGET*SCALE\nM17\n",
                "KEEPS_PLANE": SAVING,
                "TC": "PROC TC\nG1 Z100\n",
            },
            m_function_subprograms={6: "TC"},
            external_variables=provider,
            include_line_numbers=True,
        )
        return df, state, provider.log

    fast, fast_state, fast_log = run("1")
    walker, walker_state, walker_log = run("0")
    assert fast.equals(walker, null_equal=True)
    assert fast_state == walker_state
    assert fast_log == walker_log
    # The served variable reached the provider from every word form.
    assert [entry[:2] for entry in fast_log] == [
        ("write", "SPEED"),
        ("read", "$A_IN"),
        ("read", "SPEED"),
        ("read", "SPEED"),
    ]
    assert fast["gg06_plane_select"].to_list()[-1] == "G17"


@pytest.mark.parametrize("stage1", ["1", "0"])
def test_alarm_stops_a_structure_free_program(monkeypatch, stage1):
    monkeypatch.setenv("NC_STAGE1", stage1)
    with pytest.raises(NcError, match="65000"):
        nc_to_dataframe("G1 F1000 X1\nSETAL(65000)\nG1 X2\n", stop_on_setal=True)


def test_dataframe_with_a_provider_equals_the_batch_stream():
    program = "".join(f"G1 F1000 X=$A_IN[1]+{i} Y{i}\n" for i in range(50)) + "SPEED=3\nG1 F=(SPEED*2)\n"
    whole, _ = nc_to_dataframe(program, external_variables=InputAndSpeed())
    batches = list(nc_to_batches(program, external_variables=InputAndSpeed()))
    # The stream hands rows over before each access; the whole table need not.
    assert len(batches) > 1
    assert whole.equals(pl.concat(batches, how="diagonal_relaxed"), null_equal=True)


ROBOT = "MODEL_R100_3_0"
# statement after "DEF STRING[64] TXT" -> what it leaves in R1 or TXT
TEXT_READS = {
    'R1=MATCH($MN_RMR_ID_INFO[0],"R100")': 6.0,
    'R1=MATCH("xR100",$ID)': 1.0,
    "IF ((MATCH($MN_RMR_ID_INFO[0], <<100)) == -1)\nR1=1\nELSE\nR1=2\nENDIF": 2.0,
    'R1=INDEX($MN_RMR_ID_INFO[0],"R")': 6.0,
    'R1=RINDEX($MN_RMR_ID_INFO[0],"0")': 13.0,
    'R1=MINDEX($MN_RMR_ID_INFO[0],"1,7")': 7.0,
    "R1=STRLEN($MN_RMR_ID_INFO[0])": 14.0,
    "R1=STRLEN(($ID))": 4.0,
    "R1=ISNUMBER($ID)": 0.0,
    "R1=NUMBER(SUBSTR($MN_RMR_ID_INFO[0],7,3))": 100.0,
    'TXT=SPRINT("%s|%c",$ID,$ID)': "R100|R",
    'TXT="id "<<$ID<<"/"<<$LEVEL': "id R100/12.5",
    "TXT=$MN_RMR_ID_INFO[0]": ROBOT,
    'DEF STRING[32] TXT=$ID\nTXT=TXT<<"!"': "R100!",
    "LENGTH($ID)": 4.0,
    f'IF $MN_RMR_ID_INFO[0]=="{ROBOT}"\nR1=1\nENDIF': 1.0,
    # A number stays one.
    "R1=$LEVEL*2": 25.0,
    "R1=STRLEN($LEVEL)": 4.0,
}


class Texts:
    names = ("$MN_RMR_ID_INFO", "$ID", "$LEVEL")

    def __init__(self):
        self.reads = 0

    def read(self, name, indices):
        self.reads += 1
        return {"$MN_RMR_ID_INFO": ROBOT, "$ID": "R100", "$LEVEL": 12.5}[name]

    def write(self, name, indices, value):
        raise AssertionError(name)


@pytest.mark.parametrize("statement", TEXT_READS)
def test_a_string_from_outside_is_text_to_every_string_function(statement):
    program = statement if "DEF" in statement else f"DEF STRING[64] TXT\n{statement}"
    texts = Texts()
    inputs = [
        {"external_variables": texts},
        {"variables": {"$MN_RMR_ID_INFO[0]": ROBOT, "$ID": "R100", "$LEVEL": 12.5}},
        {"start": {"string_table": {"$MN_RMR_ID_INFO[0]": ROBOT, "$ID": "R100"}, "symbol_table": {"$LEVEL": 12.5}}},
    ]
    for given in inputs:
        body = "PROC LENGTH(STRING[64] NAME)\nR1=STRLEN(NAME)\n"
        _, state = nc_to_dataframe(program, subprograms={"LENGTH": body}, **given)
        expected = TEXT_READS[statement]
        table, name = ("string_table", "TXT") if isinstance(expected, str) else ("symbol_table", "R1")
        assert state[table][name] == expected, given
    # The provider is asked once for each name the statement reads.
    assert texts.reads == statement.count("$")


def test_a_string_from_outside_is_no_number():
    texts = {"$MN_RMR_ID_INFO[0]": ROBOT}
    for program in ("DEF REAL LEN\nLEN=$MN_RMR_ID_INFO[0]", "R1=$MN_RMR_ID_INFO[0]+1", "X=$MN_RMR_ID_INFO[0]"):
        with pytest.raises(NcError, match=r"STRING variable|cannot be assigned a string|cannot assign a string"):
            nc_to_dataframe(program, variables=texts)
        with pytest.raises(TypeError, match="must be real number, not str"):
            nc_to_dataframe(program, external_variables=Texts())
    with pytest.raises(NcError, match="STRING variable; it cannot be assigned a number"):
        nc_to_dataframe("DEF STRING[9] TXT\nTXT=$LEVEL", external_variables=Texts())
    with pytest.raises(NcError, match=r"Undefined array element '\$MN_RMR_ID_INFO\[1\]'"):
        nc_to_dataframe("R1=STRLEN($MN_RMR_ID_INFO[1])", variables=texts)
    _, state = nc_to_dataframe("R1=STRLEN($MN_RMR_ID_INFO[1])", variables=texts, allow_undefined_variables=True)
    assert state["symbol_table"]["R1"] == 0
