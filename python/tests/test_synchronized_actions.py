"""Synchronized actions are skipped whole, recorded in their row and named in one warning (#138)."""

import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe, nc_to_rows


@pytest.fixture(autouse=True)
def execution_path(request, monkeypatch):
    vm, stage1 = getattr(request, "param", ("0", "1"))
    monkeypatch.setenv("NC_VM", vm)
    monkeypatch.setenv("NC_STAGE1", stage1)


EVERY_PATH = pytest.mark.parametrize(
    "execution_path", [("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")], indirect=True
)


@EVERY_PATH
@pytest.mark.parametrize(
    "block",
    [
        "DO $R81=3 $R83=4",
        "do X5 Y=3 M3",
        "ID=1 DO R1=5",
        "ID = 2 WHENEVER TRUE DO $R82=$AC_PLC_OVR",
        "IDS=1200 EVERY G710 ($AA_IM[X]>75) AND (R1==0) DO G71 POS[X]=IC(10) FA[X]=200",
        "WHEN $AA_IW[X]>100 DO $R1=1 ELSE $R1=2",
        'FROM $A_IN[1]==TRUE DO SETAL(65000,"DO; X=5")',
        "ID=3 EVERY $$AA_IM[X]>$$SA_POS[X] DO ACC[X]=50 JERKLIM[X]=5 T1D1",
    ],
)
def test_no_word_of_the_block_runs(block):
    """Forms of the Synchronized Actions function manual 4.1 and 4.2; the text of the block stands in its row."""
    program = f"R1=0\nG0 X1\nN20 {block} ; note\nIF R1==0\n{block}\nENDIF\nX2\nM30\n"
    df, state = nc_to_dataframe(program, include_line_numbers=True)
    assert df["line_no"].to_list() == [2, 3, 5, 7, 8]
    assert df["X"].to_list() == [1.0, 1.0, 1.0, 2.0, 2.0]
    assert df["non_returning_function_call"].to_list() == [
        None,
        block,
        block,
        None,
        None,
    ]
    assert (df["N"].to_list()[1], df["comment"].to_list()[1]) == (20, "; note")
    assert not {"Y", "T", "ACC[X]", "JERKLIM[X]"} & set(df.columns) and df[
        "M"
    ].drop_nulls().to_list() == [["M30"]]
    assert {name: value for name, value in state["symbol_table"].items() if name not in ("TRUE", "FALSE")} == {"R1": 0.0}


@EVERY_PATH
def test_one_warning_counts_the_lines_and_names_axis_moves_apart(capfd):
    program = (
        "G0 X1\nDO $R81=1\nR1=0\nWHILE R1<3\nR1=R1+1\nID=1 DO $AA_OFF[E]=1 POS[X]=5\nENDWHILE\n"
        "WHEN R1>9 DO M8 ELSE elx=5\nGOTOF AA\nDO MOV[Y]=1\nAA: DO $R81=2\nX2\n"
    )
    expected = (
        "Warning [line 2]: synchronized actions are not simulated: 4 blocks are skipped, the first on line 2. "
        "2 of them move an axis ($AA_OFF[E], POS[X], ELX), the first on line 6, "
        "so the machine can follow another path than the simulation\n"
    )
    for run in (
        nc_to_dataframe,
        lambda *a, **k: list(nc_to_rows(*a, **k)),
        lambda *a, **k: list(nc_to_batches(*a, **k)),
    ):
        run(program, extra_axes=["ELX"])
        assert capfd.readouterr().err == expected


def test_a_run_that_stops_still_names_the_skipped_actions(capfd):
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("DO M8\nR1=1/0\n")
    assert exc.value.line == 2
    err = capfd.readouterr().err
    assert (
        err
        == "Warning [line 1]: synchronized actions are not simulated: 1 block is skipped, on line 1\n"
    )


def test_an_action_in_a_subprogram_names_it(capfd):
    nc_to_dataframe(
        "X1\nFOO\nFOO\n", subprograms={"FOO": "PROC FOO\nDO POS[X]=1\nM17\n"}
    )
    assert capfd.readouterr().err == (
        "Warning [line 2]: synchronized actions are not simulated: 1 block is skipped, on line 2 of subprogram FOO. "
        "It moves an axis (POS[X]), so the machine can follow another path than the simulation\n"
    )


@EVERY_PATH
@pytest.mark.parametrize(
    ("block", "message"),
    [
        ("X2 DO R1=5", "in a block with other words"),
        ("G1 X2 WHEN $AA_IM[X]>5 DO M8", "in a block with other words"),
        ("ID=1 X2 DO R1=5", "in a block with other words"),
        ("TRANS X5 DO M8", "in a block with other words"),
        ("IF R1==1\nENDIF DO M8", "in a block with other words"),
        ("ID=1 WHENEVER $R1==1", "without DO"),
        ("WHEN DO M8", "without a condition"),
        ("DO ; M8", "without an action after DO"),
    ],
)
def test_what_is_no_action_of_its_own_block_is_refused(block, message):
    """No other command may stand in the block (manual 4.18.1), and skipping it would lose a move."""
    with pytest.raises(NcError) as exc:
        nc_to_dataframe(f"R1=0\nX1\n{block}\nX3\n")
    assert (exc.value.kind, exc.value.line) == (
        "unsupported_statement",
        3 + block.count("\n"),
    ), str(exc.value)
    assert f"A synchronized action {message} is not supported" in str(exc.value)
