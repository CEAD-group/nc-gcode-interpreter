"""ACC, JERKLIM and VELOLIM as modal per-axis state (#168).

ACC[<axis>] (manual 3.7.7), JERKLIM[<axis>] (4.14.11.2) and VELOLIM[<axis>]
(4.14.11.1) scale the acceleration, jerk and velocity limit of an axis in
percent. Each is a forward-filled column per axis, like FGREF[<axis>]; null
means 100 %, the value from machine data.
"""

import polars as pl
import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe, nc_to_rows
from polars.testing import assert_frame_equal

PROGRAM = (
    "SOFT G1 X0 Y0 F1000\n"
    "JERKLIM[X]=150\n"
    "X10\n"
    "ACC[RA1]=80 VELOLIM[y]=50\n"
    "X20\n"
    "jerklim[x]=100\n"
    "X30\n"
)
STAGES = pytest.mark.parametrize("stage1", ["0", "1"])
COMMANDS = pytest.mark.parametrize("command", ["ACC", "JERKLIM", "VELOLIM"])


def error_of(program, **options):
    with pytest.raises(NcError) as exc:
        nc_to_dataframe(program, **options)
    return exc.value


@STAGES
def test_columns_per_command_and_axis(monkeypatch, stage1):
    monkeypatch.setenv("NC_STAGE1", stage1)
    df, state = nc_to_dataframe(PROGRAM)
    assert df["JERKLIM[X]"].to_list() == [None, 150.0, 150.0, 150.0, 150.0, 100.0, 100.0]
    assert df["ACC[RA1]"].to_list() == [None, None, None, 80.0, 80.0, 80.0, 80.0]
    assert df["VELOLIM[Y]"].to_list() == [None, None, None, 50.0, 50.0, 50.0, 50.0]
    for column in ("JERKLIM[X]", "ACC[RA1]", "VELOLIM[Y]"):
        assert df.schema[column] == pl.Float64
    assert df.columns[-3:] == ["ACC[RA1]", "JERKLIM[X]", "VELOLIM[Y]"]
    assert not any(k.startswith(("ACC", "JERKLIM", "VELOLIM")) for k in state["symbol_table"])
    assert (state["acc"], state["jerklim"], state["velolim"]) == ({"RA1": 80.0}, {"X": 100.0}, {"Y": 50.0})


def test_stages_give_the_same_frame(monkeypatch):
    monkeypatch.setenv("NC_STAGE1", "0")
    full, full_state = nc_to_dataframe(PROGRAM)
    monkeypatch.setenv("NC_STAGE1", "1")
    fast, fast_state = nc_to_dataframe(PROGRAM)
    assert_frame_equal(full, fast)
    assert full_state == fast_state


def test_columns_absent_when_unused():
    df, state = nc_to_dataframe("SOFT G1 X0 F100\nX1\n")
    assert not [c for c in df.columns if "[" in c]
    assert (state["acc"], state["jerklim"], state["velolim"]) == ({}, {}, {})


def test_columns_follow_fgref_in_command_then_axis_order():
    df, _ = nc_to_dataframe("VELOLIM[X]=50 JERKLIM[Y]=50 JERKLIM[A]=50 ACC[X]=50 FGREF[A]=2\nX1\n")
    assert df.columns == ["X", "FGREF[A]", "ACC[X]", "JERKLIM[A]", "JERKLIM[Y]", "VELOLIM[X]"]


@COMMANDS
def test_axis_index_map_changes_nothing(command):
    program = f"{command}[X]=50\nX1\n"
    plain, plain_state = nc_to_dataframe(program)
    mapped, mapped_state = nc_to_dataframe(program, axis_index_map={"X": 1})
    assert plain[f"{command}[X]"].to_list() == [50.0, 50.0]
    assert_frame_equal(plain, mapped)
    assert plain_state == mapped_state
    assert f"{command}[1]" not in mapped_state["symbol_table"]


@STAGES
def test_value_is_an_expression(monkeypatch, stage1):
    monkeypatch.setenv("NC_STAGE1", stage1)
    df, _ = nc_to_dataframe("R1=40\nJERKLIM[X]=R1*2 ACC[X]=(R1+10)/2\nX1\n")
    assert df["JERKLIM[X]"].to_list() == [80.0, 80.0]
    assert df["ACC[X]"].to_list() == [25.0, 25.0]


@STAGES
@pytest.mark.parametrize(
    "command, value, ok",
    [
        ("ACC", 0, False),
        ("ACC", 1, True),
        ("ACC", 200, True),
        ("ACC", 201, False),
        ("JERKLIM", 0, False),
        ("JERKLIM", 1, True),
        ("JERKLIM", 200, True),
        ("JERKLIM", 201, False),
        ("VELOLIM", 0, False),
        ("VELOLIM", 1, True),
        ("VELOLIM", 100, True),
        ("VELOLIM", 101, False),
    ],
)
def test_range_bounds(monkeypatch, stage1, command, value, ok):
    monkeypatch.setenv("NC_STAGE1", stage1)
    program = f"X1\nR1={value}\n{command}[X]=R1\nX2\n"
    if ok:
        df, _ = nc_to_dataframe(program)
        assert df[f"{command}[X]"].to_list() == [None, float(value), float(value)]
    else:
        error = error_of(program)
        assert (error.kind, error.line) == ("value_out_of_range", 3)
        assert f"{command}[X] is {value}" in str(error)


def test_literal_out_of_range():
    error = error_of("X1\nJERKLIM[X]=250\n")
    assert (error.kind, error.line) == ("value_out_of_range", 2)


@STAGES
@COMMANDS
@pytest.mark.parametrize("index", ["NOPE", "1", "N", "F", "D", "T", "X,Y"])
def test_unknown_axis_errors(monkeypatch, stage1, command, index):
    monkeypatch.setenv("NC_STAGE1", stage1)
    error = error_of(f"X1\n{command}[{index}]=50\n")
    assert (error.kind, error.line) == ("unexpected_axis", 2)
    assert error.axis == index


@STAGES
@pytest.mark.parametrize(
    "statement",
    [
        # Following axes of an axis coupling (manual 4.14.2.2).
        "ACCLIMA[X]=50",
        "JERKLIMA[X]=50",
        "VELOLIMA[X]=50",
        "R1=VELOLIMA[X]",
        # Spindle forms.
        "ACC[SPI(1)]=50",
        "ACC[S1]=50",
        "ACC[S]=50",
        "VELOLIM[S1]=50",
        "VELOLIM[SPI(1)]=50",
        # Not arrays.
        "ACC[X]=SET(50, 60)",
        "JERKLIM[X]=REP(50)",
    ],
)
def test_refused_forms(monkeypatch, stage1, statement):
    monkeypatch.setenv("NC_STAGE1", stage1)
    for options in ({}, {"axis_index_map": {"X": 1}, "allow_undefined_variables": True}):
        error = error_of(f"X1\n{statement}\nX2\n", **options)
        assert (error.kind, error.line) == ("unsupported_statement", 2)


@STAGES
@pytest.mark.parametrize("statement", ["ACC(S1)=50", "VELOLIM(S1)=50"])
def test_forms_that_do_not_parse(monkeypatch, stage1, statement):
    monkeypatch.setenv("NC_STAGE1", stage1)
    error = error_of(f"X1\n{statement}\nX2\n", allow_undefined_variables=True)
    assert error.line == 2


@STAGES
@COMMANDS
@pytest.mark.parametrize("options", [{}, {"axis_index_map": {"X": 1}, "allow_undefined_variables": True}])
def test_reading_errors(monkeypatch, stage1, command, options):
    monkeypatch.setenv("NC_STAGE1", stage1)
    error = error_of(f"{command}[X]=50\nR1={command}[X]\nX=R1\n", **options)
    assert (error.kind, error.line) == ("unsupported_statement", 2)
    assert f"{command} can be set but not read back" in str(error)


@STAGES
@pytest.mark.parametrize("profile", ["BRISK", "DRIVE"])
def test_jerklim_without_soft_warns_once_per_axis(monkeypatch, capfd, stage1, profile):
    monkeypatch.setenv("NC_STAGE1", stage1)
    program = f"{profile}\nJERKLIM[X]=50 JERKLIM[Y]=100\nG1 F100 X1\nX2\nJERKLIM[Y]=60\nJERKLIM[X]=70\nX3\nY1\n"
    df, _ = nc_to_dataframe(program)
    err = capfd.readouterr().err
    assert err.count("has no effect") == 2, err
    assert f"Warning [line 3]: JERKLIM[X]=50 has no effect while {profile} is active" in err
    assert f"Warning [line 7]: JERKLIM[Y]=60 has no effect while {profile} is active" in err
    assert df["JERKLIM[X]"].to_list()[-1] == 70.0
    assert df["JERKLIM[Y]"].to_list()[-1] == 60.0


@STAGES
@pytest.mark.parametrize(
    "program",
    [
        # SOFT is active.
        "SOFT\nJERKLIM[X]=50\nG1 F100 X1\n",
        # No profile programmed: the reset value is machine data.
        "JERKLIM[X]=50\nG1 F100 X1\n",
        # 100 % changes nothing.
        "BRISK\nJERKLIM[X]=100\nG1 F100 X1\n",
        # No motion while BRISK is active.
        "BRISK\nJERKLIM[X]=50\nSOFT\nG1 F100 X1\n",
        "SOFT\nG1 F100 X1\nBRISK JERKLIM[X]=50\nR1=1\nSOFT\nX2\n",
        # ACC and VELOLIM act under every profile.
        "BRISK\nACC[X]=50 VELOLIM[X]=50\nG1 F100 X1\n",
    ],
)
def test_no_warning(monkeypatch, capfd, stage1, program):
    monkeypatch.setenv("NC_STAGE1", stage1)
    nc_to_dataframe(program)
    assert capfd.readouterr().err == ""


def test_warning_when_brisk_follows(capfd):
    nc_to_dataframe("SOFT\nJERKLIM[X]=50\nG1 F100 X1\nBRISK X2\nX3\n")
    err = capfd.readouterr().err
    assert err.count("has no effect") == 1 and "Warning [line 4]" in err, err


def test_batches_and_rows_carry_the_columns():
    df, state = nc_to_dataframe(PROGRAM)
    batches = nc_to_batches(PROGRAM, batch_size=2)
    frames = list(batches)
    for frame in frames:
        for column in frame.columns:
            if "[" in column:
                assert frame.schema[column] == pl.Float64
    assert_frame_equal(pl.concat(frames, how="diagonal").select(df.columns), df)
    assert batches.state == state
    rows = nc_to_rows(PROGRAM)
    last = [row for _, row in rows][-1]
    assert (last["JERKLIM[X]"], last["ACC[RA1]"], last["VELOLIM[Y]"]) == (100.0, 80.0, 50.0)
    assert isinstance(last["ACC[RA1]"], float)
    assert rows.state == state


def test_start_seeds_the_first_row_and_round_trips():
    start = {"acc": {"x": 80.0}, "jerklim": {"X": 150.0, "Y": 20.0}, "velolim": {"RA1": 100.0}}
    df, state = nc_to_dataframe("G0 X1\nJERKLIM[Y]=30 X2\n", start=start)
    assert df["ACC[X]"].to_list() == [80.0, 80.0]
    assert df["JERKLIM[X]"].to_list() == [150.0, 150.0]
    assert df["JERKLIM[Y]"].to_list() == [20.0, 30.0]
    assert df["VELOLIM[RA1]"].to_list() == [100.0, 100.0]
    assert state["acc"] == {"X": 80.0}
    assert state["jerklim"] == {"X": 150.0, "Y": 30.0}
    assert state["velolim"] == {"RA1": 100.0}
    assert state["fgref"] == {}
    again, end = nc_to_dataframe("X3\n", start=state)
    assert again.row(0, named=True)["JERKLIM[Y]"] == 30.0
    assert again.row(0, named=True)["ACC[X]"] == 80.0
    assert {key: end[key] for key in ("acc", "jerklim", "velolim")} == {
        key: state[key] for key in ("acc", "jerklim", "velolim")
    }


def test_start_profile_and_jerklim_warn_on_the_first_motion(capfd):
    start = {"g_groups": {"gg21_accel_profile": "BRISK"}, "jerklim": {"X": 50.0}}
    nc_to_dataframe("G1 F100 X1\n", start=start)
    assert "Warning [line 1]: JERKLIM[X]=50 has no effect while BRISK is active" in capfd.readouterr().err


@pytest.mark.parametrize(
    "start",
    [
        {"acc": {"Q": 50.0}},
        {"acc": {"F": 50.0}},
        {"acc": {"X": 0.0}},
        {"acc": {"X": 201.0}},
        {"jerklim": {"X": 0.5}},
        {"jerklim": {"X": 201.0}},
        {"velolim": {"X": 0.0}},
        {"velolim": {"X": 101.0}},
    ],
)
def test_invalid_start_is_an_error(start):
    assert error_of("G0 X1", start=start).kind == "invalid_input"


def test_feed_check_ignores_the_columns():
    """An override alone moves nothing, so a block with only overrides needs no F."""
    nc_to_dataframe("G1\nACC[X]=50 JERKLIM[X]=50 VELOLIM[X]=50\n")
    assert error_of("G1\nACC[X]=50 X1\n").kind == "feed_not_programmed"
