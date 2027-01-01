"""ACC, JERKLIM and VELOLIM as modal per-axis state (#168).

ACC[<axis>] (manual 3.7.7), JERKLIM[<axis>] (4.14.11.2) and VELOLIM[<axis>]
(4.14.11.1) scale the acceleration, jerk and velocity limit of an axis in
percent. Each is a forward-filled column per axis, like FGREF[<axis>]; null
means 100 %, the value from machine data.
"""

import inspect
from pathlib import Path

import nc_gcode_interpreter
import polars as pl
import pytest
from nc_gcode_interpreter import (
    NcError,
    _internal,
    nc_to_batches,
    nc_to_dataframe,
    nc_to_rows,
    sanitize_dataframe,
)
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
# Both executors and both line drivers: (NC_VM, NC_STAGE1).
PATHS = pytest.mark.parametrize("path", [("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")])
COMMANDS = pytest.mark.parametrize("command", ["ACC", "JERKLIM", "VELOLIM"])


def error_of(program, **options):
    with pytest.raises(NcError) as exc:
        nc_to_dataframe(program, **options)
    return exc.value


def set_path(monkeypatch, path):
    vm, stage1 = path
    monkeypatch.setenv("NC_VM", vm)
    monkeypatch.setenv("NC_STAGE1", stage1)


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
        # JERKLIM and FGREF have no spindle form; a spindle is refused the same way.
        "JERKLIM[S]=50",
        "JERKLIM[S1]=50",
        "JERKLIM[SPI(1)]=50",
        "FGREF[S1]=5",
        # A command without its axis index is no variable.
        "ACC=50",
        "JERKLIM = 50",
        "VELOLIMA=50",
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
        # No profile programmed, but 100 % changes nothing under any profile.
        "JERKLIM[X]=100\nG1 F100 X1\n",
        # No profile programmed, and no motion before SOFT.
        "JERKLIM[X]=50\nSOFT\nG1 F100 X1\n",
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
        {"jerklim": {"X": 50.5}},
        {"acc": {"S1": 50.0}},
        {"fgref": {"A": -1.0}},
        {"fgref": {"A": float("nan")}},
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


@STAGES
def test_jerklim_without_a_programmed_profile_warns_once(monkeypatch, capfd, stage1):
    """The reset value of G group 21 is machine data (MD20150), BRISK from the factory."""
    monkeypatch.setenv("NC_STAGE1", stage1)
    df, _ = nc_to_dataframe("JERKLIM[X]=50\nR1=1\nG1 F100 X1\nJERKLIM[Y]=60\nX2 Y2\nJERKLIM[X]=70\nX3\n")
    err = capfd.readouterr().err
    assert err.count("Warning") == 1, err
    assert "Warning [line 3]: JERKLIM[X]=50 acts only under SOFT" in err
    assert "depends on the reset value of that G group" in err
    assert 'start["g_groups"]["gg21_accel_profile"]' in err
    assert df["JERKLIM[X]"].to_list()[-1] == 70.0


@pytest.mark.parametrize("profile, warning", [("SOFT", None), ("BRISK", "has no effect while BRISK is active")])
def test_start_profile_answers_the_warning(capfd, profile, warning):
    start = {"g_groups": {"gg21_accel_profile": profile}}
    nc_to_dataframe("JERKLIM[X]=50\nG1 F100 X1\n", start=start)
    err = capfd.readouterr().err
    assert "reset value" not in err
    assert (warning in err) if warning else (err == "")


@PATHS
@pytest.mark.parametrize(
    "block",
    [
        "DO ACC[X]=50",
        "ID=1 DO JERKLIM[X]=50",
        "IDS=1 DO VELOLIM[X]=50",
        "DO FGREF[A]=5",
        "ID=1 DO R1=5",
        "do R1=5",
        "N40 DO $R1=$AC_TIME",
        "WHEN $AA_IM[X]>5 DO M3",
        "ID=3 WHENEVER $AA_IW[X]>5 DO R1=1",
        "EVERY R1==1 DO POS[X]=10",
        "IDS=4 FROM $AA_IW[X]>=5 DO M8",
        "X2 DO R1=5",
    ],
)
def test_synchronized_actions_are_refused(monkeypatch, path, block):
    """A synchronized action runs in the main run (manual 4.18), not as statements of the program."""
    set_path(monkeypatch, path)
    for options in ({}, {"allow_undefined_variables": True}):
        error = error_of(f"R1=0\nX1\n{block}\nX=R1\n", **options)
        assert (error.kind, error.line) == ("unsupported_statement", 3), str(error)
        assert "synchronized action (NC programming manual 4.18)" in str(error)
        assert "not executed by this interpreter" in str(error)


@PATHS
def test_synchronized_action_keywords_stay_variable_names(monkeypatch, path):
    set_path(monkeypatch, path)
    _, state = nc_to_dataframe("FROM=3 EVERY=FROM+1\nX=EVERY\nM30\nDO R1=5\n")
    assert (state["symbol_table"]["EVERY"], state["axes"]["X"]) == (4.0, 4.0)


@PATHS
@pytest.mark.parametrize(
    "definition",
    [
        "DEF REAL ACC[X]=50",
        "DEF REAL FGREF[A]=50",
        "DEF REAL ACC[5]",
        "DEF INT JERKLIM",
        "DEF REAL VELOLIM=5",
        "DEF REAL ACCLIMA[2]=SET(1,2)",
        "DEF REAL OK=1, VELOLIMA",
    ],
)
def test_def_cannot_declare_a_setting_name(monkeypatch, path, definition):
    set_path(monkeypatch, path)
    error = error_of(f"{definition}\nX1\n", allow_undefined_variables=True)
    assert (error.kind, error.line) == ("reserved_name_used_as_variable", 1), str(error)
    with pytest.raises(NcError) as exc:
        list(nc_to_rows(f"{definition}\nX1\n", include_variables=True))
    assert exc.value.kind == "reserved_name_used_as_variable"


@PATHS
@pytest.mark.parametrize("counter", ["ACC[X]", "JERKLIM[X]", "VELOLIM[X]", "FGREF[A]", "Y", "CR"])
def test_for_cannot_count_with_a_setting(monkeypatch, path, counter):
    set_path(monkeypatch, path)
    error = error_of(f"X0\nFOR {counter}=1 TO 3\nX1\nENDFOR\nX2\n")
    assert (error.kind, error.line) == ("unsupported_statement", 2), str(error)
    assert f"FOR with the counter {counter}" in str(error)


LOOPS = {
    "for": "FOR R1=1 TO 3\nJERKLIM[X]=R1*10 ACC[X]=R1\nX=R1\nENDFOR\nX9\n",
    "while": "R1=0\nWHILE R1<3\nR1=R1+1\nJERKLIM[X]=R1*10 ACC[X]=R1\nX=R1\nENDWHILE\nX9\n",
    "gotob": "R1=0\nAGAIN: R1=R1+1\nJERKLIM[X]=R1*10 ACC[X]=R1\nX=R1\nIF R1<3 GOTOB AGAIN\nX9\n",
}


@PATHS
@pytest.mark.parametrize("loop", list(LOOPS))
def test_settings_in_loops(monkeypatch, path, loop):
    set_path(monkeypatch, path)
    df, state = nc_to_dataframe("SOFT G1 F100 X0\n" + LOOPS[loop])
    moves = df.filter(pl.col("X").is_in([1.0, 2.0, 3.0, 9.0])).unique(subset="X", keep="first", maintain_order=True)
    assert moves["X"].to_list() == [1.0, 2.0, 3.0, 9.0]
    assert moves["JERKLIM[X]"].to_list() == [10.0, 20.0, 30.0, 30.0]
    assert moves["ACC[X]"].to_list() == [1.0, 2.0, 3.0, 3.0]
    assert (state["jerklim"], state["acc"]) == ({"X": 30.0}, {"X": 3.0})


@PATHS
def test_setting_made_in_a_subprogram_persists(monkeypatch, path):
    set_path(monkeypatch, path)
    sub = "JERKLIM[X]=40 ACC[Y]=60\nX5\nM17\n"
    df, state = nc_to_dataframe("SOFT G1 F100 X0\nSLOW\nX10\nVELOLIM[X]=70\nX20\n", subprograms={"SLOW": sub})
    assert df["JERKLIM[X]"].to_list()[-3:] == [40.0, 40.0, 40.0]
    assert df["ACC[Y]"].to_list()[-1] == 60.0
    assert df.filter(pl.col("subprogram") == "SLOW")["JERKLIM[X]"].to_list() == [40.0, 40.0, 40.0]
    assert (state["jerklim"], state["acc"], state["velolim"]) == ({"X": 40.0}, {"Y": 60.0}, {"X": 70.0})


def test_error_in_a_subprogram_is_reported_at_the_call():
    """The subprogram wrapping convention: the kind becomes parse_context at the call line."""
    error = error_of("X0\nSLOW\n", subprograms={"SLOW": "ACC[X]=500\nM17\n"})
    assert (error.kind, error.line) == ("parse_context", 2)
    assert "ACC[X] is 500" in str(error)


@pytest.mark.parametrize("min_bytes", ["0", "18446744073709551615"])
@STAGES
def test_streaming_and_indexed_drivers_agree(monkeypatch, capfd, stage1, min_bytes):
    monkeypatch.setenv("NC_STAGE1", stage1)
    monkeypatch.setenv("NC_STREAM_MIN_BYTES", min_bytes)
    program = "G1 F100 X0\nJERKLIM[X]=50 FGREF[A]=0\nX1\nBRISK\nACC[RA1]=80 X2\nVELOLIM[Y]=30\nX3\n"
    df, state = nc_to_dataframe(program)
    err = capfd.readouterr().err
    assert err.count("Warning") == 2, err
    assert "Warning [line 3]: JERKLIM[X]=50 acts only under SOFT" in err
    assert "Warning [line 5]: JERKLIM[X]=50 has no effect while BRISK is active" in err
    assert df.columns[-4:] == ["FGREF[A]", "ACC[RA1]", "JERKLIM[X]", "VELOLIM[Y]"]
    assert df["JERKLIM[X]"].to_list() == [None, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
    assert df["VELOLIM[Y]"].to_list()[-2:] == [30.0, 30.0]
    assert {key: state[key] for key in _internal.AXIS_SETTING_STATE_KEYS} == {
        "fgref": {"A": 0.0},
        "acc": {"RA1": 80.0},
        "jerklim": {"X": 50.0},
        "velolim": {"Y": 30.0},
    }
    frames = list(nc_to_batches(program, batch_size=2))
    assert_frame_equal(pl.concat(frames, how="diagonal").select(df.columns), df)
    for bad, kind in [("ACC[X]=50.5", "value_out_of_range"), ("DO ACC[X]=50", "unsupported_statement")]:
        error = error_of(f"X1\n{bad}\nX2\n")
        assert (error.kind, error.line) == (kind, 2)


@STAGES
@COMMANDS
@pytest.mark.parametrize("value", ["50.5", "0.5", "99.999", "R1/3"])
def test_fraction_is_refused(monkeypatch, stage1, command, value):
    """The manual types the value as INT (3.7.7) and as unsigned REAL (5.2.2); a fraction is not guessed at."""
    monkeypatch.setenv("NC_STAGE1", stage1)
    error = error_of(f"R1=100\n{command}[X]={value}\nX1\n")
    assert (error.kind, error.line) == ("value_out_of_range", 2)
    assert "the percentage must be a whole number from 1 to" in str(error)


@STAGES
@COMMANDS
@pytest.mark.parametrize(
    "prelude, value, stored",
    [("", "1.1*90", 99.0), ("", "0.29*100", 29.0), ("R1=0.07\n", "R1*100", 7.0), ("R1=0.07\n", "100*R1+0", 7.0)],
)
def test_rounding_noise_of_a_computed_whole_number_is_accepted(monkeypatch, stage1, command, prelude, value, stored):
    """A REAL equal to a whole number by the control's comparison (manual 4.1.3.6) is stored as that number."""
    monkeypatch.setenv("NC_STAGE1", stage1)
    df, state = nc_to_dataframe(f"{prelude}{command}[X]={value}\nSOFT X1\n")
    assert df[f"{command}[X]"].to_list()[-1] == stored
    assert state[command.lower()] == {"X": stored}
    again, _ = nc_to_dataframe("SOFT X2\n", start={command.lower(): {"X": float(eval(value, {"R1": 0.07}))}})
    assert again[f"{command}[X]"].to_list() == [stored]


@PATHS
@pytest.mark.parametrize("name", ["ACC", "JERKLIM", "VELOLIM", "FGREF", "ACCLIMA", "jerklima"])
def test_a_setting_command_is_no_variable_anywhere(monkeypatch, path, name):
    set_path(monkeypatch, path)
    for statement in (f"R1={name}", f"X={name}+1", f"IF {name}==1 GOTOF DONE", f"{name}=5"):
        for options in ({}, {"allow_undefined_variables": True}):
            error = error_of(f"X0\n{statement}\nDONE: X1\n", **options)
            assert (error.kind, error.line) == ("unsupported_statement", 2), str(error)
            assert f"{name.upper()} is a reserved NC command, not a variable" in str(error)
    for inputs in (
        {"start": {"symbol_table": {name: 5.0}}},
        {"start": {"symbol_table": {f"{name}[1]": 5.0}}},
        {"start": {"string_table": {name: "A"}}},
        {"variables": {name: 5}},
        {"variables": {name: 5}, "allow_undefined_variables": True},
    ):
        error = error_of("X0\n", **inputs)
        assert error.kind == "invalid_input", str(error)
        assert "is a reserved NC command" in str(error)


@pytest.mark.parametrize("keyword", ["DO", "when", "Whenever", "FROM", "EVERY"])
def test_subprogram_cannot_be_named_like_a_synchronized_action_keyword(keyword):
    for inputs in (
        {"subprograms": {keyword: "X1\nM17\n"}},
        {"required_subprograms": [keyword]},
        {"subprograms": {"TC": "X1\nM17\n"}, "m_function_subprograms": {6: keyword}},
    ):
        error = error_of("X0\n", **inputs)
        assert error.kind == "invalid_input", str(error)
        assert f"{keyword.upper()} is a keyword of synchronized actions" in str(error)
        # No next(): the stream raises from the call itself, as it does for a name given twice.
        with pytest.raises(NcError) as exc:
            nc_to_batches("X0\n", **inputs)
        assert exc.value.kind == "invalid_input"


def test_the_subprogram_inputs_are_checked_as_one_at_the_call():
    twice = {"subprograms": {"foo": "X1\nM17\n", "FOO": "X2\nM17\n"}}
    for call in (nc_to_dataframe, nc_to_batches):
        with pytest.raises(NcError) as exc:
            call("FOO\n", **twice)
        assert exc.value.kind == "invalid_input"
        assert str(exc.value) == (
            "Invalid subprograms: more than one entry for FOO (names are not case-sensitive)"
        )
    df, _ = nc_to_dataframe("X0\nDOIT\n", subprograms={"DOIT": "X1\nM17\n"})
    assert df["X"].to_list()[-1] == 1.0


def test_whole_number_written_as_a_real_is_accepted():
    df, _ = nc_to_dataframe("ACC[X]=50.0 JERKLIM[X]=0.5*100 VELOLIM[X]=200/4\nSOFT X1\n")
    assert df.select("ACC[X]", "JERKLIM[X]", "VELOLIM[X]").row(1) == (50.0, 50.0, 50.0)


@STAGES
def test_two_start_keys_for_one_axis_are_refused(monkeypatch, stage1):
    monkeypatch.setenv("NC_STAGE1", stage1)
    for key in _internal.AXIS_SETTING_STATE_KEYS:
        start = {key: {"x": 50, "X": 60}, "g_groups": {"gg21_accel_profile": "BRISK"}}
        error = error_of("G1 F100 X1\n", start=start)
        assert error.kind == "invalid_input"
        assert "the keys 'x' and 'X' both name axis X" in str(error)


@STAGES
def test_configured_axis_named_like_a_spindle(monkeypatch, stage1):
    monkeypatch.setenv("NC_STAGE1", stage1)
    axes = ["X", "Q", "S1", "F", "N"]
    df, state = nc_to_dataframe("ACC[S1]=5 JERKLIM[s1]=6 VELOLIM[S1]=7\nSOFT X1\n", axis_identifiers=axes)
    assert df.select("ACC[S1]", "JERKLIM[S1]", "VELOLIM[S1]").row(1) == (5.0, 6.0, 7.0)
    assert state["acc"] == {"S1": 5.0}
    again, _ = nc_to_dataframe("X2\n", axis_identifiers=axes, start=state)
    assert again["ACC[S1]"].to_list() == [5.0]
    for statement in ("ACC[S2]=5", "ACC[S]=5", "JERKLIM[S]=5", "VELOLIM[SPI(1)]=5"):
        assert error_of(statement, axis_identifiers=axes).kind == "unsupported_statement"
    error = error_of("ACC[Y]=5", axis_identifiers=axes)
    assert error.kind == "unexpected_axis"
    assert str(error) == "Unexpected axis 'Y'. Valid axes are: X, Q, S1"


@COMMANDS
def test_unexpected_axis_lists_channel_axes_only(command):
    message = str(error_of(f"{command}[Q7]=50\n"))
    listed = message.split("Valid axes are: ")[1].split(", ")
    assert "X" in listed and "RA1" in listed
    assert not {"N", "F", "S", "D", "T"} & set(listed)


def test_spindle_message_names_the_form():
    assert "Only ACC[<axis>] for a channel axis is interpreted" in str(error_of("ACC[S]=50\n"))
    assert "JERKLIM has no spindle form" in str(error_of("JERKLIM[S1]=50\n"))


@STAGES
def test_fgref_bounds_are_the_same_for_program_and_start(monkeypatch, stage1):
    """FGREF takes an unsigned REAL (manual 5.2.2): 0 is valid on both sides, a negative radius on neither."""
    monkeypatch.setenv("NC_STAGE1", stage1)
    _, state = nc_to_dataframe("FGREF[A]=0 FGREF[B]=0.001\nX1\n")
    assert state["fgref"] == {"A": 0.0, "B": 0.001}
    again, end = nc_to_dataframe("X2\n", start=state)
    assert again["FGREF[A]"].to_list() == [0.0]
    assert end["fgref"] == state["fgref"]
    error = error_of("X1\nFGREF[A]=-1\n")
    assert (error.kind, error.line) == ("value_out_of_range", 2)
    assert "the reference radius must be a number of 0 or more" in str(error)
    start_error = error_of("X1\n", start={"fgref": {"A": -1.0}})
    assert start_error.kind == "invalid_input"
    assert "the reference radius must be a number of 0 or more" in str(start_error)


def test_python_orders_the_columns_like_rust():
    """sanitize_dataframe takes the command order from the Rust table."""
    assert _internal.AXIS_SETTING_COMMANDS == ["FGREF", "ACC", "JERKLIM", "VELOLIM"]
    program = "VELOLIM[Y]=50 JERKLIM[X]=50 JERKLIM[A]=50 ACC[RA1]=50 FGREF[A]=2 ELX=1\nSOFT X1\n"
    df, _ = nc_to_dataframe(program, extra_axes=["ELX"])
    settings = ["FGREF[A]", "ACC[RA1]", "JERKLIM[A]", "JERKLIM[X]", "VELOLIM[Y]"]
    assert [c for c in df.columns if "[" in c] == settings
    clean = sanitize_dataframe(df.select(sorted(df.columns)))
    assert [c for c in clean.columns if "[" in c] == settings
    assert clean.columns.index("ELX") < clean.columns.index("FGREF[A]")
    assert clean["JERKLIM[X]"].to_list() == [50.0, 50.0]


def test_documented_state_keys_follow_the_table():
    """Each place that lists the state keys by hand names every setting of the table."""
    keys = _internal.AXIS_SETTING_STATE_KEYS
    assert keys == [command.lower() for command in _internal.AXIS_SETTING_COMMANDS]
    batches = nc_to_batches("X1\n")
    rows = nc_to_rows("X1\n")
    texts = {
        "nc_to_dataframe": inspect.getdoc(nc_to_dataframe),
        "nc_to_rows": inspect.getdoc(nc_to_rows),
        "_BatchIterator": inspect.getdoc(type(batches)),
        "row iterator state": type(rows).state.__doc__,
        "batch iterator state": type(batches._inner).state.__doc__,
        "_internal.pyi": (Path(nc_gcode_interpreter.__file__).parent / "_internal.pyi").read_text(),
    }
    for where, text in texts.items():
        assert text, where
        for key in keys:
            assert key in text, f"{where} does not mention {key}"
    _, state = nc_to_dataframe("X1\n")
    assert [key for key in state if key in keys] == keys


@pytest.mark.parametrize("name", ["ACC", "acc", "JERKLIM", "VELOLIM", "FGREF", "ACCLIMA", "ACC[X]"])
def test_a_provider_cannot_serve_a_per_axis_setting(name):
    class Provider:
        names = (name, "$A_IN")

        def __init__(self):
            self.calls: list[tuple] = []

        def read(self, name, indices):
            self.calls.append(("read", name, indices))
            return 1.0

        def write(self, name, indices, value):
            self.calls.append(("write", name, indices, value))

    provider = Provider()
    for call in (nc_to_dataframe, nc_to_batches):
        # Refused at setup: served, ACC[X]=0 would skip the range check and leave no column.
        with pytest.raises(NcError) as exc:
            call("G0 X0\nACC[X]=0\nR1=ACC[X]\nX1\n", external_variables=provider)
        assert exc.value.kind == "invalid_input"
        assert str(exc.value).startswith(f"Invalid external_variables: {name} is a reserved NC command")
    assert provider.calls == []


def test_a_provider_may_serve_a_synchronized_action_keyword_as_a_variable():
    class Provider:
        names = ("FROM",)

        def __init__(self):
            self.values: dict[str, float] = {}

        def read(self, name, indices):
            return self.values[name]

        def write(self, name, indices, value):
            self.values[name] = value

    df, _ = nc_to_dataframe("FROM=4\nG0 X=FROM\n", external_variables=Provider())
    assert df["X"].to_list() == [4.0]
