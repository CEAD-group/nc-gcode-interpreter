"""G group 3 words that take the axis values of their block (#148).

G58 and G59 replace the coarse and the fine translation of the named axes
(NC programming manual 3.12.2.3), G25 and G26 set limits (3.14.3.1, 3.6.5).
None of them moves an axis.
"""

import pytest
from nc_gcode_interpreter import NcError, nc_to_dataframe

START = "G1 F1000 X0 Y0 Z0\n"
G54_TURNED = {"G54": [100, 200, 0, 0, 0, 90]}


@pytest.fixture(
    params=[("0", "999999999999"), ("1", "999999999999"), ("1", "0")],
    ids=["tree", "indexed", "streamed"],
    autouse=True,
)
def driver(request, monkeypatch):
    stage, min_bytes = request.param
    monkeypatch.setenv("NC_STAGE1", stage)
    monkeypatch.setenv("NC_STREAM_MIN_BYTES", min_bytes)


def run(text, **options):
    df, state = nc_to_dataframe(START + text, **options)
    return df, state


def positions(df, axes=("X", "Y")):
    return [pytest.approx(row, abs=1e-9) for row in df.select(axes).rows()[1:]]


def offsets(state, key="translation"):
    return {axis: pytest.approx(value, abs=1e-9) for axis, value in state[key].items() if abs(value) > 1e-9}


def test_the_manual_example():
    # 3.12.2.3: the comments give the total offset after each block.
    df, state = run("TRANS X10 Y10\nATRANS X5\nX0 Y0\nG58 X20 Y20\nX0 Y0\nG59 X10\nX0 Y0\n")
    assert positions(df) == [(15, 10), (25, 20), (30, 20)]
    assert offsets(state) == {"X": 30, "Y": 20}
    assert offsets(state, "fine_translation") == {"X": 10}


def test_the_block_moves_nothing_and_shifts_what_follows():
    text = "ELX=5\nG58 ELX=100\nX10\nX20 ELX=5\n"
    df, state = run(text, extra_axes=["ELX"])
    assert positions(df, ("X", "ELX")) == [(0, 5), (10, 5), (20, 105)]
    assert "gg03_frame_area_limit" not in df.columns
    assert offsets(state) == {"ELX": 100}


def test_only_the_named_axes_change():
    df, state = run("TRANS X1 Y2 Z3\nATRANS X10 Y20 Z30\nG58 Y5\nG59 Z7\nX0 Y0 Z0\n")
    assert positions(df, ("X", "Y", "Z")) == [(11, 25, 10)]
    assert offsets(state, "fine_translation") == {"X": 10, "Y": 20, "Z": 7}


def test_an_absolute_frame_instruction_clears_both_parts():
    df, state = run("G58 X5\nG59 X1\nTRANS Y2\nX0 Y0\nG59 X3\nX0 Y0\n")
    assert positions(df) == [(0, 2), (3, 2)]
    assert offsets(state, "fine_translation") == {"X": 3}


def test_spelling_expressions_and_a_block_number():
    df, _ = run("N10 g058 x=2*3\nX1\nG59 X=R1+1\nX1\nG58\nX1\n", variables={"R1": 1.0})
    # The numbered block gives a row of its own, at the position held.
    assert positions(df, ("X",)) == [(0,), (7,), (9,), (9,)]


def test_the_rotation_stays_and_the_offset_is_in_the_parent_system():
    # After ROT Z90 a local X runs along machine Y; G58 X is not turned.
    df, state = run("ROT Z90\nG58 X10\nX1 Y0\nATRANS X5\nX1 Y0\nG59 Y0\nX1 Y0\n")
    assert positions(df) == [(10, 1), (10, 6), (10, 1)]
    assert offsets(state) == {"X": 10}


def test_the_parts_are_relative_to_the_selected_work_offset():
    df, state = run("G54\nG58 X5\nATRANS Y2\nX1 Y1\nG59 X1 Y0\nX1 Y1\n", work_offsets=G54_TURNED)
    # Local (1, 1) plus (5, 2), then (6, 0), turned 90 degrees onto (100, 200).
    assert positions(df)[1:] == [(97, 206), (99, 207)]
    assert offsets(state) == {"X": 6}
    assert offsets(state, "fine_translation") == {"X": 1}


def test_a_suppressed_block_keeps_both_parts():
    df, state = run("G58 X5\nG59 X1\nG53 X1\nX1\nG59 X2\nX1\n", work_offsets={"G54": [0] * 6})
    assert positions(df, ("X",)) == [(1,), (7,), (8,)]
    assert offsets(state, "fine_translation") == {"X": 2}


@pytest.mark.parametrize("work_offsets", [None, G54_TURNED])
def test_a_restart_carries_the_fine_part(work_offsets):
    options = {"work_offsets": work_offsets} if work_offsets else {}
    head = ("G54\n" if work_offsets else "") + "TRANS X10 Y10\nATRANS X5\nAROT Z90\nATRANS Y3\nX1\n"
    tail = "G59 X1\nX1 Y1\nG58 Y0\nX2\n"
    whole, whole_state = run(head + tail, **options)
    _, state = run(head, **options)
    resumed, resumed_state = nc_to_dataframe(tail, start=state, **options)
    assert resumed.select("X", "Y").rows() == whole.select("X", "Y").rows()[-2:]
    assert resumed_state["fine_translation"] == whole_state["fine_translation"]
    assert resumed_state["translation"] == whole_state["translation"]


def test_the_frame_columns_follow():
    df, _ = run("G58 X5 Y1\nX1\nG59 X1\nX1\n", include_frame=True)
    assert df.select("X", "frame_tx", "frame_ty").rows()[1:] == [(6, 5, 1), (7, 6, 1)]


def test_limits_move_nothing_and_set_no_speed():
    df, state = run("G25 X-10 Y-10\nG26 X100 Y100 S3000\nG25 S100\nX5\n")
    assert positions(df) == [(5, 0)]
    assert "S" not in df.columns
    assert offsets(state) == {}


def test_a_limit_block_takes_no_other_word():
    with pytest.raises(NcError, match="G25 and G26 take axis values and spindle speeds"):
        run("G26 X100 CTOL=1\n")


@pytest.mark.parametrize("code", ["G58", "G59", "G25", "G26", "G110", "G111", "G112"])
@pytest.mark.parametrize("text", ["G1 {code} X5\n", "X1 {code} X5\n", "G1 X1 {code}\n"])
def test_after_another_statement_it_is_an_error(code, text):
    with pytest.raises(NcError, match=f"{code} after another statement") as exc:
        run(text.format(code=code))
    assert exc.value.kind == "unsupported_statement"
    assert exc.value.line == 2


def test_a_pole_definition_moves_nothing_and_warns_once(capfd):
    df, _ = run("G111 X20 Y20\nX1\ng0111 X30\nG110 AP=30 RP=5\nX2\n")
    assert positions(df) == [(1, 0), (2, 0)]
    err = capfd.readouterr().err
    assert err.count("pole definition 'G111' is not interpreted") == 1
    assert err.count("pole definition 'G110' is not interpreted") == 1


def test_neighbouring_codes_keep_their_meaning():
    df, _ = run("G580 X3\nG54 X4\nG590 X5\nG2 X6 Y0 I0.5\n")
    assert df["gg08_work_offset"].to_list()[1:] == ["G580", "G54", "G590", "G590"]
    assert df["X"].to_list()[1:] == [3, 4, 5, 6]


def test_limits_preserve_spindle_symbol(driver):
    _, state = run("G26 S3000\nG25 S=100+1\n", axis_identifiers=["X", "Y", "Z"], start={"symbol_table": {"S": 700.0}})
    assert state["symbol_table"]["S"] == 700.0
