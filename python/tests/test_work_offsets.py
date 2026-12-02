"""Settable and programmable frames under both interpreter paths."""

import polars as pl
import pytest
from nc_gcode_interpreter import (
    NcError,
    dataframe_to_nc,
    nc_to_batches,
    nc_to_dataframe,
)

OFFSETS = {"G507": [10, 20, 0, 0, 0, 0], "G511": [100, 30, 0, 0, 0, 90]}


@pytest.fixture(autouse=True, params=["0", "1"])
def decoding(request, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", request.param)


def run(text, **kw):
    return nc_to_dataframe(text, work_offsets=OFFSETS, include_frame=True, **kw)


def xy(frame, row):
    return frame.select("X", "Y").row(row)


def test_partial_move_after_switch_in_either_word_order():
    frame, _ = run("G507 G0 X0 Y0 Z0\nG1 X10 F600\nX5 G511\nY=IC(5)\nG500\nX0")
    for row, expected in enumerate(
        [(10, 20), (20, 20), (20, 35), (15, 35), (15, 35), (0, 35)]
    ):
        assert xy(frame, row) == pytest.approx(expected)


def test_programmable_frame_survives_selection_and_trans_only_resets_its_own_frame():
    frame, state = run("G511\nTRANS X2\nG0 X0 Y0 Z0\nAROT Z90\nG507\nG1 X4 Y0 F100\n")
    assert xy(frame, -1) == pytest.approx((12, 24))
    resumed, _ = run("X=IC(1)\nG511\nTRANS\nG1 X0 Y0", start=state)
    assert xy(resumed, 0) == pytest.approx((12, 25))
    assert xy(resumed, -1) == pytest.approx((100, 30))


@pytest.mark.parametrize("word", ["G53", "G153", "SUPA"])
def test_block_suppression_then_return_to_the_held_physical_position(word):
    frame, _ = run(f"G511\nTRANS X2\nG0 X0 Y0 Z0\nX8 Y9 {word}\nX=IC(3)")
    assert xy(frame, -3) == pytest.approx((100, 32))
    assert xy(frame, -2) == pytest.approx((8, 9))
    assert xy(frame, -1) == pytest.approx((8, 12))
    assert frame["frame_r11"][-2] == pytest.approx(1)
    assert frame["frame_r11"][-1] == pytest.approx(0)


def test_executed_subprogram_save_and_missing_frame():
    frame, _ = run(
        "G507 G0 X0 Y0 Z0\nFOO\nX=IC(2)\n",
        subprograms={"FOO": "PROC FOO SAVE\nG511 G0 X0 Y0\nM17\n"},
    )
    assert xy(frame, -1) == pytest.approx((102, 30))
    with pytest.raises(NcError, match="G512 is not defined"):
        run("G507 G0 X0\nG512 G1 X2 F100")


def test_arc_flattens_in_the_rotated_work_offset():
    frame, _ = run("G511 G0 X1 Y0 Z0\nG3 X0 Y1 I-1 J0 F600\n", flatten_tolerance=0.01)
    assert frame.height > 4
    assert xy(frame, -1) == pytest.approx((99, 30))
    for x, y in frame.select("X", "Y").drop_nulls().iter_rows():
        assert (x - 100) ** 2 + (y - 30) ** 2 == pytest.approx(1)


def test_tilted_helical_arc_uses_the_programmed_plane():
    table = {"G507": [12, 30, 7, 0, 0, 0], "G511": [10, 30, 7, 90, 0, 0]}
    frame, _ = nc_to_dataframe(
        "G507 G0 X0 Y0 Z0\nG511 G0 X1 Y0 Z0\nG3 X0 Y1 Z2 I-1 J0 F600\nG1 X=IC(1)",
        work_offsets=table,
        flatten_tolerance=0.01,
    )
    arc = frame.select("X", "Y", "Z").rows()[2:-1]
    assert len(arc) > 4
    for x, y, z in arc:
        assert (x - 10) ** 2 + (z - 7) ** 2 == pytest.approx(1)
        assert 28 - 1e-8 <= y <= 30 + 1e-8
    assert arc[-1] == pytest.approx((10, 28, 8))
    assert frame.select("X", "Y", "Z").row(-1) == pytest.approx((11, 28, 8))


def test_save_restores_implicit_g500():
    frame, _ = run(
        "G0 X0 Y0 Z0\nFOO\nX=IC(3)\n",
        subprograms={"FOO": "PROC FOO SAVE\nG511 G0 X0 Y0\nM17\n"},
    )
    assert xy(frame, -1) == pytest.approx((103, 30))

@pytest.mark.parametrize("streaming", [False, True])
def test_export_resolved_xyz_in_g500(tmp_path, streaming):
    program = "G507 G0 X0 Y0 Z0\nG511 G1 X2 Y3 F600\nG91 Y1"
    if streaming:
        frame = pl.concat(nc_to_batches(program, batch_size=1, work_offsets=OFFSETS), how="diagonal")
    else:
        frame, _ = run(program)
    output = tmp_path / "roundtrip.mpf"
    dataframe_to_nc(frame, output)
    assert "G500" in output.read_text()
    assert "G511" not in output.read_text()
    reparsed, _ = run(output)
    assert reparsed.select("X", "Y", "Z").rows() == frame.select("X", "Y", "Z").rows()


def test_export_requires_resolved_curve_and_orientation(tmp_path):
    output = tmp_path / "roundtrip.mpf"
    arc, _ = run("G511 G0 X1 Y0 Z0\nG3 X0 Y1 I-1 J0 F600")
    with pytest.raises(ValueError, match="Flatten curved motions"):
        dataframe_to_nc(arc, output)
    tilted, _ = run("G511 G0 X0 Y0 Z0 A30")
    with pytest.raises(ValueError, match="orienting A/B/C"):
        dataframe_to_nc(tilted, output)


def test_rotated_offset_requires_each_coupled_geometry_axis():
    with pytest.raises(NcError, match="axis Y, which is not a configured axis"):
        run("G511 G0 X4", axis_identifiers=["X"])
