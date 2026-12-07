"""Frame changes as a sparse side table, `include_frame_events` (#144)."""

import math

import polars as pl
import pytest
from nc_gcode_interpreter import nc_to_batches
from polars.testing import assert_frame_equal

FRAME = [f"frame_r{row}{column}" for row in (1, 2, 3) for column in (1, 2, 3)] + ["frame_tx", "frame_ty", "frame_tz"]
IDENTITY = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

ISSUE_EXAMPLE = """N10 G54 TRAORI
N20 G1 X0 Y0 Z0 A0 B0 C0 F1000
N30 ROT Z=45
N40 AROT X=10
N50 G1 X10
N60 TRANS
N70 G1 X20
"""

LOOP = """G1 F1000 X0 Y0 Z0
R1=0
WHILE R1<3
AROT Z=10*(R1+1)
X=R1
R1=R1+1
ENDWHILE
TRANS X5
X9
"""

OFFSETS = """G54 G1 F1000 X0 Y0 Z0
TRANS Y3
G53 X5
X6
G53 X7
G53 X8
G55
X1
ATRANS X1
"""

ARCS = """G17 G1 F1000 X0 Y0 Z0
ROT Z=30
G2 X10 Y0 I5 J0
TRANS X1
G3 X0 Y0 I-5 J0
X3
"""

CALLS = """G1 F1000 X0 Y0 Z0
TILT(20)
X1
TILT(40)
X2
"""
TILT = "PROC TILT(REAL ANGLE)\nROT Z=ANGLE\nX5\nATRANS X1\nM17\n"

PROGRAMS = {
    "issue": (ISSUE_EXAMPLE, {}),
    "issue_g54": (ISSUE_EXAMPLE, {"work_offsets": {"G54": [100, 0, 0, 0, 0, 30]}}),
    "loop": (LOOP, {}),
    "offsets": (OFFSETS, {"work_offsets": {"G54": [100, 0, 0, 0, 0, 0], "G55": [0, 50, 0, 0, 0, 90]}}),
    "arcs": (ARCS, {}),
    "arcs_flattened": (ARCS, {"flatten_tolerance": 0.5}),
    "calls": (CALLS, {"subprograms": {"TILT": TILT}}),
    "ends_suppressed": ("G54 G1 F1000 X0 Y0 Z0\nG53 X7\n", {"work_offsets": {"G54": [100, 0, 0, 0, 0, 0]}}),
    "trailing": ("G1 F1000 X1 Y0 Z0\nROT Z=90\n", {}),
    "leading": ("TRANS X1\nAROT Z=90\nG1 F1000 X1 Y0 Z0\n", {}),
    "start": ("G1 F1000 X1 Y0 Z0\nATRANS X1\nX2\n", {"start": {"translation": {"X": 7.0}}}),
}


@pytest.fixture(params=[("0", "0"), ("1", "0"), ("1", str(2**63))], ids=["tree", "streamed", "indexed"])
def driver(request, monkeypatch):
    stage1, min_bytes = request.param
    monkeypatch.setenv("NC_STAGE1", stage1)
    monkeypatch.setenv("NC_STREAM_MIN_BYTES", min_bytes)


def run(text, batch_size=500_000, **options):
    it = nc_to_batches(text, batch_size=batch_size, include_frame_events=True, include_line_numbers=True, **options)
    batches = list(it)
    df = pl.concat(batches, how="diagonal") if batches else pl.DataFrame()
    return df, it.frame_events


def kinds(events):
    return list(zip(events["row_idx"], events["line_no"], events["kind"], strict=True))


def rot_z(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]


def test_events_are_absent_by_default(driver):
    it = nc_to_batches("ROT Z=30\nG1 F1000 X1 Y0 Z0\n")
    list(it)
    assert it.frame_events is None


def test_events_are_available_once_exhausted(driver):
    it = nc_to_batches("ROT Z=30\nG1 F1000 X1 Y0 Z0\n", include_frame_events=True)
    assert it.frame_events is None
    list(it)
    assert it.frame_events is not None


def test_issue_example(driver):
    df, events = run(ISSUE_EXAMPLE)
    # N30, N40 and N60 give a row for their block number, so each frame applies from its own row.
    assert kinds(events) == [(0, None, "start"), (2, 3, "ROT"), (3, 4, "AROT"), (5, 6, "TRANS")]
    assert events.columns == ["row_idx", "line_no", "kind", *FRAME]
    assert events.row(0)[3:] == pytest.approx(IDENTITY)
    assert events.row(1)[3:] == pytest.approx([*rot_z(45), 0.0, 0.0, 0.0])
    assert events.row(3)[3:] == pytest.approx(IDENTITY)
    assert not [name for name in df.columns if name.startswith("frame_")]


def test_a_block_without_a_row_reports_the_next_row(driver):
    df, events = run("G1 F1000 X1 Y0 Z0\nROT Z=90\nAROT Z=90\nX2\nTRANS X1\n")
    # Both rotations precede the row of X2; the last TRANS has no row after it.
    assert kinds(events) == [(0, None, "start"), (1, 2, "ROT"), (1, 3, "AROT"), (2, 5, "TRANS")]
    assert df.height == 2
    assert events["frame_tx"].to_list() == [0.0, 0.0, 0.0, 1.0]


def test_a_statement_that_keeps_the_frame_gives_no_event(driver):
    _, events = run("G1 F1000 X1 Y0 Z0\nTRANS\nAROT Z=0\nROT Z=30\nX2\nROT Z=30\nX3\n")
    assert kinds(events) == [(0, None, "start"), (1, 4, "ROT")]


def test_a_frame_statement_on_the_first_block_replaces_the_start_event(driver):
    _, events = run("TRANS X4\nG1 F1000 X1 Y0 Z0\n")
    assert kinds(events) == [(0, 1, "TRANS")]


@pytest.mark.parametrize("statement", ["TRANS", "ROT", "AROT Z=0", "ATRANS X0", "TRANS X0 Y0"])
def test_a_first_block_that_keeps_the_frame_leaves_the_start_event(driver, statement):
    _, events = run(f"{statement}\nG1 F1000 X1 Y0 Z0\n")
    assert kinds(events) == [(0, None, "start")]


def test_a_first_block_that_keeps_a_start_frame_leaves_the_start_event(driver):
    _, events = run("ATRANS\nG1 F1000 X1 Y0 Z0\nATRANS X1\nX2\n", start={"translation": {"X": 7.0}})
    assert kinds(events) == [(0, None, "start"), (1, 3, "ATRANS")]
    assert events["frame_tx"].to_list() == [7.0, 8.0]


def test_g58_and_g59_name_their_changes(driver):
    df, events = run("G1 F1000 X1 Y0 Z0\nG58 X5\nX2\nG59 X1 Y2\nX3\nG59 X1\nG25 X-9\nX4\n")
    # The second G59 and the limit block leave the frame as it was.
    assert kinds(events) == [(0, None, "start"), (1, 2, "G58"), (2, 4, "G59")]
    assert events["frame_tx"].to_list() == [0.0, 5.0, 6.0]
    assert events["frame_ty"].to_list() == [0.0, 0.0, 2.0]
    assert df["X"].to_list() == [1.0, 7.0, 9.0, 10.0]


def test_the_start_frame_is_the_first_event(driver):
    _, events = run(*PROGRAMS["start"][:1], **PROGRAMS["start"][1])
    assert kinds(events) == [(0, None, "start"), (1, 2, "ATRANS")]
    assert events["frame_tx"].to_list() == [7.0, 8.0]


def test_a_loop_gives_one_event_per_execution_with_the_evaluated_angle(driver):
    _, events = run(LOOP)
    assert kinds(events) == [
        (0, None, "start"),
        (1, 4, "AROT"),
        (2, 4, "AROT"),
        (3, 4, "AROT"),
        (4, 8, "TRANS"),
    ]
    for row, total in zip((1, 2, 3), (10, 30, 60), strict=True):
        assert events.row(row)[3:12] == pytest.approx(rot_z(total))


def test_a_statement_inside_a_subprogram_reports_the_call_line(driver):
    df, events = run(CALLS, subprograms={"TILT": TILT})
    # Rows 1 and 5 are the call blocks; the frame changes on the rows of the body.
    assert df["line_no"].to_list() == [1, 2, 2, 2, 3, 4, 4, 4, 5]
    assert kinds(events) == [
        (0, None, "start"),
        (2, 2, "ROT"),
        (3, 2, "ATRANS"),
        (6, 4, "ROT"),
        (7, 4, "ATRANS"),
    ]


def test_work_offsets_and_suppression(driver):
    _, events = run(OFFSETS, work_offsets=PROGRAMS["offsets"][1]["work_offsets"])
    assert kinds(events) == [
        (0, 1, "work_offset"),
        # TRANS has no row of its own, so it shares row 1 with the G53 block that follows.
        (1, 2, "TRANS"),
        # G53 holds for its block; the frame is back on the next row.
        (1, 3, "suppress"),
        (2, 3, "restore"),
        (3, 5, "suppress"),
        # G55 is selected before a row shows the restored frame, so it names the change.
        (5, 7, "work_offset"),
        (7, 9, "ATRANS"),
    ]
    assert events["frame_tx"].to_list()[:4] == [100.0, 100.0, 0.0, 100.0]


def test_consecutive_suppressing_blocks_share_one_pair_of_events(driver):
    text = "G54 G1 F1000 X0 Y0 Z0\nG53 X7\nG53 X8\nX1\n"
    _, events = run(text, work_offsets={"G54": [100, 0, 0, 0, 0, 0]})
    assert kinds(events) == [(0, 1, "work_offset"), (1, 2, "suppress"), (3, 3, "restore")]


@pytest.mark.parametrize("statement", ["ROT Z=0", "TRANS", "ATRANS X0", "G54", "N30 AROT Z=0"])
def test_a_statement_that_keeps_the_frame_does_not_name_a_pending_restore(driver, statement):
    text = f"G54 G1 F1000 X0 Y0 Z0\nG53 X7\n{statement}\nX8\n"
    _, events = run(text, work_offsets={"G54": [100, 0, 0, 0, 0, 0]})
    assert kinds(events) == [(0, 1, "work_offset"), (1, 2, "suppress"), (2, 2, "restore")]
    assert events["frame_tx"].to_list() == [100.0, 0.0, 100.0]


def test_a_statement_that_changes_the_frame_names_the_change_after_a_suppressing_block(driver):
    text = "G54 G1 F1000 X0 Y0 Z0\nG53 X7\nTRANS X1\nX8\n"
    _, events = run(text, work_offsets={"G54": [100, 0, 0, 0, 0, 0]})
    assert kinds(events) == [(0, 1, "work_offset"), (1, 2, "suppress"), (2, 3, "TRANS")]
    assert events["frame_tx"].to_list() == [100.0, 0.0, 101.0]


def test_a_program_ending_on_a_suppressing_block_reports_the_frame_coming_back(driver):
    df, events = run("G54 G1 F1000 X0 Y0 Z0\nG53 X7\n", work_offsets={"G54": [100, 0, 0, 0, 0, 0]})
    assert kinds(events) == [(0, 1, "work_offset"), (1, 2, "suppress"), (2, 2, "restore")]
    assert df.height == 2


def test_a_selection_without_a_table_is_no_event(driver):
    _, events = run("G54 G1 F1000 X1 Y0 Z0\nG55\nX2\n")
    assert kinds(events) == [(0, None, "start")]


def test_an_empty_program_reports_the_start_frame(driver):
    df, events = run("")
    assert df.height == 0
    assert kinds(events) == [(0, None, "start")]
    assert events.row(0)[3:] == pytest.approx(IDENTITY)


@pytest.mark.parametrize("name", sorted(PROGRAMS))
@pytest.mark.parametrize("batch_size", [1, 3, 500_000])
def test_events_reproduce_the_frame_columns(driver, name, batch_size):
    text, options = PROGRAMS[name]
    # Reference: the dense columns, null except where the frame changed.
    dense = pl.concat(
        list(nc_to_batches(text, include_frame=True, disable_forward_fill=True, **options)),
        how="diagonal",
    )
    changes = (
        dense.with_row_index("row_idx")
        .filter(pl.col("frame_r11").is_not_null())
        .select(pl.col("row_idx").cast(pl.Int64), *FRAME)
    )
    df, events = run(text, batch_size=batch_size, **options)
    assert df.height == dense.height
    assert "unknown" not in events["kind"].to_list()
    assert events["row_idx"].is_sorted()
    # The last event of a row is the frame on that row; an event at the row count has no row.
    replayed = (
        events.filter(pl.col("row_idx") < df.height)
        .group_by("row_idx", maintain_order=True)
        .last()
        .select("row_idx", *FRAME)
    )
    assert_frame_equal(replayed, changes)


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_the_rows_do_not_depend_on_the_option(driver, name):
    text, options = PROGRAMS[name]
    plain = pl.concat(list(nc_to_batches(text, include_line_numbers=True, **options)), how="diagonal")
    df, _ = run(text, **options)
    assert_frame_equal(df, plain)
