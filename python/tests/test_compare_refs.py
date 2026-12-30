"""Exercise the parts of scripts/compare_refs.py that need no build: programs, counter output, table."""

import importlib.util
from pathlib import Path

import nc_gcode_interpreter as nc

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_refs.py"
spec = importlib.util.spec_from_file_location("compare_refs", SCRIPT)
assert spec is not None and spec.loader is not None
compare_refs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_refs)


def test_every_program_runs_on_this_build(tmp_path):
    programs = compare_refs.write_workloads(compare_refs.WORKLOADS, 0.001, tmp_path)
    for path, options in programs.values():
        nc.nc_to_dataframe(path.read_text(), **options)


def test_the_programs_are_the_same_on_every_call(tmp_path):
    first = compare_refs.write_workloads(compare_refs.WORKLOADS, 0.001, tmp_path / "a")
    second = compare_refs.write_workloads(compare_refs.WORKLOADS, 0.001, tmp_path / "b")
    for name in compare_refs.WORKLOADS:
        assert first[name][0].read_text() == second[name][0].read_text(), name


def test_the_count_is_read_from_both_counters():
    time_output = "  1.00 real  0.90 user\n  123456789  instructions retired\n  4567  cycles elapsed\n"
    perf_output = "987654321,,instructions:u,1000,100.00,,\n"
    assert compare_refs.parse_instructions(time_output) == 123456789
    assert compare_refs.parse_instructions(perf_output) == 987654321


def test_the_table_gives_the_change_against_the_first_ref_and_flags_other_rows():
    text = compare_refs.table(
        ["base", "head"],
        [("same", [2e9, 1.5e9], [10, 10]), ("differs", [1e9, 1.1e9], [10, 11])],
    )
    assert "| same | 2.00 G | 1.50 G | -25.0 % |" in text
    assert "| differs (rows differ: 10, 11) | 1.00 G | 1.10 G | +10.0 % |" in text
