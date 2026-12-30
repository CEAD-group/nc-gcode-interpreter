#!/usr/bin/env python3
"""Compare the run path of git refs by instructions retired. Standard library only.

Each ref is checked out in its own worktree and installed, as a release build, in its own
virtual environment, so no ref can measure another ref's build. Every program runs once per
ref and round, rounds alternate between the refs, and the table keeps the minimum per cell.
Instructions retired hardly depend on the load of the machine, unlike wall time.

Needs git, uv, and a counter: /usr/bin/time -l on macOS or perf stat on Linux.

    python scripts/compare_refs.py v0.4.5 HEAD --runs 3 --output tmp/compare.md
"""

import argparse
import json
import platform
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "nc-gcode-interpreter"

# Runs one program in the ref's environment; the import is measured with the run.
RUNNER = """
import json, sys
import nc_gcode_interpreter as nc
path, options = sys.argv[1], json.loads(sys.argv[2])
if path == "-":
    print(0)
else:
    frame, _ = nc.nc_to_dataframe(open(path).read(), **options)
    print(frame.height)
"""


def mixed(scale):
    lines = ["G1 F3000 X0 Y0 Z0", "R1=0", "DEF REAL VV[4]", "DEF STRING[20] STR1"]
    for i in range(int(100_000 * scale)):
        lines += [
            f"R1=R1+SIN({i})*2",
            f"VV[{i % 4}]=R1 X=VV[{i % 4}]+ROUND(R1) Y={i % 100}",
            f"TRANS X{i % 5} Y0",
            f"G1 X{i % 100} Y{i % 50}",
            'MSG("layer "<<R1)',
            'STR1="a"<<R1',
            'BAR(1,"x",R1)',
        ]
    return lines, {}


def g1(scale):
    lines = ["G1 F1000 X0 Y0 Z0"]
    lines += [
        f"N{i} G1 X{i}.5 Y{i}.25 Z1. A=0.0 E={i}" for i in range(int(600_000 * scale))
    ]
    return lines, {}


def bspline(scale):
    rng = random.Random(181)
    lines = ["G54", "G1 X0 Y0 Z5 F3000", "N10 BSPLINE SD=3 F2400"]
    x = y = 0.0
    for i in range(int(300_000 * scale)):
        x += rng.uniform(-1, 1.5)
        y += rng.uniform(-1.5, 1)
        extra = ("", f" PL={rng.uniform(0.1, 2):.3f}", " PW=0.5", " PW=2")[i % 4]
        lines.append(
            f"N{20 + 10 * i} X{x:.3f} Y{y:.3f} Z{5 + rng.uniform(-0.1, 0.1):.3f}{extra}"
        )
    lines += [f"G1 X{x + 1:.3f} Y{y:.3f} Z10", "M30"]
    return lines, {}


def msg_long(scale):
    text = "of the part, extruder temperature and bed temperature are steady now"
    lines = ["G1 F100 X0"]
    lines += [f'MSG("layer {i:06d} {text}")' for i in range(int(300_000 * scale))]
    return lines, {}


def str_short(scale):
    lines = ["DEF STRING[30] STR1"]
    lines += [f'STR1="abcdefghij{i:010d}"' for i in range(int(300_000 * scale))]
    return lines, {}


def functions(scale):
    lines = ["R1=0"] + [f"R1=R1+SIN({i % 360})*2" for i in range(int(300_000 * scale))]
    return lines, {}


def subprograms(scale):
    lines = ["G1 F2000 X0 Y0 Z0", "R1=0 R2=0"]
    for layer in range(int(2_000 * scale)):
        lines += [
            f"N{layer * 10} LAYER({layer}, {layer % 7 + 0.5})",
            "PASS P4",
            "FOR R5=1 TO 6",
            "  STITCH(R5, 2)",
            "ENDFOR",
            "R1=0",
            "WHILE R1<3",
            "  L20 P2",
            "  R1=R1+1",
            "ENDWHILE",
            f"G1 Z{layer * 0.2:.1f}",
        ]
    lines.append("M30")
    subs = {
        "LAYER": "PROC LAYER(REAL NUM, REAL OFS)\nR20=NUM*0.2\nG1 Z=R20 F1500\nTRANS X=OFS\n"
        "G1 X0 Y0\nG1 X100 Y0\nG1 X100 Y50\nTRANS\nM17\n",
        "PASS": "G1 X10 Y10\nG1 X90 Y10\nG1 X90 Y40\nG1 X10 Y40\nSEAM\nM17\n",
        "SEAM": "G0 Z=IC(1)\nG1 Z=IC(-1) F500\nM17\n",
        "STITCH": "PROC STITCH(INT IDX, REAL STEP)\nR21=IDX*STEP\nG1 X=R21 Y=R21+1\n"
        "G1 X=R21+2 Y=R21\nM17\n",
        "L20": "R2=R2+1\nG1 X=R2 Y=R1\nG1 X=R2+1 Y=R1+1\nM17\n",
    }
    return lines, {"subprograms": subs, "iteration_limit": 100_000}


def loops(scale):
    lines = ["DEF REAL VV[4]", "R1=0 R2=0 R3=0 R4=0 R5=0", "R9=1", "R21=0"]
    lines += ["G1 F1000 X0 Y0 Z0", f"FOR R10=1 TO {max(1, int(4_000 * scale))}"]
    for i in range(20):
        lines += [
            f"N{i} R{i % 5 + 1}=R{i % 5 + 1}+SIN(R9)*2 X=R1 Y=VV[{i % 4}]+{i}",
            f"G1 X{i} Y{i} Z=R2",
        ]
    lines += ["IF R10>2", 'MSG("layer "<<R10)', "ELSE", "R3=R3+1", "ENDIF"]
    lines += ["SUB1(R10,2)", "L20 P2", "ENDFOR", "R11=0"]
    lines += [f"WHILE R11<{max(1, int(3_000 * scale))}", "R11=R11+1", "SUB1(R11,1)"]
    lines += ["G1 X=R11 Y=COS(R11)", "ENDWHILE", "M30"]
    subs = {
        "SUB1": "PROC SUB1(REAL A1, REAL B1)\nR20=A1*B1\nG1 X=R20 Y=A1\nTRANS X=B1\n"
        "G1 X1 Y1\nTRANS\nM17\n",
        "L20": "R21=R21+1\nG1 X=R21\nM17\n",
    }
    return lines, {"subprograms": subs, "iteration_limit": 100_000}


WORKLOADS = {
    "mixed": (
        "mixed: expressions, frames, MSG, string assignments, unsupplied calls",
        mixed,
    ),
    "g1": ("G1-heavy: generated motion lines", g1),
    "bspline": ("BSPLINE-heavy: SD, PW and PL", bspline),
    "msg_long": ("string-heavy: MSG with a 78-character string", msg_long),
    "str_short": ("string-heavy: assignments of a 20-character string", str_short),
    "subprograms": (
        "subprogram-heavy: calls with arguments, P repetitions, loops",
        subprograms,
    ),
    "loops": ("loops: FOR and WHILE over expression lines and calls", loops),
    "functions": ("function lines: R1=R1+SIN(n)*2", functions),
}


def write_workloads(names, scale, directory):
    """Write each program and its options; returns {name: (path, options)}."""
    directory.mkdir(parents=True, exist_ok=True)
    programs = {}
    for name in names:
        lines, options = WORKLOADS[name][1](scale)
        path = directory / f"{name}.mpf"
        path.write_text("\n".join(lines) + "\n")
        programs[name] = (path, options)
    return programs


def git(*args, cwd=ROOT):
    return subprocess.check_output(("git", *args), cwd=cwd, text=True).strip()


def install(ref, workdir):
    """Check out and build one ref; returns (commit, python, version)."""
    commit = git("rev-parse", "--verify", f"{ref}^{{commit}}")
    tree = workdir / "trees" / commit
    if not tree.exists():
        git("worktree", "add", "--detach", str(tree), commit)
    if git("rev-parse", "HEAD", cwd=tree) != commit:
        sys.exit(f"{tree} is not at {commit}")
    venv = workdir / "venvs" / commit
    python = venv / "bin" / "python"
    if not python.exists():
        subprocess.run(["uv", "venv", "--quiet", str(venv)], cwd=ROOT, check=True)
    # The worktree path holds the full commit, so a cached build of another ref never matches.
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--quiet",
            "--python",
            str(python),
            "--reinstall-package",
            PACKAGE,
            "--refresh-package",
            PACKAGE,
            str(tree),
        ],
        check=True,
    )
    module = subprocess.check_output(
        [
            str(python),
            "-c",
            "import nc_gcode_interpreter._internal as m; print(m.__file__)",
        ],
        text=True,
    ).strip()
    if not Path(module).resolve().is_relative_to(venv.resolve()):
        sys.exit(f"{ref} imports {module}, which is not in its own environment {venv}")
    version = subprocess.check_output(
        [
            str(python),
            "-c",
            f"import importlib.metadata as m; print(m.version('{PACKAGE}'))",
        ],
        text=True,
    ).strip()
    return commit, python, version


def counter_command():
    if platform.system() == "Darwin":
        return ["/usr/bin/time", "-l"]
    if shutil.which("perf"):
        return ["perf", "stat", "-x", ",", "-e", "instructions:u"]
    sys.exit(
        "no instruction counter: needs /usr/bin/time -l (macOS) or perf stat (Linux)"
    )


def parse_instructions(stderr):
    """Read the instruction count from /usr/bin/time -l or perf stat -x, output."""
    if match := re.search(r"^\s*(\d+)\s+instructions retired", stderr, re.MULTILINE):
        return int(match.group(1))
    if match := re.search(r"^(\d+),[^,]*,instructions", stderr, re.MULTILINE):
        return int(match.group(1))
    raise ValueError(f"no instruction count in:\n{stderr}")


def measure(python, path, options):
    """Run one program once; returns (instructions, rows)."""
    argument = "-" if path is None else str(path)
    result = subprocess.run(
        [*counter_command(), str(python), "-c", RUNNER, argument, json.dumps(options)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{python} failed on {argument}:\n{result.stderr}")
    return parse_instructions(result.stderr), int(result.stdout.split()[-1])


def change(base, value):
    return f"{(value - base) / base * 100:+.1f} %"


def table(refs, rows):
    """Markdown table; rows is [(label, [instructions per ref], [row counts per ref])]."""
    header = ["program", *(f"`{ref}`" for ref in refs)]
    header += [f"`{ref}` against `{refs[0]}`" for ref in refs[1:]]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for label, counts, row_counts in rows:
        cells = [label, *(f"{count / 1e9:.2f} G" for count in counts)]
        cells += [change(counts[0], count) for count in counts[1:]]
        if len(set(row_counts)) > 1:
            cells[0] += f" (rows differ: {', '.join(map(str, row_counts))})"
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "refs", nargs="+", help="git refs; the first is the base of the comparison"
    )
    parser.add_argument(
        "--runs", type=int, default=3, help="rounds; the minimum is kept"
    )
    parser.add_argument(
        "--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS)
    )
    parser.add_argument(
        "--scale", type=float, default=1.0, help="multiplies every program size"
    )
    parser.add_argument("--workdir", type=Path, default=ROOT / "tmp" / "compare-refs")
    parser.add_argument(
        "--output", type=Path, help="also write the table and the commits here"
    )
    args = parser.parse_args()

    installs = [install(ref, args.workdir) for ref in args.refs]
    programs = write_workloads(args.workloads, args.scale, args.workdir / "programs")
    cases = [("startup: import and exit", None, {})]
    cases += [
        (WORKLOADS[name][0], path, options)
        for name, (path, options) in programs.items()
    ]

    best = [[None] * len(installs) for _ in cases]
    row_counts = [[None] * len(installs) for _ in cases]
    for run in range(args.runs):
        for case, (label, path, options) in enumerate(cases):
            # Alternate the order of the refs so a drift of the machine favours none of them.
            order = (
                range(len(installs)) if run % 2 == 0 else reversed(range(len(installs)))
            )
            for index in order:
                count, rows = measure(installs[index][1], path, options)
                best[case][index] = min(count, best[case][index] or count)
                row_counts[case][index] = rows
            print(f"run {run + 1}/{args.runs}: {label}", file=sys.stderr)

    report = table(
        args.refs,
        [(c[0], b, r) for c, b, r in zip(cases, best, row_counts, strict=True)],
    )
    commits = "\n".join(
        f"- `{ref}`: {c} ({v})"
        for ref, (c, _, v) in zip(args.refs, installs, strict=True)
    )
    text = (
        f"Instructions retired, minimum of {args.runs} runs.\n\n{report}\n\n{commits}\n"
    )
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
