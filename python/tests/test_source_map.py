"""Source map: byte ranges of every block and word, from a parse without execution (#163)."""

import io
import re

import polars as pl
import pytest
from nc_gcode_interpreter import (
    NcError,
    SourceMap,
    nc_source_map,
    nc_to_batches,
    nc_to_dataframe,
)


def part(source: bytes, start, end) -> str | None:
    return None if start is None else source[start:end].decode()


def words_as_text(program: str, smap: SourceMap | None = None) -> list[tuple]:
    """(kind, whole word, name, index, value) of every word, as text."""
    source = program.encode()
    smap = smap or nc_source_map(program)
    return [
        (
            row["kind"],
            part(source, row["start"], row["end"]),
            part(source, row["name_start"], row["name_end"]),
            part(source, row["index_start"], row["index_end"]),
            part(source, row["value_start"], row["value_end"]),
        )
        for row in smap.words.iter_rows(named=True)
    ]


@pytest.mark.parametrize(
    "line, name, index, value",
    [
        ("X10.5", "X", None, "10.5"),
        ("JERKLIM[RA1]=100 + 50", "JERKLIM", "RA1", "100 + 50"),
        ("$MA_X[AX1]=2", "$MA_X", "AX1", "2"),
        ("R1=R2*2", "R1", None, "R2*2"),
        ("E=IC(1+2*3)", "E", None, "IC(1+2*3)"),
        ("F=R1*2", "F", None, "R1*2"),
        ("N10", "N", None, "10"),
        ("M30", "M", None, "30"),
        ("G1", "G", None, "1"),
        ('MSG("M30 F100")', "MSG", None, '("M30 F100")'),
        ("GOTOF LBL1", "GOTOF", None, "LBL1"),
        ("IF R1 > 2", "IF", None, "R1 > 2"),
        ("ATRANS X10 Y=R1", "ATRANS", None, None),
    ],
)
def test_issue_table(line, name, index, value):
    first = words_as_text(line)[0]
    assert first[1] == line
    assert first[2:] == (name, index, value)


def test_strings_and_frame_arguments_are_child_words():
    smap = nc_source_map('MSG("M30 F100")\nATRANS X10 Y=R1\nGOTOF LBL1')
    rows = smap.words.select("block_id", "word", "parent", "kind").rows()
    assert rows == [
        (0, 0, None, "call"),
        (0, 1, 0, "string"),
        (1, 0, None, "frame"),
        (1, 1, 0, "address"),
        (1, 2, 0, "assignment"),
        (2, 0, None, "jump"),
        (2, 1, 0, "jump_target"),
    ]
    assert words_as_text('MSG("M30 F100")')[1][4] == "M30 F100"


def test_kinds_the_editor_relies_on():
    program = "N10 G1 X1 F100 ; start\nLBL1: X2\nGOTOB LBL1\nWHILE R1<3\nENDWHILE\nT=\"DRILL\"\n"
    kinds = nc_source_map(program).words["kind"].cast(pl.String).to_list()
    assert kinds == [
        "block_number",
        "g_command",
        "address",
        "address",
        "comment",
        "label",
        "address",
        "jump",
        "jump_target",
        "control",
        "control",
        "assignment",
        "string",
    ]
    groups = nc_source_map("G1 G54 BSPLINE").words["group"].to_list()
    assert groups == ["gg01_motion", "gg08_work_offset", "gg01_motion"]


def coverage_holds(program: str, smap: SourceMap, source: str = "") -> None:
    """Every byte is in one block range or one line terminator; words lie in their blocks."""
    text = program.encode()
    blocks = smap.blocks.filter(pl.col("source") == source).sort("start")
    position = 3 if text.startswith(b"\xef\xbb\xbf") else 0
    for block in blocks.iter_rows(named=True):
        assert block["start"] == position
        assert block["start"] <= block["end"] <= block["next"]
        assert text[block["end"] : block["next"]] in (b"", b"\n", b"\r\n")
        position = block["next"]
    assert position == len(text)
    spans = smap.words.join(blocks.select("block_id", pl.col("start").alias("b0"), pl.col("end").alias("b1")), on="block_id")
    assert spans.filter((pl.col("start") < pl.col("b0")) | (pl.col("end") > pl.col("b1"))).is_empty()
    for column in ("name", "index", "value"):
        inside = spans.filter(pl.col(f"{column}_start").is_not_null())
        assert inside.filter((pl.col(f"{column}_start") < pl.col("start")) | (pl.col(f"{column}_end") > pl.col("end"))).is_empty()


FIXTURES = {
    "crlf": "N10 G1 X1 F100\r\nX2 ; two\r\nM30\r\n",
    "mixed": "N10 G1 X1 F100\nX2\r\n\nX3\r\nM30",
    "non_ascii": 'G1 X1 F100 ; Ø 12 mm\nMSG("Hinweis: Düse")\nX2 ; °C\n',
    "emoji": 'MSG("done 🙂") ; ✅\nX1 ; 🚀🚀\n',
    "bom": "\ufeffG1 X10 F100\nX20\n",
    "bom_crlf": "\ufeffG1 X10 F100\r\nX20",
    "no_spaces": "G54\nN10G55\nN20G1X3 Y0 Z0\nG1 X1 Y0 Z0 F100\n",
    "trailing_blank_lines": "X1\n\n\n",
    "structures": "R1=0\nWHILE R1<2 ; loop\nX=R1\nR1=R1+1\nENDWHILE\nIF R1==2\nX5\nELSE\nX6\nENDIF\nM30\n",
}


@pytest.mark.parametrize("name", FIXTURES)
def test_every_byte_belongs_to_one_block(name):
    program = FIXTURES[name]
    coverage_holds(program, nc_source_map(program))


def test_non_ascii_offsets_are_bytes():
    program = FIXTURES["emoji"]
    smap = nc_source_map(program)
    texts = words_as_text(program, smap)
    assert texts[1] == ("string", '"done 🙂"', None, None, "done 🙂")
    assert texts[2][1] == "; ✅"
    second = smap.blocks.row(1, named=True)
    assert second["start"] == len(program.split("\n")[0].encode()) + 1


def test_byte_order_mark_keeps_its_bytes():
    smap = nc_source_map(FIXTURES["bom"])
    first = smap.blocks.row(0, named=True)
    assert (first["line"], first["start"]) == (1, 3)
    assert smap.words.row(0, named=True)["start"] == 3
    assert smap.block_at(1) is None
    assert smap.block_at(3)["line"] == 1


def test_crlf_terminator_is_outside_the_block():
    program = FIXTURES["crlf"]
    blocks = nc_source_map(program).blocks
    for block in blocks.iter_rows(named=True):
        assert program.encode()[block["end"] : block["next"]] == b"\r\n"


def test_blocks_without_spaces_keep_their_words_and_carry_the_interpreter_error():
    program = FIXTURES["no_spaces"]
    smap = nc_source_map(program)
    assert smap.blocks["kind"].cast(pl.String).to_list() == ["statement"] * 4
    diagnostics = smap.blocks["diagnostic"].to_list()
    assert diagnostics[0] is None and diagnostics[3] is None
    assert "The word 'N10G55' is not supported" in diagnostics[1]
    assert "The word 'N20G1X3' is not supported" in diagnostics[2]
    assert smap.words.filter(pl.col("block_id") == 1)["kind"].cast(pl.String).to_list() == ["unseparated_words"]
    with pytest.raises(NcError, match="The word 'N10G55' is not supported"):
        nc_to_dataframe(program)


def test_a_supplied_subprogram_name_is_not_refused():
    """The map decides with the registry of the run (#140): A1B is a call when A1B is supplied."""
    program = "G1 X0 F100\nA1B\nX1\n"
    assert "The word 'A1B'" in nc_source_map(program).blocks["diagnostic"][1]
    with pytest.raises(NcError, match="The word 'A1B'"):
        nc_to_dataframe(program)
    subprograms = {"a1b": "X5\nM17\n"}
    assert nc_source_map(program, subprograms=subprograms).blocks["diagnostic"].to_list() == [None] * 5
    df, _ = nc_to_dataframe(program, subprograms=subprograms)
    assert df["X"].to_list() == [0.0, 0.0, 5.0, 5.0, 1.0]


REFUSED_AS_WRITTEN = [
    "G1 MIRROR X0",
    "G0 X1 TRANS X5",
    "CALL FOO",
    "DEFINE X AS Y",
    "X1 WHEN TRUE DO M3",
    "WHEN TRUE",
    "REPEATB LBL1",
    "P3 FOO",
    "P=3 FOO",
    "TOFRAME",
    "G999 X1",
    'RET("LBL", 1)',
    "M1 M2 M3 M4 M5 M6",
    "ENDIF",
    "IF R1>2",
    "N10G55",
    "/1 N10 G1 X1",
    "/",
    "/9",
    "/N10 G1 X1 (bad",
    "/10 X1",
    "G1 X10 Y=",
    "X1 ELSE",
    "BSPLINE P=2",
    "ROTS X10 Y20",
    "ROTS X10 Y20 Z3",
    "ROT RPL=10 X5",
    "ROT A5",
    "AROT X1 X2",
    'ROT X="a"',
    "MIRROR RPL=1",
    'G25 X="a"',
    "R1=FGREF[X]",
    "IF FGREF[X]>1",
    "PROC FOO(INT A)",
    "R1=FOO(1)",
    "R1=SIN(1,2)",
    'R1=SUBSTR("a")',
    "DEF REAL A=SIN(1,2,3)",
    "TRANS X=FOO(1)",
    "WHILE FOO(1)>2",
    "$AA_IW[X]=1",
    "R1=CTRANS(X,1)",
    '$P_X[1]="c"',
    "DEF STRING[5] STR1=1",
    'DEF REAL VAR1="x"',
    'FOR R1="a" TO 2',
    'R1=1+"abc"',
    'R1=("a")+1',
    'R1=SIN("a")',
    "R1=WW[1,2,3,4]",
]


@pytest.mark.parametrize("line", REFUSED_AS_WRITTEN)
@pytest.mark.parametrize("stage1", ["0", "1"])
def test_the_diagnostic_is_the_error_of_the_run(line, stage1, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", stage1)
    diagnostic = nc_source_map(line).blocks["diagnostic"][0]
    assert diagnostic is not None
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(line)
    assert excinfo.value.line == 1
    details = str(excinfo.value).split("Details: ", 1)[1]
    assert " ".join(details.split()) == diagnostic


class Served:
    names = ("$A_DBB", "PLC_VALUE")

    def read(self, name, indices):
        return 0.0

    def write(self, name, indices, value):
        pass


REFUSED_FOR_THE_NAMES_OF_THE_RUN = [
    ("M6", {"m_function_subprograms": {6: "TC"}}),
    ("FOO", {"required_subprograms": ["foo"]}),
    ("FOO(,1)", {"subprograms": {"FOO": "PROC FOO(REAL A, REAL B)\nM17\n"}}),
    ("FOR PLC_VALUE=1 TO 2", {"external_variables": Served()}),
    ("PLC_VALUE=IC(1)", {"external_variables": Served()}),
    ("R1=FGREF[X]", {"external_variables": Served()}),
    ("DEF REAL PLC_VALUE", {"external_variables": Served()}),
    ("DEF REAL VAR1, PLC_VALUE", {"external_variables": Served()}),
    ('PLC_VALUE="s"', {"external_variables": Served()}),
    ('PLC_VALUE[1]="c"', {"external_variables": Served()}),
]


@pytest.mark.parametrize("line, names", REFUSED_FOR_THE_NAMES_OF_THE_RUN)
@pytest.mark.parametrize("stage1", ["0", "1"])
def test_the_map_takes_the_names_of_the_run(line, names, stage1, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", stage1)
    diagnostic = nc_source_map(line, **names).blocks["diagnostic"][0]
    assert diagnostic is not None
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(line, **names)
    assert excinfo.value.line == 1
    details = str(excinfo.value).split("Details: ", 1)[1]
    assert " ".join(details.split()) == diagnostic


STRING_CALLS = {
    'FOO("abc",1)': "PROC FOO(STRING[10] S1, REAL A1)\nM17\n",
    'FOO("a","b")': "PROC FOO(STRING[5] S1, STRING[5] S2)\nM17\n",
    'FOO(1,"a",2)': "PROC FOO(REAL A1, STRING[5] S1, REAL A2)\nM17\n",
    'PCALL FOO("abc",1)': "PROC FOO(STRING[10] S1, REAL A1)\nM17\n",
    'FOO("a,,b",1)': "PROC FOO(STRING[10] S1, REAL A1)\nM17\n",
}

WRITTEN_OUT_AS_THEY_ARE = [
    'MSG("a"<<AXNAME("X"))',
    'MSG("a"<<TOUPPER("x"))',
    'BAR(GETT("T",1))',
    'CYCLE800(1,"TC1",0,57,0,0,0,ITOR(1))',
    'WRITE(R1,"f",ITOR(3))',
    'MSG("v"<<R1<<SIN(1,2))',
    "BAR(FGREF[X])",
    "MSG(WW[1,2,3,4])",
    "CYCLE(1,,3)",
]


@pytest.mark.parametrize("line", [*STRING_CALLS, *WRITTEN_OUT_AS_THEY_ARE])
@pytest.mark.parametrize("stage1", ["0", "1"])
def test_arguments_the_run_does_not_evaluate_are_not_checked(line, stage1, monkeypatch):
    # A string argument is no omitted one, and a call that is written to the output keeps its text.
    monkeypatch.setenv("NC_STAGE1", stage1)
    subprograms = {"FOO": STRING_CALLS[line]} if line in STRING_CALLS else None
    assert nc_source_map(line, subprograms=subprograms).blocks["diagnostic"][0] is None
    df, _ = nc_to_dataframe(line, subprograms=subprograms)
    assert df["non_returning_function_call"][0] == line.removeprefix("PCALL ")


@pytest.mark.parametrize(
    "line, message",
    [
        ("R1=SIN(,1)", "SIN does not take omitted arguments"),
        ("FGROUP(,X)", "FGROUP does not take omitted arguments"),
        ("PRESETON(X,,1)", "PRESETON does not take omitted arguments"),
    ],
)
def test_an_omitted_argument_is_refused_where_the_run_reads_by_position(line, message):
    assert nc_source_map(line).blocks["diagnostic"][0] == message
    with pytest.raises(NcError, match=message):
        nc_to_dataframe(line)


@pytest.mark.parametrize("stage1", ["0", "1"])
def test_a_block_address_is_no_variable_name(stage1, monkeypatch):
    monkeypatch.setenv("NC_STAGE1", stage1)
    diagnostic = nc_source_map("DEF REAL PW").blocks["diagnostic"][0]
    assert diagnostic.startswith("Cannot define a variable named 'PW'")
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe("DEF REAL PW")
    assert excinfo.value.kind == "reserved_name_used_as_variable"
    assert diagnostic in " ".join(str(excinfo.value).split())


def test_a_single_name_is_not_a_list_of_names():
    with pytest.raises(TypeError, match="external_variables must be a list of names"):
        nc_source_map("X1\n", external_variables="EXT")
    with pytest.raises(TypeError, match="required_subprograms must be a list of names"):
        nc_source_map("X1\n", required_subprograms="TC")
    with pytest.raises(TypeError, match="required_subprograms must be a list of names"):
        nc_to_dataframe("X1\n", required_subprograms="TC")


def test_too_many_indices_are_refused_on_their_line():
    program = "X1\nR1=WW[1,2,3,4]\n"
    with pytest.raises(NcError, match="Invalid number of indices for variable array") as excinfo:
        nc_to_dataframe(program)
    assert excinfo.value.line == 2
    assert excinfo.value.kind == "parse_context"
    assert nc_source_map(program).blocks["diagnostic"][1] == "Invalid number of indices for variable array"


class IterableProvider:
    """A provider that can be iterated, and whose iteration does not give its names."""

    names = ("PLC_VALUE",)

    def __iter__(self):
        return iter(())

    def read(self, name, indices):
        return 0.0

    def write(self, name, indices, value):
        pass


def test_a_provider_without_names_is_the_same_error_for_the_map_and_the_run():
    class Nameless:
        def read(self, name, indices):
            return 0.0

        def write(self, name, indices, value):
            pass

    with pytest.raises(AttributeError, match="has no attribute 'names'") as run:
        nc_to_dataframe("X1\n", external_variables=Nameless())
    with pytest.raises(AttributeError) as mapped:
        nc_source_map("X1\n", external_variables=Nameless())
    assert str(mapped.value) == str(run.value)


def test_the_names_of_a_provider_are_its_names_attribute():
    # The run reads `names`, so the map does too, also when the provider is iterable.
    program = "DEF REAL PLC_VALUE\n"
    diagnostic = nc_source_map(program, external_variables=IterableProvider()).blocks["diagnostic"][0]
    assert diagnostic is not None
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(program, external_variables=IterableProvider())
    assert diagnostic in " ".join(str(excinfo.value).split())
    names = (name for name in ["plc_value"])
    assert nc_source_map(program, external_variables=names).blocks["diagnostic"][0] == diagnostic


@pytest.mark.parametrize(
    "program, line",
    [
        ('MSG("a\nb")\nG1 X1 F1\n', 1),
        ('IF 1==1\nMSG("A\nB")\nENDIF\n', 2),
        ('X1\nDEF STRING[9] STR1="a\r\nb"\n', 2),
    ],
)
@pytest.mark.parametrize("stage1", ["0", "1"])
def test_a_string_ends_on_its_line(program, line, stage1, monkeypatch):
    # #178: no row can carry the id of a block the map does not have.
    monkeypatch.setenv("NC_STAGE1", stage1)
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(program, include_block_ids=True)
    assert excinfo.value.line == line
    blocks = nc_source_map(program).blocks
    assert blocks["kind"][line - 1] == "unparsed"
    assert blocks["diagnostic"][line - 1] in " ".join(str(excinfo.value).split())


def test_names_the_run_serves_are_not_refused():
    served = ["plc", "$AA_IW"]
    assert nc_source_map("R1=PLC[1,2,3,4]\n$AA_IW[X]=1\n", external_variables=served).blocks["diagnostic"].to_list() == [
        None,
        None,
    ]
    subprograms = {"TC": "M17\n"}
    names = {"m_function_subprograms": {6: "tc"}, "required_subprograms": ["TC"]}
    assert nc_source_map("M6\nTC\n", subprograms=subprograms, **names).blocks["diagnostic"].to_list() == [None] * 3


@pytest.mark.parametrize(
    "names, message",
    [
        ({"external_variables": ["fgref"]}, "Invalid external_variables: fgref is a reserved NC command"),
        ({"subprograms": {"when": "M17\n"}}, "Invalid subprograms: WHEN is a keyword of synchronized actions"),
        ({"required_subprograms": ["DO"]}, "Invalid required_subprograms: DO is a keyword of synchronized actions"),
        ({"m_function_subprograms": {6: "every"}}, "Invalid m_function_subprograms: EVERY is a keyword"),
        ({"subprograms": {"a": "", "A": ""}}, "Invalid subprograms: more than one entry for A"),
    ],
)
def test_names_the_run_refuses_are_refused_with_its_message(names, message):
    with pytest.raises(ValueError, match=re.escape(message)) as mapped:
        nc_source_map("X1\n", **names)
    with pytest.raises(ValueError, match=re.escape(message)) as run:
        run_names = dict(names)
        if "external_variables" in names:
            provider = Served()
            provider.names = tuple(names["external_variables"])
            run_names["external_variables"] = provider
        nc_to_dataframe("X1\n", **run_names)
    assert str(mapped.value) in str(run.value)


@pytest.mark.parametrize(
    "line, kind, word",
    [
        ("ACC[X]=50", "axis_setting", ("ACC[X]=50", "ACC", "X", "50")),
        ("fgref[A]=57.296", "axis_setting", ("fgref[A]=57.296", "fgref", "A", "57.296")),
        ("ACCLIMA[X]=50", "assignment", ("ACCLIMA[X]=50", "ACCLIMA", "X", "50")),
        ("X10.5Y20.5", "unseparated_words", ("X10.5Y20.5", None, None, "X10.5Y20.5")),
        ("N10G55", "unseparated_words", ("N10G55", None, None, "N10G55")),
        ("X1Y2", "unseparated_words", ("X1Y2", None, None, "X1Y2")),
        ("G1X3", "unseparated_words", ("G1X3", None, None, "G1X3")),
        ("M3S1000", "unseparated_words", ("M3S1000", None, None, "M3S1000")),
        ("T1D1", "unseparated_words", ("T1D1", None, None, "T1D1")),
        ("X1 Y2Z3", "unseparated_words", ("Y2Z3", None, None, "Y2Z3")),
        ("X1Y2 P2", "unseparated_words", ("X1Y2 P2", None, None, "X1Y2 P2")),
        ("WHEN $AA_IM[X]>5 DO M8", "synchronized_action", ("WHEN $AA_IM[X]>5 DO M8", "WHEN", None, "$AA_IM[X]>5 DO M8")),
        ("IDS = 12 DO M8", "synchronized_action", ("IDS = 12 DO M8", "DO", "12", "M8")),
    ],
)
def test_the_words_of_the_merged_rules_have_their_kinds(line, kind, word):
    smap = nc_source_map(line)
    assert words_as_text(line, smap)[-1] == (kind, *word)
    coverage_holds(line, smap)


def test_words_written_together_are_a_call_when_a_subprogram_has_that_name():
    line = "N10G55"
    assert words_as_text(line, nc_source_map(line))[-1][0] == "unseparated_words"
    supplied = nc_source_map(line, subprograms={"N10G55": "M17\n"})
    assert words_as_text(line, supplied)[0] == ("call", "N10G55", "N10G55", None, None)
    assert supplied.blocks["diagnostic"].to_list()[0] is None
    # A word that is no name and no run of words keeps the kind of a call.
    assert words_as_text("Q7", nc_source_map("Q7"))[-1][0] == "call"


def test_a_synchronized_action_follows_the_words_of_its_block():
    program = "ID=1 G1 X2 DO M8 ; note\nR1=0\nWHILE R1<1\nR1=R1+1\nENDWHILE DO M3\n"
    smap = nc_source_map(program)
    kinds = [word[0] for word in words_as_text(program, smap)]
    assert kinds[:5] == ["assignment", "g_command", "address", "synchronized_action", "comment"]
    assert kinds[-2:] == ["control", "synchronized_action"]
    diagnostics = smap.blocks["diagnostic"].to_list()
    assert diagnostics[0].startswith("A synchronized action") and diagnostics[4].startswith("A synchronized action")
    # Alone in its block the action is skipped, so the map has nothing to report.
    assert nc_source_map("N10 AA: ID=1 DO M8 ; note").blocks["diagnostic"].to_list() == [None]
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(program.split("\n", 1)[1])
    assert excinfo.value.line == 4
    assert diagnostics[4] in " ".join(str(excinfo.value).split())
    coverage_holds(program, smap)


def test_a_proc_header_with_parameters_is_refused_in_the_main_program_only():
    smap = nc_source_map("FOO(1)\n", subprograms={"FOO": "PROC FOO(REAL A)\nM17\n"})
    assert smap.blocks["diagnostic"].to_list() == [None, None, None]
    assert nc_source_map("PROC MAIN\nX1\n").blocks["diagnostic"].to_list() == [None, None]


def test_unparsed_lines_keep_their_range_and_the_map_goes_on():
    program = "X1\nG1 X10 Y=\nX1 ELSE\nX2\n"
    blocks = nc_source_map(program).blocks
    assert blocks["kind"].cast(pl.String).to_list() == ["statement", "unparsed", "unparsed", "statement"]
    assert "expected" in blocks["diagnostic"][1]
    assert "ELSE must start its own block" in blocks["diagnostic"][2]
    coverage_holds(program, nc_source_map(program))


def test_skip_blocks_are_mapped_and_refused_by_the_interpreter():
    program = "G1 X0 F100\n/1 N20 X5\n/ X6\n/\n/9 ; note\n"
    smap = nc_source_map(program)
    assert words_as_text(program, smap)[3] == ("skip", "/1", "/", None, "1")
    assert smap.blocks["kind"].cast(pl.String).to_list() == ["statement"] * 5
    for diagnostic in smap.blocks["diagnostic"].to_list()[1:]:
        assert diagnostic.startswith("The block skip marker '/")
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(program)
    assert excinfo.value.line == 2
    assert excinfo.value.kind == "unsupported_statement"
    assert "skip marker" in str(excinfo.value)


def test_a_skip_block_with_a_second_error_shows_that_error():
    for line in ("/N10 G1 X1 (bad", "/10 X1"):
        block = nc_source_map(line).blocks.row(0, named=True)
        assert block["kind"] == "unparsed"
        assert block["diagnostic"].startswith("expected")
        with pytest.raises(NcError) as excinfo:
            nc_to_dataframe(line)
        assert excinfo.value.kind == "parse_context"
        assert "skip marker" not in str(excinfo.value)


def test_a_skip_block_that_never_runs_does_not_stop_the_program():
    df, _ = nc_to_dataframe("G1 X0 F100\nGOTOF END\n/ X5\nEND: X1\n")
    assert df["X"].to_list() == [0.0, 1.0]


def test_strings_in_conditions_cases_and_returns_are_words():
    program = 'IF S1=="M30" GOTOF EE\nWHILE S1<>"G1 X5"\nENDWHILE\nCASE (S1=="a") OF 1 GOTOF EE DEFAULT GOTOF EE\nEE: RET("x", 1)\n'
    texts = words_as_text(program)
    strings = [(whole, value) for kind, whole, _, _, value in texts if kind == "string"]
    assert strings == [('"M30"', "M30"), ('"G1 X5"', "G1 X5"), ('"a"', "a"), ('"x"', "x")]
    # No word inside a string is an NC word.
    assert [kind for kind, whole, *_ in texts if whole in ("M30", "G1", "X5")] == []


def test_repeat_counts_and_call_paths_are_child_words():
    program = 'PCALL /_N_WKS_DIR/FOO(1) P=2\nFOO P3\n'
    smap = nc_source_map(program)
    assert words_as_text(program, smap) == [
        ("call", "PCALL /_N_WKS_DIR/FOO(1) P=2", "FOO", None, "(1)"),
        ("path", "/_N_WKS_DIR/", None, None, "/_N_WKS_DIR/"),
        ("repetitions", "P=2", "P", None, "2"),
        ("call", "FOO P3", "FOO", None, None),
        ("repetitions", "P3", "P", None, "3"),
    ]
    assert smap.words["parent"].to_list() == [None, 0, 0, None, 0]


def test_every_byte_of_a_parsed_line_is_in_a_top_level_word():
    program = "\n".join(REFUSED_AS_WRITTEN + list(FIXTURES["structures"].split("\n")) + ['T="A B" D1', "FOO(1, 2) P2"])
    source = program.encode()
    smap = nc_source_map(program)
    top = smap.words.filter(pl.col("parent").is_null())
    for block in smap.blocks.filter(~pl.col("kind").is_in(["unparsed", "blank"])).iter_rows(named=True):
        covered = bytearray(block["end"] - block["start"])
        for word in top.filter(pl.col("block_id") == block["block_id"]).iter_rows(named=True):
            for offset in range(word["start"], word["end"]):
                assert not covered[offset - block["start"]]
                covered[offset - block["start"]] = 1
        outside = bytes(b for b, c in zip(source[block["start"] : block["end"]], covered, strict=True) if not c)
        assert outside.strip(b" \t") == b""


def test_lines_that_never_run_are_mapped():
    program = "G1 X0 F100\nGOTOF END\nMSG(\"never\")\nX99\nEND:\nM30\n"
    kinds = nc_source_map(program).words.filter(pl.col("block_id").is_in([2, 3]))["kind"]
    assert kinds.cast(pl.String).to_list() == ["call", "string", "address"]


def test_words_in_and_block_at():
    program = "N10 G1 X1 F100\nJERKLIM[RA1]=100 + 50\nX2\n"
    source = program.encode()
    smap = nc_source_map(program)
    inside = source.index(b"100 +")
    assert smap.words_in(inside, inside + 1)["address"].to_list() == ["JERKLIM"]
    assert smap.words_in(0, len(source))["address"].to_list() == ["N", "G", "X", "F", "JERKLIM", "X"]
    assert smap.words_in(source.index(b"X1"), source.index(b"X1"))["address"].to_list() == ["X"]
    assert smap.words_in(source.index(b" F100"), source.index(b" F100") + 1).is_empty()
    assert smap.block_at(source.index(b"\nJERK"))["line"] == 1
    assert smap.block_at(source.index(b"JERK"))["line"] == 2
    assert smap.block_at(len(source))["line"] == 3
    assert smap.block_at(len(source) + 1) is None


def test_lines_maps_a_region_with_the_full_ids():
    program = "".join(f"N{i} X{i}\n" for i in range(1, 101))
    full = nc_source_map(program)
    part = nc_source_map(program, lines=(40, 42))
    assert part.blocks["line"].to_list() == [40, 41, 42]
    expected = full.blocks.filter(pl.col("line").is_between(40, 42))
    assert part.blocks.equals(expected)
    assert part.words.equals(full.words.filter(pl.col("block_id").is_in(expected["block_id"].to_list())))


def test_iter_batches_covers_everything_once():
    program = "".join(f"N{i} X{i} ; c\n" for i in range(1, 251))
    smap = nc_source_map(program)
    batches = list(smap.iter_batches(batch_size=64))
    assert len(batches) == 4
    assert pl.concat([b for b, _ in batches]).equals(smap.blocks)
    assert pl.concat([w for _, w in batches]).equals(smap.words)


def test_path_and_file_like_input(tmp_path):
    program = FIXTURES["bom_crlf"]
    path = tmp_path / "program.mpf"
    path.write_bytes(program.encode())
    expected = nc_source_map(program)
    for given in (path, io.StringIO(program)):
        got = nc_source_map(given)
        assert got.blocks.equals(expected.blocks)
        assert got.words.equals(expected.words)


def test_subprograms_are_mapped_after_the_main_program_by_name():
    subprograms = {"zeta": "PROC ZETA\nX1\nM17\n", "Alpha": "PROC ALPHA\nM17"}
    blocks = nc_source_map("X1\nALPHA\nZETA\n", subprograms=subprograms).blocks
    assert blocks.select("block_id", "source", "line").rows() == [
        (0, "", 1),
        (1, "", 2),
        (2, "", 3),
        (3, "Alpha", 1),
        (4, "Alpha", 2),
        (5, "zeta", 1),
        (6, "zeta", 2),
        (7, "zeta", 3),
    ]
    with pytest.raises(ValueError, match="more than one entry"):
        nc_source_map("X1", subprograms={"move": "M17", "MOVE": "M17"})


def joined_rows(program: str, subprograms: dict | None = None) -> pl.DataFrame:
    frames = list(nc_to_batches(program, subprograms=subprograms, include_block_ids=True, include_line_numbers=True))
    rows = pl.concat(frames, how="diagonal")
    blocks = nc_source_map(program, subprograms=subprograms).blocks
    return rows.join(blocks.select("block_id", "source", "line"), on="block_id", how="left", maintain_order="left")


def test_block_ids_join_main_program_rows():
    rows = joined_rows("N10 G1 X1 F100\nR1=0\nWHILE R1<2\nX=R1\nR1=R1+1\nENDWHILE\nX9\n")
    assert rows["block_id"].dtype == pl.UInt32
    assert rows["source"].to_list() == [""] * rows.height
    assert rows["line"].cast(pl.Int64).to_list() == rows["line_no"].to_list()


def test_block_ids_join_subprogram_rows_to_their_own_lines():
    subprograms = {
        "outer": "PROC OUTER\nX10\nINNER\nX11\nM17\n",
        "Inner": "PROC INNER\nX20\nM17\n",
    }
    rows = joined_rows("G1 X0 F100\nOUTER\nINNER\nX1\n", subprograms)
    in_subprogram = rows.filter(pl.col("subprogram").is_not_null())
    assert in_subprogram.select("subprogram", "source", "line").rows() == [
        ("OUTER", "outer", 2),
        ("OUTER", "outer", 3),
        ("OUTER/INNER", "Inner", 2),
        ("OUTER/INNER", "Inner", 3),
        ("OUTER", "outer", 4),
        ("OUTER", "outer", 5),
        ("INNER", "Inner", 2),
        ("INNER", "Inner", 3),
    ]
    assert in_subprogram["line"].cast(pl.Int64).to_list() == in_subprogram["subprogram_line"].to_list()
    main = rows.filter(pl.col("subprogram").is_null())
    assert main["line"].cast(pl.Int64).to_list() == main["line_no"].to_list()


def test_block_ids_on_the_dataframe_and_off_by_default():
    df, _ = nc_to_dataframe("G1 X1 F100\nX2\n", include_block_ids=True)
    assert df["block_id"].to_list() == [0, 1]
    df, _ = nc_to_dataframe("G1 X1 F100\nX2\n")
    assert "block_id" not in df.columns


def test_every_kind_has_its_name():
    """Rust sends kinds as codes; each code must come back as the kind of its word."""
    program = (
        "/1 N10 LBL: G1 X1 F=R1*2 M30 CALLED ; c\n"
        'MSG("s")\n'
        "ATRANS X1\n"
        "DEF REAL A=1, B\n"
        "IF R1>1 GOTOF LBL\n"
        "PROC P\n"
        "\n"
        "WHILE R1<1\n"
        "; only\n"
        "X1 ELSE\n"
    )
    smap = nc_source_map(program)
    texts = [(kind, whole) for kind, whole, *_ in words_as_text(program, smap)]
    assert texts == [
        ("skip", "/1"),
        ("block_number", "N10"),
        ("label", "LBL:"),
        ("g_command", "G1"),
        ("address", "X1"),
        ("assignment", "F=R1*2"),
        ("m_code", "M30"),
        ("call", "CALLED"),
        ("comment", "; c"),
        ("call", 'MSG("s")'),
        ("string", '"s"'),
        ("frame", "ATRANS X1"),
        ("address", "X1"),
        ("definition", "DEF REAL A=1, B"),
        ("assignment", "A=1"),
        ("declaration", "B"),
        ("control", "IF R1>1 GOTOF LBL"),
        ("jump", "GOTOF LBL"),
        ("jump_target", "LBL"),
        ("definition", "PROC P"),
        ("control", "WHILE R1<1"),
        ("comment", "; only"),
    ]
    assert smap.blocks["kind"].cast(pl.String).to_list() == [
        "statement",
        "statement",
        "statement",
        "definition",
        "statement",
        "proc",
        "blank",
        "structure",
        "comment",
        "unparsed",
    ]


def test_a_byte_order_mark_counts_only_at_the_start():
    """A mark that is not first is text of its line, so the ids after it stay those of the run."""
    subprograms = {"SUB": "\ufeffX1\nM17\n"}
    smap = nc_source_map("G0 X1\n\ufeff", subprograms=subprograms)
    assert smap.blocks.select("block_id", "source", "line", "start", "end").rows() == [
        (0, "", 1, 0, 5),
        (1, "", 2, 6, 9),
        (2, "SUB", 1, 3, 5),
        (3, "SUB", 2, 6, 9),
    ]
    assert smap.blocks["kind"].cast(pl.String).to_list() == ["statement", "unparsed", "statement", "statement"]
    rows = joined_rows("G0 X1\nSUB\n\n", subprograms)
    assert rows.select("source", "line").rows() == [("", 1), ("", 2), ("SUB", 1), ("SUB", 2)]


def test_kind_names_come_from_the_extension():
    import nc_gcode_interpreter._internal as internal

    smap = nc_source_map("X1")
    assert smap.blocks["kind"].dtype == pl.Enum(internal.SOURCE_MAP_BLOCK_KINDS)
    assert smap.words["kind"].dtype == pl.Enum(internal.SOURCE_MAP_WORD_KINDS)
    assert internal.SOURCE_MAP_BLOCK_KINDS[-1] == "unparsed"


def test_an_empty_program_has_empty_tables_with_the_schema():
    smap = nc_source_map("")
    assert smap.blocks.is_empty() and smap.words.is_empty()
    assert smap.blocks.schema == nc_source_map("X1").blocks.schema
    assert smap.words.schema == nc_source_map("X1").words.schema
    assert list(smap.iter_batches()) == []
    assert smap.block_at(0) is None
    assert smap.words_in(0, 10).is_empty()


def large_program(lines: int) -> str:
    return "".join(f"N{i} G1 X{i} Y=R1 ; c\n" if i % 7 else f'MSG("line {i}")\n' for i in range(1, lines + 1))


def test_iter_batches_maps_on_demand_and_equals_the_full_map():
    program = large_program(20_000)
    subprograms = {"SUB": "PROC SUB\nX1\nM17\n"}
    smap = nc_source_map(program, subprograms=subprograms)
    batches = list(smap.iter_batches(batch_size=9_000))
    # Iterating does not build the full tables.
    assert smap._tables is None
    assert [blocks.height for blocks, _ in batches] == [9_000, 9_000, 2_003]
    assert pl.concat([blocks for blocks, _ in batches]).equals(smap.blocks)
    assert pl.concat([words for _, words in batches]).equals(smap.words)
    for blocks, words in batches:
        ids = blocks["block_id"]
        assert words["block_id"].is_between(ids[0], ids[-1]).all()
    with pytest.raises(ValueError, match="at least 1"):
        next(smap.iter_batches(batch_size=0))


def test_a_map_of_many_chunks_equals_the_maps_of_its_regions():
    """The full map is built in chunks in parallel; ``lines=`` maps a region in sequence."""
    program = large_program(70_000)
    smap = nc_source_map(program, subprograms={"SUB": "X1\nM17\n"})
    assert smap.blocks.n_chunks() > 1
    assert smap.blocks["block_id"].to_list() == list(range(70_002))
    for first, last in [(1, 3), (65_530, 65_545), (69_990, 70_000)]:
        region = nc_source_map(program, subprograms={"SUB": "X1\nM17\n"}, lines=(first, last))
        ids = list(range(first - 1, last))
        assert region.blocks.equals(smap.blocks.filter(pl.col("block_id").is_in(ids)))
        assert region.words.equals(smap.words.filter(pl.col("block_id").is_in(ids)))


def test_lookups_search_within_their_source():
    program = large_program(70_000)
    sub = "N1 X1\nJERKLIM[RA1]=100\nM17\n"
    smap = nc_source_map(program, subprograms={"SUB": sub})
    blocks = smap.blocks
    for row in (0, 1, 65_535, 65_536, 69_999):
        block = blocks.row(row, named=True)
        assert smap.block_at(block["start"]) == block
        assert smap.block_at(block["next"] - 1) == block
        inside = smap.words_in(block["start"], block["end"])
        assert inside.equals(smap.words.filter(pl.col("block_id") == block["block_id"]))
    # A range over a chunk boundary gives the words of both sides.
    before, after = blocks.row(65_535, named=True), blocks.row(65_536, named=True)
    across = smap.words_in(before["start"], after["end"])
    assert across["block_id"].unique().sort().to_list() == [65_535, 65_536]
    assert smap.block_at(len(program.encode()))["block_id"] == 69_999
    # The same offsets in the subprogram are its own blocks.
    assert smap.block_at(0, source="SUB")["block_id"] == 70_000
    assert smap.block_at(sub.index("JERK"), source="SUB")["line"] == 2
    assert smap.words_in(0, len(sub), source="SUB")["address"].to_list() == ["N", "X", "JERKLIM", "M"]
    assert smap.words_in(sub.index("100"), sub.index("100"), source="SUB")["address"].to_list() == ["JERKLIM"]
    assert smap.block_at(len(sub), source="SUB")["line"] == 3
    # Names match as calls do, without regard to case.
    assert smap.block_at(0, source="sub")["block_id"] == 70_000
    assert smap.words_in(0, len(sub), source="Sub")["address"].to_list() == ["N", "X", "JERKLIM", "M"]
    with pytest.raises(KeyError, match="OTHER"):
        smap.block_at(0, source="OTHER")
    with pytest.raises(KeyError, match="OTHER"):
        smap.words_in(0, 10, source="OTHER")


@pytest.mark.parametrize("ending", ["", "\n", "\r\n"])
def test_the_caret_after_the_last_character_is_on_the_last_block(ending):
    for source in ("", "SUB"):
        text = "N10 G1\nX1" + ending
        smap = nc_source_map(text if source == "" else "M30\n", subprograms={"SUB": text})
        end = len(text)
        assert smap.block_at(end, source)["line"] == 2
        assert smap.block_at(end + 1, source) is None
        expected = ["X"] if ending == "" else []
        assert smap.words_in(end, end, source)["address"].to_list() == expected
    assert nc_source_map("").block_at(0) is None
    partial = nc_source_map("X1\nX2\nX3", lines=(1, 2))
    assert partial.block_at(8) is None


def test_a_subprogram_needs_a_name():
    with pytest.raises(ValueError, match="an entry with an empty name"):
        nc_source_map("X1\n", subprograms={"": "M17\n"})
    with pytest.raises(ValueError, match="an entry with an empty name"):
        nc_to_dataframe("X1\n", subprograms={"": "M17\n"})


@pytest.mark.parametrize("public", [True, False])
def test_a_batch_iterator_serves_one_thread_at_a_time(public):
    import threading
    import time

    program = "".join(f"N{i} G1 X{i} Y{i} F100 ; c\n" for i in range(200_000))
    smap = nc_source_map(program)
    # The public generator refuses a second thread itself; the cursor under it has its own guard.
    iterator = smap.iter_batches(2_000) if public else smap._source.batches(2_000)
    busy, wording = (ValueError, "already executing") if public else (RuntimeError, "borrowed")
    blocks, errors = [], []

    def consume():
        while True:
            try:
                batch = next(iterator)
            except StopIteration:
                return
            except busy as error:
                # Another thread is mapping: the iterator is exclusive.
                errors.append(error)
                time.sleep(0.001)
                continue
            if public:
                blocks.append(batch[0].height)
            else:
                blocks.append(sum(pl.DataFrame(b).height for b, _ in batch))

    threads = [threading.Thread(target=consume, daemon=True) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads), "the iterator deadlocked"
    assert sum(blocks) == 200_000
    assert all(wording in str(error) for error in errors)
