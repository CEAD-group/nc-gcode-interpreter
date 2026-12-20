"""Source map: byte ranges of every block and word, from a parse without execution (#163)."""

import io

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


def test_blocks_without_spaces_are_unparsed_with_the_interpreter_error():
    blocks = nc_source_map(FIXTURES["no_spaces"]).blocks
    assert blocks["kind"].cast(pl.String).to_list() == ["statement", "unparsed", "unparsed", "statement"]
    diagnostic = blocks["diagnostic"][1]
    assert "The word 'N10G55' is not supported" in diagnostic
    with pytest.raises(NcError, match="The word 'N10G55' is not supported"):
        nc_to_dataframe(FIXTURES["no_spaces"])


def test_unparsed_lines_keep_their_range_and_the_map_goes_on():
    program = "X1\nG1 X10 Y=\nX1 ELSE\nX2\n"
    blocks = nc_source_map(program).blocks
    assert blocks["kind"].cast(pl.String).to_list() == ["statement", "unparsed", "unparsed", "statement"]
    assert "expected" in blocks["diagnostic"][1]
    assert "ELSE must start its own block" in blocks["diagnostic"][2]
    coverage_holds(program, nc_source_map(program))


def test_skip_blocks_are_mapped_and_refused_by_the_interpreter():
    program = "G1 X0 F100\n/1 N20 X5\n/ X6\n"
    smap = nc_source_map(program)
    assert words_as_text(program, smap)[3] == ("skip", "/1", "/", None, "1")
    assert smap.blocks["diagnostic"][1].startswith("a block skip marker")
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe(program)
    assert excinfo.value.line == 2
    assert "skip marker" in str(excinfo.value)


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
    assert smap.block_at(len(source)) is None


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
