import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, TypedDict

import polars as pl

from ._internal import (
    AXIS_SETTING_COMMANDS,
    SOURCE_MAP_BLOCK_KINDS,
    SOURCE_MAP_WORD_KINDS,
    NcError,
    SourceMapSource,
    __doc__,  # noqa: F401
)
from ._internal import nc_source_map as _nc_source_map
from ._internal import nc_to_batches as _nc_to_batches
from ._internal import nc_to_rows as _nc_to_rows


# Define TextFileLike Protocol
class TextFileLike(Protocol):
    def read(self) -> str: ...


__all__ = [
    "G_GROUP_DTYPES",
    "NcError",
    "SourceMap",
    "dataframe_to_nc",
    "nc_source_map",
    "nc_to_batches",
    "nc_to_dataframe",
    "nc_to_rows",
    "sanitize_dataframe",
]

# Batch size nc_to_dataframe uses internally when draining the batch stream it
# concatenates. A 1.1 GB / 22M-row sweep put the optimum at 250k-1M (~33 s, a
# flat minimum); it degrades outside that - 100k pays per-batch overhead, and
# batches >=2M starve the pipeline (the worker blocks building a huge batch
# before the consumer sees one) and add first-output latency. 500k measured
# best and matches the nc_to_batches default, so both paths share one size.
_COLLECT_BATCH_SIZE = 500_000


def _normalize_input(input: "TextFileLike | str | os.PathLike") -> tuple[str, bool]:
    """Normalize the ``input`` argument into ``(text_or_path, is_path)``.

    Backwards compatible with the historical contract: a ``str`` is the
    program text and a file-like object is read in Python. A ``pathlib.Path``
    (or any :class:`os.PathLike`) is passed to Rust as a *path* so the file is
    read there once, avoiding a Python-side read and the str->String copy over
    the PyO3 boundary for large programs.
    """
    if input is None:
        raise ValueError("input cannot be None")
    if isinstance(input, str):
        return input, False
    if isinstance(input, os.PathLike):
        return os.fspath(input), True
    return input.read(), False


class ExternalVariables(Protocol):
    """Answers the variables an NC program reads from the machine.

    The interpreter knows no machine. Every read or write of a name listed in
    ``names`` (``$A_IN``, ``$A_DBB``, ``$AA_IW``, a user variable the PLC
    changes, ...) is passed to this object and not stored by the interpreter.
    ``indices`` holds the array indices as ints, or the axis name where an
    axis is used as index (``$AA_IW[X]`` gives ``("X",)``).

    ``read`` returns a ``str`` for a variable that holds a string. Where the
    program compares it with a string it must. A frame assignment (``$P_UIFR[1] = CTRANS(X, 10) :
    CROT(Z, 90)``) reaches ``write`` as ``[("CTRANS", ("X", 10.0)), ("CROT",
    ("Z", 90.0))]``.

    With :func:`nc_to_batches` the calls happen on the consuming thread, from
    inside ``next()``, after every row that precedes the access was yielded.
    """

    names: Sequence[str]

    def read(self, name: str, indices: tuple[int | str, ...]) -> float | str: ...

    def write(
        self,
        name: str,
        indices: tuple[int | str, ...],
        value: "float | list[tuple[str, tuple[float | str, ...]]]",
    ) -> None: ...


def _definition_texts(
    definitions: "Sequence[str | os.PathLike | TextFileLike] | None",
) -> list[str] | None:
    """Read each definition file: a str is the file's text, a path is read."""
    if definitions is None:
        return None
    if isinstance(definitions, (str, os.PathLike)):
        raise TypeError(
            "definitions must be a list of definition files, one entry per file"
        )
    texts = []
    for item in definitions:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, os.PathLike):
            # UTF-8 like the program path, which Rust reads; not the locale encoding.
            texts.append(Path(item).read_text(encoding="utf-8"))
        else:
            texts.append(item.read())
    return texts


def _names(names: "Iterable[str] | None", parameter: str) -> list[str] | None:
    """A list of names; a single str would be read as its letters."""
    if names is None:
        return None
    if isinstance(names, str):
        raise TypeError(f"{parameter} must be a list of names, not a single string")
    return list(names)


_FRAME_COLUMNS = frozenset(
    [f"frame_r{row}{column}" for row in (1, 2, 3) for column in (1, 2, 3)] + ["frame_tx", "frame_ty", "frame_tz"]
)


def _subprogram_texts(subprograms: "Mapping[str, str] | None") -> dict[str, str] | None:
    return None if subprograms is None else dict(subprograms)


def nc_to_dataframe(
    input: "TextFileLike | str | os.PathLike",
    definitions: "Sequence[str | os.PathLike | TextFileLike] | None" = None,
    variables: "Mapping[str, float | int | bool | str] | None" = None,
    start: "Mapping[str, Any] | None" = None,
    axis_identifiers: list[str] | None = None,
    extra_axes: list[str] | None = None,
    iteration_limit: int = 10000,
    disable_forward_fill: bool = False,
    axis_index_map: dict[str, int] | None = None,
    allow_undefined_variables: bool = False,
    flatten_tolerance: float | None = None,
    include_line_numbers: bool = False,
    subprograms: "Mapping[str, str] | None" = None,
    external_variables: "ExternalVariables | None" = None,
    m_function_subprograms: "Mapping[int, str] | None" = None,
    required_subprograms: "Iterable[str] | None" = None,
    stop_on_setal: bool = False,
    include_frame: bool = False,
    work_offsets: dict[str, list[float]] | None = None,
    allow_undeclared_assignments: bool = True,
    comment_rows: bool = True,
    include_block_ids: bool = False,
) -> tuple[pl.DataFrame, dict]:
    """
    Parses Sinumerik-flavored NC G-code and converts it into a Polars DataFrame along with the final state.

    This function processes the provided G-code input, interprets it according to Sinumerik specifications,
    and outputs the movement commands and other relevant data in a structured DataFrame format. It also
    returns a dictionary representing the final state after code execution, which can be useful for further analysis or inspection.

    Parameters:
    -----------
    input: TextFileLike | str
        The G-code input as a string or a file-like object.
    definitions: list of str | PathLike | TextFileLike, optional
        Definition files (GUD/MGUD/UGUD .DEF), read in order before the program:
        a str is the file's text, a path or file-like object is read. Only DEF
        and REDEF statements, assignments to variables and comments are allowed;
        the ``%_N_..._DEF`` header and ``$PATH=`` line are skipped, and M17, M30
        or M2 ends the file. ``CHANDATA(1)`` is ignored; another channel is an
        error. ``TRAFOOF`` sets the start transformation to off, unless
        ``start`` gives one. M0 and M1 are ignored. Assigning to a name no definition declared is an error unless it
        is an R parameter or ``allow_undefined_variables`` is set. Anything
        else raises an ``NcError`` whose
        ``definition_file`` attribute is the index of the file in this list and
        whose ``line`` is the line within that file.
    variables: Mapping[str, float | int | bool | str] | None, optional
        Variable values applied after the definitions, checked against the
        declared type (2.5 into an INT, or a str into a REAL, is an error). A
        name must be defined by the definitions, unless it is an R parameter,
        a system variable (``$...``) or ``allow_undefined_variables`` is set.
    start: Mapping | None, optional
        The machine state at program start, in the shape of the returned state
        dict, so a returned state can be passed back. Keys: ``axes`` and
        ``translation`` (dict[str, float]), ``fine_translation`` (the part of
        ``translation`` set by ATRANS and G59, dict[str, float]), ``rotation``
        (3x3), ``axis_scale``
        (SCALE factor per non-geometry axis, dict[str, float]), ``symbol_table``
        (dict[str, float]), ``string_table`` (dict[str, str]), ``g_groups``
        (modal G group column to code, e.g. ``{"gg01_motion": "G1"}``),
        ``feed`` (float; pass the control's default feed SD42110
        ``$SC_DEFAULT_FEED`` here), ``tool`` (str or number, the ``T`` column)
        ``transformation`` (e.g. ``"TRAORI"``), ``fgroup`` (the FGROUP value,
        e.g. ``"X,A"``, or ``""`` for the machine-data default), ``fgref``
        (dict[str, float], reference radius per axis) and ``acc``, ``jerklim``
        and ``velolim`` (dict[str, float], percentage per axis). The G groups,
        feed, tool, transformation, FGROUP, FGREF, ACC, JERKLIM and VELOLIM
        fill the first output row where the program does not set them; positions and frame only seed the
        internal state. Its variables restore a snapshot: names no definition
        declared are created. A name in both ``variables`` and ``start`` is an
        error. Applied after ``variables``; a DEF in the main program
        re-initialises a variable, as before.
    axis_identifiers: list[str] | None, optional
        A list of axis identifiers to override the default axes (e.g., ['X', 'Y', 'Z']).
    extra_axes: list[str] | None, optional
        A list of extra axis identifiers to include in addition to the default ones (e.g., ['A', 'B', 'C']).
    iteration_limit: int, optional
        The maximum number of iterations to process, to prevent infinite loops in the G-code [default: 10000].
    disable_forward_fill: bool, optional
        If True, disables forward-filling of null values in axes columns in the resulting DataFrame.
    axis_index_map: dict[str, int] | None, optional
        A mapping from axis identifiers (e.g., 'E') to numeric indices (e.g., 4) for array assignments like FL[E]=10.
        This allows user-configurable mapping of axis names to indices. Example: {'E': 4, 'X': 0}.
    allow_undefined_variables: bool, optional
        If True, allows undefined variables to be used in expressions with a value of 0 [default: False].
    flatten_tolerance: float | None, optional
        When set, flatten curved motions (G2/G3 arcs and ASPLINE/BSPLINE/CSPLINE
        splines) into runs of G1 moves whose polyline stays within this maximum
        deviation (in path units, i.e. mm) of the true curve. The interpolation
        parameters (I/J/K/CR, PW/SD/PL) are consumed and do not appear in the
        output. Default None (curves pass through untouched).
    include_line_numbers: bool, optional
        If True, prepend a `line_no` (Int64) column giving the 1-based source
        line each output row came from - repeated under a loop, non-monotonic
        across a jump, matching the streaming `nc_to_rows`. Never
        forward-filled; `dataframe_to_nc` ignores it. Default False (column
        absent, output schema unchanged).
    work_offsets: dict, optional
        Map settable work offsets (G54-G57, G505-G599) to [X, Y, Z, rot X,
        rot Y, rot Z] in G500, in program length units and frame RPY degrees.
        Supplying a table resolves XYZ and frame columns in G500. G500 is
        identity and a non-zero G500 entry is refused; when the control's
        $P_UIFR[0] carries values, pass inv(T_G500) @ T_Gn for each offset.
        The translation is the sum of the coarse and fine parts (TR + FI);
        settable SCALE and MIRROR are not represented. A program that writes
        $P_UIFR does not change what the table selects. A selected offset
        missing from the table raises an error. The Boolean column
        ``xyz_in_g500`` records the XYZ coordinate system while
        ``gg08_work_offset`` continues to report the selected offset.
        ``nc_to_dataframe`` and ``nc_to_batches`` take the table;
        ``nc_to_rows`` and the command-line tools do not.
    include_frame: bool, optional
        If True, add the programmable frame (TRANS, ROT, SCALE, MIRROR and
        their additive forms) that is active on each row as twelve Float64
        columns: `frame_r11` to `frame_r33`, the linear part R row by row, and
        `frame_tx`, `frame_ty`, `frame_tz`, the translation t, in machine XYZ
        = R * local XYZ + t. R is the rotation with the scale and mirror
        factors folded in, so it is a pure rotation only while no SCALE or
        MIRROR is active. With ``work_offsets`` the columns hold the
        selected offset times the programmable frame, in G500.
        The values are written on the first row and on the first row after
        each change, and forward-filled like the axis columns; with
        `disable_forward_fill` the other rows are null. Programmed A/B/C
        values are not rotated by the interpreter, so a consumer can apply R
        to them. Default False (columns absent).
    allow_undeclared_assignments: bool, optional
        If False, a program that assigns a value to a name nothing declares
        (``EXL=-300`` for ``ELX=-300``, or an axis that is not configured)
        ends with an ``NcError`` of kind ``undeclared_name``, where the
        control raises alarm 12550. A name is declared when it is an axis, a
        variable defined with DEF or passed in ``variables`` or
        ``definitions``, an R parameter, a system variable (``$...``) or an
        NC address such as ``CTOL`` or ``OVR``. The run is interpreted to
        the end first, so the error's ``undeclared_names`` attribute lists
        every such name with its first use and its use counts. Default True:
        the value is stored as a new variable, as before.
    comment_rows: bool, optional
        If False, a line that holds only a comment gives no row, as a blank
        line does, also inside loops and subprograms. The rows are then those
        of the same program with every such line left empty, so inserting or
        removing one does not shift the other rows. A comment after other
        content (``X1 ; text``, ``N10 ; text``, ``LABEL: ; text``, or after a
        structure head such as ``WHILE ... ; text``) stays on its row.
        Default True: such a line gives a row with only ``comment`` set.
    include_block_ids: bool, optional
        If True, the frame gains a ``block_id`` (UInt32) column: the
        :func:`nc_source_map` id of the line each row came from, the line in
        the innermost subprogram for a row produced inside a call. Join it
        with :attr:`SourceMap.blocks` to find a row's source range. Default
        False.

    Returns:
    --------
    tuple[pl.DataFrame, dict]
        A tuple containing:
        - A Polars DataFrame representing the parsed G-code.
        - A nested dictionary representing the final state after execution.
          With ``work_offsets`` its translation and rotation are the
          programmable frame relative to the selected offset, as ``start``
          expects.

    Raises:
    -------
    ValueError
        If the input is None or invalid.

    Example:
    --------
    >>> df, state = nc_to_dataframe('G1 X10 Y20 Z30 F500')
    >>> print(df)
    shape: (1, 5)
    ┌─────────────┬──────┬──────┬──────┬───────┐
    │ gg01_motion ┆ X    ┆ Y    ┆ Z    ┆ F     │
    │ ---         ┆ ---  ┆ ---  ┆ ---  ┆ ---   │
    │ str         ┆ f64  ┆ f64  ┆ f64  ┆ f64   │
    ╞═════════════╪══════╪══════╪══════╪═══════╡
    │ G1          ┆ 10.0 ┆ 20.0 ┆ 30.0 ┆ 500.0 │
    └─────────────┴──────┴──────┴──────┴───────┘
    """
    program, input_is_path = _normalize_input(input)

    # The whole table is the concatenation of the batch stream: the interpreter
    # runs on a worker thread, building columnar Arrow batches (each handed over
    # zero-copy through the Arrow PyCapsule interface, no Python-list
    # materialization) that this thread wraps with pl.DataFrame and concatenates.
    # Streaming the batches keeps only one batch of intermediate rows alive at a
    # time - far less peak memory than collecting all rows up front - and
    # overlaps interpretation with DataFrame assembly.
    it = _nc_to_batches(
        program,
        _COLLECT_BATCH_SIZE,
        _definition_texts(definitions),
        None if variables is None else dict(variables),
        None if start is None else dict(start),
        axis_identifiers,
        extra_axes,
        iteration_limit,
        disable_forward_fill,
        axis_index_map,
        allow_undefined_variables,
        input_is_path,
        flatten_tolerance,
        include_line_numbers,
        False,
        _subprogram_texts(subprograms),
        external_variables,
        None if m_function_subprograms is None else dict(m_function_subprograms),
        _names(required_subprograms, "required_subprograms"),
        stop_on_setal,
        # No row is read before the run ends, so a provider call need not wait for one.
        defer_rows=True,
        include_frame=include_frame,
        work_offsets=work_offsets,
        allow_undeclared_assignments=allow_undeclared_assignments,
        comment_rows=comment_rows,
        include_block_ids=include_block_ids,
    )
    # pl.DataFrame wraps each Arrow record batch via __arrow_c_array__ (polars
    # >= 1.3), no pyarrow needed. Exhaust the iterator before reading .state.
    frames: list[pl.DataFrame] = [_batch_frame(batch, work_offsets is not None) for batch in it]
    state = it.state
    if not frames:
        # A program with no output rows (e.g. only variable assignments) yields
        # no batches; return an empty frame with the final state, as before.
        return pl.DataFrame(), state
    if len(frames) == 1:
        return frames[0], state
    # Later batches may introduce a column a header line did not (e.g. `M`
    # first appears mid-program): a diagonal concat unions them (absent -> null),
    # and the last batch's columns are the canonical order (the batch builder
    # applies canonical_order cumulatively, so the final batch has every column
    # in the same order the whole-table path produced).
    return pl.concat(frames, how="diagonal").select(frames[-1].columns), state


class _classproperty[T]:
    def __init__(self, fget: Callable[[Any], T]) -> None:
        self.fget = fget

    def __get__(self, instance: Any, owner: type[Any]) -> T:
        return self.fget(owner)


class _GGroupEntry(TypedDict):
    id: str
    nr: int
    description: str


class _GGroup(TypedDict):
    nr: int
    title: str
    effectiveness: str
    short_name: str
    entries: list[_GGroupEntry]


class GGroups:
    _g_groups: list[_GGroup] | None = None
    _g_group_short_names: set[str] | None = None
    _g_groups_by_short_name: dict[str, _GGroup] | None = None

    @_classproperty
    def g_groups(cls) -> list[_GGroup]:
        if cls._g_groups is None:
            cls._load_data()
        assert cls._g_groups is not None
        return cls._g_groups

    @classmethod
    def _load_data(cls) -> None:
        json_file = Path(__file__).parent / "ggroups.json"
        with open(json_file, encoding="utf-8") as file:
            g_groups = json.load(file)
            cls._g_groups = g_groups
            cls._g_group_short_names = {group["short_name"] for group in g_groups}
            cls._g_groups_by_short_name = {
                group["short_name"]: group for group in g_groups
            }

    @classmethod
    def is_g_group(cls, name: str) -> bool:
        if cls._g_group_short_names is None:
            cls._load_data()
        assert cls._g_group_short_names is not None
        return name in cls._g_group_short_names

    @classmethod
    def is_modal_g_group(cls, name: str) -> bool:
        if cls._g_groups_by_short_name is None:
            cls._load_data()
        assert cls._g_groups_by_short_name is not None
        return cls._g_groups_by_short_name[name]["effectiveness"] == "modal"


#: The dtype of every G-group column: a ``pl.Enum`` of the group's commands in
#: manual order, so frames from any batch or run share one schema. Use it to
#: build matching schemas or empty frames.
G_GROUP_DTYPES: dict[str, pl.Enum] = {
    group["short_name"]: pl.Enum([entry["id"] for entry in group["entries"]])
    for group in GGroups.g_groups
}


# Each group's categories as an Enum series; gathering by code builds the column.
_G_GROUP_CATEGORIES: dict[str, pl.Series] = {
    name: pl.Series(name, dtype.categories, dtype=dtype) for name, dtype in G_GROUP_DTYPES.items()
}


def _batch_frame(batch: Any, xyz_in_g500: bool) -> pl.DataFrame:
    """Wrap one Arrow batch from Rust, with every G-group column as its Enum.

    Rust sends each G-group column as UInt8 indices into the group's commands
    in manual order. Gathering from the Enum's categories turns them into the
    Enum, since polars 2 no longer casts integers to an Enum.
    """
    frame = pl.DataFrame(batch)
    columns: list[pl.Series | pl.Expr] = [_G_GROUP_CATEGORIES[name].gather(frame[name]) for name in frame.columns if name in _G_GROUP_CATEGORIES]
    if "block_id" in frame.columns:
        # The source map's id type, so the two join without a cast.
        columns.append(pl.col("block_id").cast(pl.UInt32))
    if xyz_in_g500:
        columns.append(pl.lit(True).alias("xyz_in_g500"))
    return frame.with_columns(columns) if columns else frame


def _axis_setting_rank(column: str) -> int | None:
    """Position of a per-axis setting column (``JERKLIM[X]``) by its command, None for any other column."""
    command, bracket, rest = column.partition("[")
    if bracket and rest.endswith("]") and command in AXIS_SETTING_COMMANDS:
        return AXIS_SETTING_COMMANDS.index(command)
    return None


def sanitize_dataframe(
    df: pl.DataFrame, disable_forward_fill: bool = False
) -> pl.DataFrame:
    """
    Cleans and preprocesses the DataFrame resulting from G-code interpretation.

    This function performs necessary sanitization steps on the DataFrame, such as handling null values,
    forward-filling axis positions if enabled, and preparing the DataFrame for further processing or conversion.

    Parameters:
    -----------
    df: pl.DataFrame
        The DataFrame to sanitize.
    disable_forward_fill: bool, optional
        If True, disables forward-filling of null values in axes columns.

    Returns:
    --------
    pl.DataFrame
        The sanitized DataFrame ready for analysis or conversion back to G-code.
    """
    # `line_no` (present only when interpreted with include_line_numbers=True)
    # is source-provenance metadata, not an emittable G-code word; drop it up
    # front so it is never cast/forward-filled or written back out by
    # dataframe_to_nc.
    if "line_no" in df.columns:
        df = df.drop("line_no")
    # The `frame_*` columns (include_frame=True) report the frame; they are not NC words.
    df = df.drop([name for name in df.columns if name in _FRAME_COLUMNS])

    modal = [g["short_name"] for g in GGroups.g_groups if g["effectiveness"] == "modal"]
    non_modal = [g["short_name"] for g in GGroups.g_groups if g["effectiveness"] != "modal"]
    known_axes = [
        "X", "Y", "Z", "A", "B", "C", "D", "E", "F", "S", "U", "V",
        "RA1", "RA2", "RA3", "RA4", "RA5", "RA6",
    ]
    string_columns = {*modal, *non_modal, "T", "non_returning_function_call", "comment"}
    # Block addresses: value columns, but never forward-filled. These are the
    # circular/helical interpolation parameters (I/J/K arc-centre offsets and
    # the CR radius form) and the spline programming addresses (PW/SD/PL).
    # Each value belongs only to the block that programs it, so it must not be
    # carried forward. Keep this list identical (and in the same order) to the
    # Rust BLOCK_ADDRESSES constant so both output layers agree on columns.
    block_addresses = ["I", "J", "K", "CR", "PW", "SD", "PL", "FB"]

    # Value columns: anything that is not a known string/list column.
    value_columns = [
        c for c in df.columns if c not in string_columns and c not in ("M", "N", "xyz_in_g500")
    ]
    # Per-axis setting columns follow the other value columns in the command order of the Rust table.
    setting_rank = {c: rank for c in value_columns if (rank := _axis_setting_rank(c)) is not None}

    # Cast to the canonical dtypes.
    casts = []
    if "N" in df.columns:
        casts.append(pl.col("N").cast(pl.Int64))
    casts += [
        pl.col(c).cast(G_GROUP_DTYPES.get(c, pl.String)) for c in df.columns if c in string_columns
    ]
    casts += [pl.col(c).cast(pl.Float64) for c in value_columns]
    if "M" in df.columns:
        casts.append(pl.col("M").cast(pl.List(pl.String)))
    df = df.with_columns(casts)

    # Canonical column order.
    order: list[str] = []
    for name in (
        "N",
        *modal,
        *non_modal,
        *known_axes,
        *sorted(
            c
            for c in value_columns
            if c not in known_axes and c not in block_addresses and c not in setting_rank
        ),
        *sorted(setting_rank, key=lambda c: (setting_rank[c], c)),
        *block_addresses,
        "xyz_in_g500",
        "T",
        "M",
        "non_returning_function_call",
        "comment",
    ):
        if name in df.columns and name not in order:
            order.append(name)
    df = df.select(order)

    # Forward-fill value columns and modal G-group columns.
    if not disable_forward_fill:
        fill = [
            c
            for c in df.columns
            if (c in value_columns and c not in block_addresses) or c == "N" or c in modal
        ]
        df = df.with_columns([pl.col(c).fill_null(strategy="forward") for c in fill])
    return df


def dataframe_to_nc(df: pl.DataFrame, file_path: str | Path):
    """
    Converts a Polars DataFrame back into NC G-code and writes it to a file.

    This function takes a DataFrame representing G-code commands (as produced by `nc_to_dataframe`)
    and reconstructs the G-code, writing the output to the specified file path.

    Parameters:
    -----------
    df: pl.DataFrame
        The DataFrame containing G-code data to be converted back into NC code.
    file_path: str or Path
        The file path where the generated G-code should be written.

    Notes:
    ------
    - Currently, this function is implemented in Python. Future versions may implement this in Rust for performance.
    - The function ensures that consecutive duplicate values are appropriately handled to generate clean G-code.

    Example:
    --------
    >>> import polars as pl
    >>> from nc_gcode_interpreter import dataframe_to_nc
    >>> df = pl.DataFrame({'X': [10, 20], 'Y': [0, 0], 'Z': [0, 0]})
    >>> dataframe_to_nc(df, 'output.MPF')
    """
    if "xyz_in_g500" in df.columns:
        if df["xyz_in_g500"].null_count() or not df["xyz_in_g500"].all():
            raise ValueError("Cannot export mixed XYZ coordinate systems")
        if "gg01_motion" in df.columns and not df["gg01_motion"].drop_nulls().is_in(["G0", "G1"]).all():
            raise ValueError("Flatten curved motions before exporting G500 coordinates")
        if {"A", "B", "C"} & set(df.columns):
            raise ValueError("G500 XYZ export requires orienting A/B/C in the output frame")
        df = df.drop("xyz_in_g500", "flattened", strict=False).with_columns(
            pl.lit("G500").alias("gg08_work_offset"), pl.lit("G90").alias("gg14_wp_measure_mode")
        )
    df = sanitize_dataframe(df)
    # Python prototype of df to nc conversion code
    float_cols = [col for col in df.columns if df[col].dtype == pl.Float64]
    int_cols = [col for col in df.columns if df[col].dtype == pl.Int64]
    g_group_cols = [col for col in df.columns if GGroups.is_g_group(col)]
    list_of_str_cols = [
        col for col in df.columns if df[col].dtype == pl.List(pl.String)
    ]
    string_axes_cols = [col for col in df.columns if col in ["T"]]

    # Replace consecutive duplicates with null values
    df = df.with_columns(
        [
            pl.when(pl.col(c) == pl.col(c).shift(1))
            .then(None)
            .otherwise(
                pl.lit(f"{c}{'=' if len(c) > 1 else ''}")
                + pl.col(c).round(3).cast(pl.String)
            )
            .alias(c)
            for c in float_cols
        ]
        + [
            pl.when(pl.col(c) == pl.col(c).shift(1))
            .then(None)
            .otherwise(
                pl.lit(f"{c}{'=' if len(c) > 1 else ''}") + pl.col(c).cast(pl.String)
            )
            .alias(c)
            for c in int_cols
        ]
        + [
            (pl.lit(f'{c}="') + pl.col(c) + pl.lit('"')).alias(c)
            for c in string_axes_cols
        ]
        + [
            pl.when(pl.col(c) == pl.col(c).shift(1))
            .then(None)
            .otherwise(pl.col(c))
            .alias(c)
            for c in g_group_cols
        ]
        + [pl.col(c).list.join(separator=" ").alias(c) for c in list_of_str_cols]
    )

    # Define the columns you want to include in the output
    columns_of_interest = df.columns
    df_line = df.with_columns(
        pl.concat_str(
            [pl.col(c) for c in columns_of_interest], ignore_nulls=True, separator=" "
        ).alias("line")
    ).select("line")
    df_line.write_csv(file_path, include_header=False, quote_style="never")


def nc_to_rows(
    input: "TextFileLike | str | os.PathLike",
    definitions: "Sequence[str | os.PathLike | TextFileLike] | None" = None,
    variables: "Mapping[str, float | int | bool | str] | None" = None,
    start: "Mapping[str, Any] | None" = None,
    axis_identifiers: list[str] | None = None,
    extra_axes: list[str] | None = None,
    iteration_limit: int = 10000,
    forward_fill: bool = True,
    include_variables: bool = False,
    axis_index_map: dict[str, int] | None = None,
    allow_undefined_variables: bool = False,
    flatten_tolerance: float | None = None,
    comment_rows: bool = True,
):
    """Interpret an NC program lazily, yielding one row at a time.

    Returns an iterator of ``(line_no, row)`` tuples: the 1-based source
    line the block came from (loops and jumps repeat / reorder line
    numbers), and a dict of column values typed like the batch DataFrame
    (``N``: int, ``M``: list[str], G-group/T/comment columns: str, axes and
    other value columns: float). Rows are forward-filled like
    :func:`nc_to_dataframe` unless ``forward_fill`` is False.

    With ``include_variables=True`` the iterator yields ``(line_no, row,
    variables)`` instead, where ``variables`` maps each variable the block
    assigned (``R1=R1+1``, ``DEF REAL Q=5``, FOR counters) to its new float
    value. Blocks that only assign variables — invisible in the batch
    DataFrame and in the default stream — are then also yielded, with an
    empty (never forward-filled) ``row``. Accumulating the ``variables``
    dicts with ``dict.update`` reconstructs the full variable state at any
    point of the stream.

    The interpreter runs on a background thread behind a bounded channel:
    rows arrive as they are produced, memory use is constant, and dropping
    the iterator aborts interpretation. Breaking out of a ``for`` loop over
    an anonymous iterator drops it; a stored iterator keeps the worker
    alive (parked on the bounded channel) until it is deleted or
    garbage-collected.

    Dropping the iterator is the **supported cancel contract**: the
    background thread's next attempted send hits the now-closed channel and
    returns internally via ``ParsingError::StreamClosed``, so it unwinds
    promptly instead of finishing the rest of the program. There is no
    separate ``.cancel()``/``.close()`` - drop is the whole mechanism.

    ``definitions``, ``variables``, ``start`` and ``comment_rows`` work as in
    :func:`nc_to_dataframe`.

    Errors raise ``ValueError`` from ``next()`` when reached. After the
    iterator is exhausted, its ``state`` attribute holds the final
    interpreter state (axes, symbol_table, translation, fine_translation,
    rotation, axis_scale, string_table, g_groups, feed, tool, transformation, fgroup, fgref,
    acc, jerklim, velolim).

    Example:
    --------
    >>> for line_no, row in nc_to_rows("G1 F500 X10\nX20 Y5"):
    ...     print(line_no, row["X"])
    1 10.0
    2 20.0
    >>> for line_no, row, variables in nc_to_rows("R1=5\nX=R1", include_variables=True):
    ...     print(line_no, row.get("X"), variables)
    1 None {'R1': 5.0}
    2 5.0 {}
    """
    program, input_is_path = _normalize_input(input)
    return _nc_to_rows(
        program,
        _definition_texts(definitions),
        None if variables is None else dict(variables),
        None if start is None else dict(start),
        axis_identifiers,
        extra_axes,
        iteration_limit,
        forward_fill,
        include_variables,
        axis_index_map,
        allow_undefined_variables,
        input_is_path,
        flatten_tolerance,
        comment_rows,
    )


class _BatchIterator:
    """Iterator of polars DataFrames returned by :func:`nc_to_batches`.

    Wraps the Rust batch iterator, which yields each batch as an Arrow record
    batch built column-wise in Rust and handed over the Arrow PyCapsule
    interface (``__arrow_c_array__``, exported directly with the minimal
    arrow-rs crates - no pyo3-arrow/pyo3-polars) - a zero-copy transfer with
    no Python list of primitives materialized. ``pl.DataFrame`` wraps that
    capsule directly (polars >= 1.3), so no ``pyarrow`` is involved. After
    exhaustion its ``state`` attribute holds the final interpreter state (axes,
    symbol_table, translation, fine_translation, rotation, axis_scale, string_table, g_groups, feed, tool,
    transformation, fgroup, fgref, acc, jerklim, velolim), like
    the iterator returned by :func:`nc_to_rows`.
    """

    def __init__(self, inner: Any, xyz_in_g500: bool) -> None:
        self._inner = inner
        self._xyz_in_g500 = xyz_in_g500

    def __iter__(self) -> "Iterator[pl.DataFrame]":
        return self

    def __next__(self) -> pl.DataFrame:
        return _batch_frame(next(self._inner), self._xyz_in_g500)

    @property
    def state(self) -> dict | None:
        return self._inner.state

    @property
    def variable_events(self) -> "pl.DataFrame | None":
        """Sparse variable-change events (``include_variables=True``).

        A :class:`polars.DataFrame` with columns ``row_idx`` (the output-row
        index the change is seen at), ``name_id`` (index into
        :attr:`variable_names`) and ``value``. ``None`` unless the iterator was
        created with ``include_variables=True``. Available once exhausted.
        Replaying the events in order (decoding ``name_id`` via
        :attr:`variable_names`) reconstructs the symbol table at any row, the
        batch-path twin of the per-row ``variables`` dict ``nc_to_rows`` yields.
        """
        batch = self._inner.variable_events
        return None if batch is None else pl.DataFrame(batch)

    @property
    def variable_names(self) -> list[str] | None:
        """Variable names ``variable_events.name_id`` indexes into.

        ``None`` unless ``include_variables=True``; available once exhausted.
        """
        return self._inner.variable_names

    @property
    def frame_events(self) -> "pl.DataFrame | None":
        """Sparse frame-change events (``include_frame_events=True``).

        A :class:`polars.DataFrame` with one row per change of the frame:
        ``row_idx`` (the output row the new frame first applies to, or the
        row count when no row follows), ``line_no`` (the main-program line of
        the statement, null for the frame the program starts in), ``kind`` and
        ``frame_r11`` to ``frame_tz`` (the frame after the change, the values
        the ``include_frame`` columns show from ``row_idx`` on). ``None``
        unless the iterator was created with ``include_frame_events=True``.
        Available once exhausted.
        """
        batch = self._inner.frame_events
        return None if batch is None else pl.DataFrame(batch)

    @property
    def undeclared_names(self) -> "pl.DataFrame | None":
        """Names assigned without a declaration (``include_undeclared_names=True``).

        A :class:`polars.DataFrame` with one row per name, in order of first
        use: ``name``, ``line_no`` and ``col_no`` of the first use (in the
        text it is written in, ``col_no`` null when the name is not found on
        the line), ``subprogram`` (null in the main program) and the use
        counts ``assignments``, ``indexed_assignments`` and ``reads``. The
        counts are executions, so a use inside a loop counts once per pass.
        ``None`` unless the iterator was created with
        ``include_undeclared_names=True``. Available once exhausted.
        """
        batch = self._inner.undeclared_names
        return None if batch is None else pl.DataFrame(batch)


def nc_to_batches(
    input: "TextFileLike | str | os.PathLike",
    batch_size: int = 500_000,
    definitions: "Sequence[str | os.PathLike | TextFileLike] | None" = None,
    variables: "Mapping[str, float | int | bool | str] | None" = None,
    start: "Mapping[str, Any] | None" = None,
    axis_identifiers: list[str] | None = None,
    extra_axes: list[str] | None = None,
    iteration_limit: int = 10000,
    disable_forward_fill: bool = False,
    axis_index_map: dict[str, int] | None = None,
    allow_undefined_variables: bool = False,
    flatten_tolerance: float | None = None,
    include_line_numbers: bool = False,
    include_variables: bool = False,
    subprograms: "Mapping[str, str] | None" = None,
    external_variables: "ExternalVariables | None" = None,
    m_function_subprograms: "Mapping[int, str] | None" = None,
    required_subprograms: "Iterable[str] | None" = None,
    stop_on_setal: bool = False,
    include_frame: bool = False,
    work_offsets: dict[str, list[float]] | None = None,
    include_frame_events: bool = False,
    include_undeclared_names: bool = False,
    allow_undeclared_assignments: bool = True,
    comment_rows: bool = True,
    include_block_ids: bool = False,
) -> _BatchIterator:
    """Interpret an NC program into a stream of columnar polars DataFrames.

    Yields one :class:`polars.DataFrame` per batch of at most ``batch_size``
    output rows. Each batch is built column-wise in Rust (the same machinery
    :func:`nc_to_dataframe` uses), so memory stays bounded by the batch size
    rather than materializing the whole program at once - the way to process a
    program too large to fit in one DataFrame.

    Forward-filling (axes, value columns and modal G-groups) carries across
    batch boundaries, and the canonical column set grows as new columns appear,
    so concatenating the batches reconstructs :func:`nc_to_dataframe` exactly.
    When every column already appears in the first batch (the usual case) the
    batches share one schema and ``pl.concat`` suffices; otherwise concatenate
    with ``how="diagonal"`` and select the final column order.

    The returned iterator exposes a ``state`` attribute holding the final
    interpreter state once it is exhausted, like :func:`nc_to_rows`. With
    ``work_offsets`` its translation and rotation are the programmable frame
    relative to the selected offset, while the ``frame_*`` columns hold the
    offset times the programmable frame.
    ``definitions``, ``variables``, ``start`` and ``comment_rows`` work as in
    :func:`nc_to_dataframe`.

    Like :func:`nc_to_rows`, this runs on a background thread behind a
    bounded channel, and dropping the iterator is the supported way to
    cancel: the next attempted send hits the closed channel and returns
    internally via ``ParsingError::StreamClosed``, unwinding the thread
    promptly instead of finishing the rest of the program.

    With ``include_line_numbers=True`` every batch gains a leading ``line_no``
    (Int64) column: the 1-based source line each row came from (repeated under
    a loop, non-monotonic across a jump), never forward-filled. Default False
    leaves the schema unchanged.

    With ``include_variables=True`` the iterator additionally exposes
    ``variable_events`` (a sparse :class:`polars.DataFrame` of ``row_idx`` /
    ``name_id`` / ``value``) and ``variable_names`` once exhausted — the
    batch-path equivalent of the per-row ``variables`` dict :func:`nc_to_rows`
    yields; replaying the events reconstructs the symbol table at any row.

    With ``include_frame_events=True`` the iterator exposes ``frame_events``
    once exhausted: one row per change of the frame, without the dense
    ``frame_*`` columns of ``include_frame``. ``row_idx`` is the output row the
    new frame first applies to (the row of the changing block when it has one,
    else the next row, or the row count when none follows), ``line_no`` the
    main-program line of the statement (the call line for a statement inside
    a subprogram), and ``frame_r11`` to ``frame_tz`` the frame after it, as
    ``include_frame`` defines them. ``kind`` is the frame instruction
    (``TRANS``, ``ATRANS``, ``ROT``, ``AROT``, ``ROTS``, ``AROTS``, ``CROTS``,
    ``SCALE``, ``ASCALE``, ``MIRROR``, ``AMIRROR``, ``G58``, ``G59``), ``work_offset`` for a
    G5xx selection from ``work_offsets``, ``suppress`` and ``restore`` around
    a G53, G153 or SUPA block (only with ``work_offsets``), or ``start`` for
    the frame the program starts in. The first event is at row 0: ``start``,
    or the statement of the first block when that changes the frame. A
    statement that leaves the frame as it was gives no event. The last event
    with ``row_idx <= k`` holds the frame of output row ``k``.

    With ``include_block_ids=True`` every batch gains a ``block_id`` (UInt32)
    column after ``line_no``: the :func:`nc_source_map` id of the line each
    row came from, the line in the innermost subprogram for a row produced
    inside a call. Pass the same ``subprograms`` to both functions.

    With ``include_undeclared_names=True`` the iterator exposes
    ``undeclared_names`` once exhausted: one row per name the program assigns
    without a declaration (see ``allow_undeclared_assignments`` of
    :func:`nc_to_dataframe` for what declares a name), with its first use and
    its use counts. The rows are what they are without the option. With
    ``allow_undeclared_assignments=False`` the same summary is raised as an
    ``NcError`` of kind ``undeclared_name`` after the last batch.

    Example:
    --------
    >>> batches = nc_to_batches("G1 F500 X10\\nX20 Y5", batch_size=1)
    >>> frames = list(batches)
    >>> pl.concat(frames, how="diagonal").height
    2
    """
    program, input_is_path = _normalize_input(input)
    inner = _nc_to_batches(
        program,
        batch_size,
        _definition_texts(definitions),
        None if variables is None else dict(variables),
        None if start is None else dict(start),
        axis_identifiers,
        extra_axes,
        iteration_limit,
        disable_forward_fill,
        axis_index_map,
        allow_undefined_variables,
        input_is_path,
        flatten_tolerance,
        include_line_numbers,
        include_variables,
        _subprogram_texts(subprograms),
        external_variables,
        None if m_function_subprograms is None else dict(m_function_subprograms),
        _names(required_subprograms, "required_subprograms"),
        stop_on_setal,
        include_frame=include_frame,
        work_offsets=work_offsets,
        include_frame_events=include_frame_events,
        include_undeclared_names=include_undeclared_names,
        allow_undeclared_assignments=allow_undeclared_assignments,
        comment_rows=comment_rows,
        include_block_ids=include_block_ids,
    )
    return _BatchIterator(inner, work_offsets is not None)


_BLOCK_KINDS = pl.Enum(SOURCE_MAP_BLOCK_KINDS)
_WORD_KINDS = pl.Enum(SOURCE_MAP_WORD_KINDS)


def _kind_values(kinds: pl.Enum) -> pl.Series:
    return pl.Series(kinds.categories.to_list(), dtype=kinds)


def _map_frames(chunks: "list[tuple[Any, Any]]") -> tuple[pl.DataFrame, pl.DataFrame]:
    """The ``(blocks, words)`` frames of a list of chunks; the chunks are not copied together."""
    block_kinds, word_kinds = _kind_values(_BLOCK_KINDS), _kind_values(_WORD_KINDS)
    blocks, words = [], []
    for block_chunk, word_chunk in chunks:
        # Rust sends each kind as its index into the Enum's categories.
        frame = pl.DataFrame(block_chunk)
        blocks.append(frame.with_columns(block_kinds.gather(frame["kind"]).alias("kind")))
        frame = pl.DataFrame(word_chunk)
        words.append(frame.with_columns(word_kinds.gather(frame["kind"]).alias("kind")))
    return pl.concat(blocks, rechunk=False), pl.concat(words, rechunk=False)


class SourceMap:
    """The byte ranges of every block and word of a program, from :func:`nc_source_map`.

    ``blocks`` has one row per line of every source: ``block_id``,
    ``source`` (``""`` for the main program, else the subprogram name as
    passed), ``line`` (1-based within its source), ``start`` and ``end``
    (the line without its terminator), ``next`` (the start of the following
    line), ``kind`` and ``diagnostic``. ``words`` has one row per word:
    ``block_id``, ``word`` (index within the block), ``parent`` (the
    enclosing word, for a string, an argument of a frame instruction, a jump
    target, the path of a PCALL or a repeat count), ``kind``, ``address``
    (the name as written), ``group`` (the G group of a G word), ``start`` and
    ``end``, and the ``name``, ``index`` and ``value`` ranges (null when the
    word has no such part). Every range is a half-open UTF-8 byte range over
    the unchanged source text.

    The tables are built on first use. :meth:`iter_batches` maps the program
    batch by batch without building them.
    """

    def __init__(self, source: "SourceMapSource") -> None:
        self._source = source
        self._tables: tuple[pl.DataFrame, pl.DataFrame] | None = None
        # Per source, by upper-cased name: (first row in ``blocks``, row count, byte length).
        self._sources: dict[str, tuple[int, int, int]] = {}
        offset = 0
        for name, count, length in zip(
            source.source_names(), source.block_counts(), source.source_lengths(), strict=True
        ):
            self._sources[name.upper()] = (offset, count, length)
            offset += count

    def _rows_of(self, source: str, byte: int) -> tuple[int, int, int]:
        """The first row and row count of ``source`` in ``blocks``, and ``byte`` as a byte of it."""
        try:
            first, count, length = self._sources[source.upper()]
        except KeyError:
            raise KeyError(f"the map has no source named {source!r}") from None
        # A caret after the last character is on the last byte's block.
        if byte == length and byte > 0:
            byte -= 1
        return first, count, byte

    def _load(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        if self._tables is None:
            self._tables = _map_frames(self._source.tables())
        return self._tables

    @property
    def blocks(self) -> pl.DataFrame:
        """One row per line of every source, in ``block_id`` order."""
        return self._load()[0]

    @property
    def words(self) -> pl.DataFrame:
        """One row per word, in block order and within a block by ``start``."""
        return self._load()[1]

    def _block_row(self, byte: int, source: str) -> int | None:
        """The row in ``blocks`` of the block of ``source`` whose ``start..next`` contains ``byte``."""
        first, count, byte = self._rows_of(source, byte)
        # Blocks tile their source, so ``next`` is sorted within it.
        index = int(self.blocks["next"].slice(first, count).search_sorted(byte, side="right"))
        if index >= count or self.blocks["start"][first + index] > byte:
            return None
        return first + index

    def words_in(self, start: int, end: int, source: str = "") -> pl.DataFrame:
        """The words of ``source`` that overlap the byte range ``start..end``.

        ``source`` is ``""`` for the main program or a subprogram name, in
        any case; a name the map does not have raises ``KeyError``. An empty
        range (``start == end``) selects the words that contain ``start``. A
        ``start`` equal to the length of the source, the caret after its last
        character, counts as its last byte.
        """
        first, count, low_byte = self._rows_of(source, start)
        hi = max(end, low_byte + 1)
        blocks = self.blocks
        low_row = first + int(blocks["next"].slice(first, count).search_sorted(low_byte, side="right"))
        high_row = first + int(blocks["start"].slice(first, count).search_sorted(hi, side="left"))
        if low_row >= high_row:
            return self.words.clear()
        ids = blocks["block_id"]
        word_ids = self.words["block_id"]
        low = int(word_ids.search_sorted(ids[low_row], side="left"))
        high = int(word_ids.search_sorted(ids[high_row - 1], side="right"))
        return self.words.slice(low, high - low).filter((pl.col("start") < hi) & (pl.col("end") > low_byte))

    def block_at(self, byte: int, source: str = "") -> dict | None:
        """The block of ``source`` whose ``start..next`` contains ``byte``, as a dict.

        ``source`` is ``""`` for the main program or a subprogram name, in
        any case; a name the map does not have raises ``KeyError``. A
        ``byte`` equal to the length of the source, the caret after its last
        character, counts as its last byte, so it is on the last block
        whether or not the text ends with a line end. ``None`` for a byte
        outside the source, in a byte order mark, or on a line that
        ``lines=`` left out.
        """
        row = self._block_row(byte, source)
        return None if row is None else self.blocks.row(row, named=True)

    def iter_batches(self, batch_size: int = 100_000) -> "Iterator[tuple[pl.DataFrame, pl.DataFrame]]":
        """``(blocks, words)`` for at most ``batch_size`` blocks at a time, in block order.

        Batches are mapped as they are asked for, in chunks of 8192 blocks.
        One chunk per worker thread is mapped ahead, so besides the batch it
        yields the iterator holds up to that many chunks, not the whole map.
        The iterator serves one consumer: a second thread that asks for a
        batch while one is being mapped gets ``ValueError: generator already
        executing``.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        for chunks in self._source.batches(batch_size):
            yield _map_frames(chunks)


def nc_source_map(
    input: "TextFileLike | str | os.PathLike",
    subprograms: "Mapping[str, str] | None" = None,
    lines: tuple[int, int] | None = None,
    required_subprograms: "Iterable[str] | None" = None,
    m_function_subprograms: "Mapping[int, str] | None" = None,
    external_variables: "ExternalVariables | Iterable[str] | None" = None,
) -> SourceMap:
    """Parse a program without executing it and return its :class:`SourceMap`.

    Every line of the main program and of each subprogram in ``subprograms``
    is mapped, including lines that never run. ``kind`` says what the grammar
    reads the line as; ``unparsed`` is a line it cannot read, which has no
    words. ``diagnostic`` holds the error the interpreter raises for the
    block before it evaluates a value: the parse error, an unbalanced control
    structure, or a block refused as written (a skip marker ``/``, words
    without spaces between them (#140), a word that is no valid name, a
    synchronized action beside other words, a per-axis setting without its
    axis index, a second call, an unknown G code or function, a frame
    instruction with words it does not take, ...). A refused block keeps its kind and its words.

    Which blocks are refused depends on the names given to the run, so pass
    the ones the run gets: ``subprograms`` (a word that is a supplied
    subprogram's name is a call), ``required_subprograms``,
    ``m_function_subprograms`` and ``external_variables`` (the provider, or
    only the names it serves). A null diagnostic does not say that the block
    runs: values, variable types, the axes of the machine, the text of a
    called subprogram and jump destinations are checked when it does.
    Two refusals depend on how a block is reached: in a subprogram that an M
    function replacement calls, or a replacement subprogram that another
    source also names (even in a comment or a string), no M function is replaced when a replacement reached
    it, which the text does not show. For a block there that holds a
    replaced M function beside a call, a return or a program end, or an M
    function mapped to a subprogram that is not supplied, the map gives the
    diagnostic and the run may accept the block.

    ``block_id`` numbers the main program's lines first, then each
    subprogram's lines, by upper-cased name; :func:`nc_to_batches` with
    ``include_block_ids=True`` and the same ``subprograms`` puts the same ids
    on its rows. An edit to the main program shifts the ids of every
    subprogram, so ``source`` and ``line`` are the key that survives an edit.

    With ``lines=(first, last)`` (1-based, inclusive) only those lines of the
    main program are mapped, with the ids a full map gives them.
    """
    program, input_is_path = _normalize_input(input)
    return SourceMap(
        _nc_source_map(
            program,
            _subprogram_texts(subprograms),
            lines,
            input_is_path,
            _names(required_subprograms, "required_subprograms"),
            None if m_function_subprograms is None else dict(m_function_subprograms),
            external_variables,
        )
    )
