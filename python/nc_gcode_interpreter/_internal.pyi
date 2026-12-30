from collections.abc import Iterator
from typing import Any

# Type stubs for the compiled Rust extension `nc_gcode_interpreter._internal`.
# mypy cannot introspect the pyo3 module, so the public entry points the Python
# wrapper imports are declared here. Signatures mirror the `#[pyo3(signature)]`
# defaults in src/lib.rs.

class NcError(ValueError):
    """NC parse/interpret error carrying structured location data. Subclasses
    ValueError so `except ValueError` keeps working."""

    #: Stable, machine-readable discriminator for the error class (e.g.
    #: ``"unexpected_axis"``, ``"undefined_variable"``), for branching without
    #: matching the formatted message.
    kind: str
    line: int | None
    column: int | None
    context: str | None
    line_text: str | None
    #: Index in ``definitions`` of the definition file the error is in, or
    #: None for an error in the main program or a subprogram.
    definition_file: int | None
    #: The axis an ``"unexpected_axis"`` or ``"missing_axis_mapping"`` error is
    #: about, None for other kinds.
    axis: str | None
    #: The per-name summary of an ``"undeclared_name"`` error, None for other
    #: kinds: dicts with ``name``, ``line``, ``column``, ``subprogram``,
    #: ``assignments``, ``indexed_assignments`` and ``reads``.
    undeclared_names: list[dict[str, Any]] | None

#: The per-axis setting commands (``FGREF``, ``ACC``, ...) in output column
#: order, and the ``start`` / ``state`` key of each, from the Rust table.
AXIS_SETTING_COMMANDS: list[str]
AXIS_SETTING_STATE_KEYS: list[str]

def nc_to_rows(
    input: str,
    definitions: list[str] | None = None,
    variables: dict[str, float | int | bool | str] | None = None,
    start: dict[str, Any] | None = None,
    axis_identifiers: list[str] | None = None,
    extra_axes: list[str] | None = None,
    iteration_limit: int = 10000,
    forward_fill: bool = True,
    include_variables: bool = False,
    axis_index_map: dict[str, int] | None = None,
    allow_undefined_variables: bool = False,
    input_is_path: bool = False,
    flatten_tolerance: float | None = None,
    comment_rows: bool = True,
) -> Iterator[tuple[Any, ...]]:
    """Interpret an NC program lazily into ``(line_no, row[, variables])`` tuples."""

def nc_to_batches(
    input: str,
    batch_size: int = 500_000,
    definitions: list[str] | None = None,
    variables: dict[str, float | int | bool | str] | None = None,
    start: dict[str, Any] | None = None,
    axis_identifiers: list[str] | None = None,
    extra_axes: list[str] | None = None,
    iteration_limit: int = 10000,
    disable_forward_fill: bool = False,
    axis_index_map: dict[str, int] | None = None,
    allow_undefined_variables: bool = False,
    input_is_path: bool = False,
    flatten_tolerance: float | None = None,
    include_line_numbers: bool = False,
    include_variables: bool = False,
    subprograms: dict[str, str] | None = None,
    external_variables: Any | None = None,
    m_function_subprograms: dict[int, str] | None = None,
    required_subprograms: list[str] | None = None,
    stop_on_setal: bool = False,
    defer_rows: bool = False,
    include_frame: bool = False,
    work_offsets: dict[str, list[float]] | None = None,
    include_frame_events: bool = False,
    include_undeclared_names: bool = False,
    allow_undeclared_assignments: bool = True,
    comment_rows: bool = True,
    include_block_ids: bool = False,
) -> Any:
    """Interpret an NC program into an iterator of columnar polars DataFrames.

    The returned iterator exposes ``state`` (dict with ``axes``,
    ``symbol_table``, ``translation``, ``fine_translation``, ``rotation``, ``axis_scale``, ``string_table``,
    ``g_groups``, ``feed``, ``tool``, ``transformation``, ``fgroup``,
    ``fgref``, ``acc``, ``jerklim`` and ``velolim``) once
    exhausted, and
    - when ``include_variables`` is set - ``variable_events`` (an Arrow batch of
    ``row_idx`` / ``name_id`` / ``value``) and ``variable_names`` (list[str]),
    - when ``include_frame_events`` is set - ``frame_events`` (an Arrow batch of
    ``row_idx`` / ``line_no`` / ``kind`` / ``frame_r11`` to ``frame_tz``).
    - when ``include_undeclared_names`` is set - ``undeclared_names`` (an Arrow
    batch with one row per name assigned without a declaration).
    """

def _test_stream_failure(stream: str, program: str, end: str) -> Iterator[Any]:
    """Test entry point: a real row or batch iterator whose run fails to end with a result."""

__all__ = ["nc_to_batches", "nc_to_rows"]

SOURCE_MAP_BLOCK_KINDS: list[str]
"""The block kinds of the source map; a kind column holds indices into this list."""
SOURCE_MAP_WORD_KINDS: list[str]
"""The word kinds of the source map; a kind column holds indices into this list."""

class SourceMapBatches:
    """The batches of a source map, each a list of ``(blocks, words)`` Arrow chunks."""

    def __iter__(self) -> SourceMapBatches: ...
    def __next__(self) -> list[tuple[Any, Any]]: ...

class SourceMapSource:
    """The scanned sources of a source map; tables are built when asked for."""

    def source_names(self) -> list[str]: ...
    def block_counts(self) -> list[int]: ...
    def source_lengths(self) -> list[int]: ...
    def tables(self) -> list[tuple[Any, Any]]: ...
    def batches(self, batch_size: int) -> SourceMapBatches: ...

def nc_source_map(
    input: str,
    subprograms: dict[str, str] | None = None,
    lines: tuple[int, int] | None = None,
    input_is_path: bool = False,
    required_subprograms: list[str] | None = None,
    m_function_subprograms: dict[int, str] | None = None,
    external_variables: Any = None,
) -> SourceMapSource:
    """Scan a program and its subprograms for the source map."""
