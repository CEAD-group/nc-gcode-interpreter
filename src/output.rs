//! Plain-Rust columnar output.
//!
//! The interpreter used to assemble a polars DataFrame in Rust, which coupled
//! the crate to the whole polars query engine. Instead, the core now produces
//! this simple `Table`; the `python` feature converts it to an Arrow record
//! batch (arrow-rs) handed to Python zero-copy via `pyo3-arrow`, where the
//! wrapper turns it into a polars DataFrame, and the CLI writes CSV directly
//! with the `csv` crate.

use crate::axis_settings::AxisSetting;
use crate::errors::{Cause, ParsingError, RunError};
use crate::frame::FrameKind;
use crate::modal_groups::{MODAL_G_GROUPS, NON_MODAL_G_GROUPS};
use crate::state::BLOCK_ADDRESSES;
use crate::types::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

/// FxHash map for the hot table-build lookups (`index_of`, per cell per row;
/// `fill`, per column per batch) — trusted `&'static str` keys, no need for
/// SipHash's DoS resistance. See [`crate::state::FxMap`].
type FxMap<K, V> = HashMap<K, V, rustc_hash::FxBuildHasher>;
type FxSet<T> = HashSet<T, rustc_hash::FxBuildHasher>;

/// Intern a column name to a process-stable `&'static str`.
///
/// The set of distinct output-column names is a small closed vocabulary
/// (axes, block addresses, G-group short names, and the fixed
/// `N`/`M`/`T`/`comment`/`non_returning_function_call` columns), so the pool
/// stays tiny and is consulted only when a *new* name is first seen - never
/// per row. Output rows then carry `&'static str` keys, which are `Copy`: a
/// row cell costs no per-cell heap allocation for its key. The one-time leak
/// of each distinct name is bounded and shared across every run in the
/// process (repeated identical names reuse the same `&'static str`).
pub fn intern_column(name: &str) -> &'static str {
    static POOL: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let pool = POOL.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = pool.lock().expect("column intern pool poisoned");
    if let Some(&existing) = guard.get(name) {
        return existing;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    guard.insert(leaked);
    leaked
}

/// Column-name equality for the per-row scans. Keys are mostly the same
/// interned instance (pointer hit) or differ in length or first byte, so the
/// `memcmp` call is rarely reached.
#[inline]
pub(crate) fn key_eq(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && (std::ptr::eq(a.as_ptr(), b.as_ptr()) || (a.as_bytes().first() == b.as_bytes().first() && a == b))
}

/// A row's output cells: interned column name -> value, in first-insert order.
///
/// A block produces only a handful of cells (~5-9: a few axes, one or two
/// G-group columns, `N`, maybe `comment`/`M`), so a linear-scan `Vec` beats a
/// `HashMap` here: it skips the per-row control-buffer allocation *and* the
/// SipHash of every key, both of which the old `HashMap<&'static str, Value>`
/// paid ~537k times on the Havoc file and ~22M times on the 1.1 GB file.
/// Ordering is irrelevant to the output (columns are placed by
/// `canonical_order`, and cells dispatch to builders by key), so the only
/// invariant that matters is last-write-wins on a repeated key - which
/// `insert` preserves, exactly as the map did.
#[derive(Debug, Default, Clone)]
pub struct CellMap {
    entries: Vec<(&'static str, Value)>,
}

impl CellMap {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Insert `value` for `key`, replacing the current value if `key` is already
    /// present (last-write-wins, matching `HashMap::insert`). Linear scan over
    /// the handful of cells a block carries.
    #[inline]
    pub fn insert(&mut self, key: &'static str, value: Value) -> Option<Value> {
        for (k, v) in self.entries.iter_mut() {
            if key_eq(k, key) {
                return Some(std::mem::replace(v, value));
            }
        }
        // A block's cells fit in a single small allocation; reserve once up
        // front so a row never reallocates while filling.
        if self.entries.is_empty() {
            self.entries.reserve(8);
        }
        self.entries.push((key, value));
        None
    }

    /// Empty the cells, retaining the backing allocation so a recycled row can
    /// be refilled without a fresh heap allocation (see [`Row::reset_for_reuse`]).
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    #[inline]
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        self.entries.iter_mut().find(|(k, _)| key_eq(k, key)).map(|(_, v)| v)
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.iter().find(|(k, _)| key_eq(k, key)).map(|(_, v)| v)
    }

    /// Remove `key`, returning its value if present.
    #[inline]
    pub fn remove(&mut self, key: &str) -> Option<Value> {
        let position = self.entries.iter().position(|(k, _)| key_eq(k, key))?;
        Some(self.entries.remove(position).1)
    }

    /// Iterate `(&key, &value)` pairs, mirroring `HashMap::iter` so call sites
    /// that destructure `(&key, value)` keep working unchanged.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&&'static str, &Value)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// Move every cell out, leaving the map empty with its allocation kept.
    #[inline]
    pub(crate) fn drain(&mut self) -> impl Iterator<Item = (&'static str, Value)> + '_ {
        self.entries.drain(..)
    }

    /// Iterate the column keys, mirroring `HashMap::keys` (yields `&&'static str`
    /// so `.copied()` recovers the `&'static str`).
    #[inline]
    #[allow(dead_code)] // used via the rlib API
    pub fn keys(&self) -> impl Iterator<Item = &&'static str> {
        self.entries.iter().map(|(k, _)| k)
    }
}

/// One interpreter output row: the source line it came from, the values the
/// block produced, and the variables the block assigned. Loops and jumps emit
/// repeated / non-monotonic line numbers - exactly what a visualizer needs to
/// map trace rows to source.
#[derive(Debug, Default, Clone)]
pub struct Row {
    pub line_no: usize,
    /// The source-map id of the row's line (#163), when the run numbers its
    /// blocks: the line of the innermost subprogram for a row inside a call.
    pub block_id: Option<u32>,
    /// Column keys are interned `&'static str` (see `intern_column`): the hot
    /// per-block output path allocates no heap String per cell key.
    pub cells: CellMap,
    /// Variable assignments this block performed (`R1=R1+1`, `DEF REAL Q=5`,
    /// FOR-loop counter updates), in program order with repeats preserved.
    /// Replaying `variable_changes` row by row reconstructs the symbol table
    /// as it stood at any point of the stream; the batch table ignores them.
    pub variable_changes: Vec<(String, f64)>,
    /// Frame changes first seen at this block (`include_frame_events`).
    pub frame_events: Vec<FrameEvent>,
}

/// The call the rows are produced in.
#[derive(Debug, Clone)]
pub(crate) struct CallContext {
    /// The main-program line of the outermost call.
    pub call_line: usize,
    /// The call path, `OUTER/INNER`.
    pub path: String,
    /// The `block_id` of line 1 of the innermost subprogram, in a numbered run.
    pub first_block: Option<u32>,
}

/// One change of the programmable frame, as it rides on a row to the sink.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameEvent {
    pub kind: FrameKind,
    /// Main-program line of the statement; 0 for the start frame.
    pub line_no: usize,
    /// `[R row-major, t]`, the values of the `frame_*` columns.
    pub frame: [f64; 12],
}

impl Row {
    /// Empty this row for reuse as the next `current`, retaining both the cells
    /// and variable-change allocations. On the batch path a finished row's
    /// buffers are consumed into the columnar batch and then recycled here,
    /// which collapses the per-row heap alloc/free (~22M on the 1.1 GB file,
    /// the dominant allocator cost) into a small pool cycled batch-to-batch.
    #[inline]
    pub fn reset_for_reuse(&mut self) {
        self.line_no = 0;
        self.block_id = None;
        self.cells.clear();
        self.variable_changes.clear();
        self.frame_events.clear();
    }
}

/// Sparse side-table of frame changes for the batch path (`include_frame_events`),
/// columnar like [`VariableEvents`]:
///
/// * `row_idx[i]` - the 0-based output row the frame first applies to: the
///   row of the changing block when it has one, else the next output row
///   (the row count when none follows). The last event with `row_idx <= k`
///   holds the frame of output row `k`, which is what the `frame_*` columns
///   of `include_frame` show there.
/// * `line_no[i]` - main-program line of the statement; 0 for the start frame.
/// * `kind[i]` - the statement, see [`FrameKind`].
/// * `frame[i]` - `[R row-major, t]` after the statement.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct FrameEvents {
    pub row_idx: Vec<u32>,
    pub line_no: Vec<u32>,
    pub kind: Vec<FrameKind>,
    pub frame: Vec<[f64; 12]>,
}

impl FrameEvents {
    fn push(&mut self, row_idx: u32, event: FrameEvent) {
        self.row_idx.push(row_idx);
        self.line_no.push(event.line_no as u32);
        self.kind.push(event.kind);
        self.frame.push(event.frame);
    }

    /// Render the events as an output [`Table`]: `row_idx`, `line_no` (null
    /// for the start frame), `kind` and the twelve `frame_*` columns.
    #[allow(dead_code)] // used by the python-feature bindings, not the bin
    pub fn to_table(&self) -> Table {
        let mut columns = vec![
            (
                "row_idx".to_string(),
                Column::Int(self.row_idx.iter().map(|&v| Some(v as i64)).collect()),
            ),
            (
                LINE_NO_COLUMN.to_string(),
                Column::Int(self.line_no.iter().map(|&v| (v != 0).then_some(v as i64)).collect()),
            ),
            (
                "kind".to_string(),
                Column::Str(self.kind.iter().map(|kind| Some(kind.as_str().to_string())).collect()),
            ),
        ];
        for (index, name) in FRAME_COLUMNS.iter().enumerate() {
            columns.push((
                name.to_string(),
                Column::Float(self.frame.iter().map(|frame| Some(frame[index])).collect()),
            ));
        }
        Table { columns }
    }
}

/// Sparse side-table of variable-change events for the batch path, mirroring
/// what the streaming `nc_to_rows` yields per row as `variable_changes`. Stored
/// columnar (struct-of-arrays) so it converts to an Arrow table cheaply:
///
/// * `row_idx[i]` - the index (0-based, global across batches) of the output
///   row this change is seen at / precedes. A change on an output row gets that
///   row's own index; a change on a variable-only block (no output row) is
///   attributed to the *next* output row, so replaying every event with
///   `row_idx <= k` reconstructs the symbol table as of output row `k`.
/// * `name_id[i]` - index into `names` (interned per run, stable, global).
/// * `value[i]` - the new numeric value assigned.
///
/// Emitting is opt-in (`include_variables`); off, the batch path records
/// nothing (no allocation), exactly as before.
#[derive(Debug, Default, Clone)]
pub struct VariableEvents {
    pub row_idx: Vec<u32>,
    pub name_id: Vec<u32>,
    pub value: Vec<f64>,
    pub names: Vec<String>,
}

impl VariableEvents {
    /// Render the events as an output [`Table`]: `row_idx`/`name_id` as Int64
    /// columns, `value` as Float64. The names list is exposed separately (as a
    /// Python list) so `name_id` indexes into it.
    #[allow(dead_code)] // used by the python-feature bindings, not the bin
    pub fn to_table(&self) -> Table {
        Table {
            columns: vec![
                (
                    "row_idx".to_string(),
                    Column::Int(self.row_idx.iter().map(|&v| Some(v as i64)).collect()),
                ),
                (
                    "name_id".to_string(),
                    Column::Int(self.name_id.iter().map(|&v| Some(v as i64)).collect()),
                ),
                (
                    "value".to_string(),
                    Column::Float(self.value.iter().map(|&v| Some(v)).collect()),
                ),
            ],
        }
    }
}

/// Where finished rows go: collected for the batch table, or pushed into a
/// bounded channel that a streaming consumer drains while interpretation is
/// still running.
enum RowSink {
    Collect(Vec<Row>),
    #[allow(dead_code)] // constructed by the python-feature bindings, not the bin
    Stream(std::sync::mpsc::SyncSender<Row>),
    /// Worker-side batch producer: finished rows are accumulated into a
    /// `BatchBuilder` and, every `batch_size` output rows, a completed columnar
    /// [`Table`] is sent across a bounded channel. This moves columnar
    /// materialization off the consumer thread and collapses the per-row channel
    /// traffic into a handful of whole-batch messages.
    #[allow(dead_code)] // constructed by the python-feature bindings, not the bin
    Batch(BatchStreamSink),
    /// A batch sink the external-variable provider can flush between rows (#48).
    #[allow(dead_code)]
    SharedBatch(std::sync::Arc<std::sync::Mutex<BatchStreamSink>>),
}

/// Where a batch sink sends its finished tables; `Err` when the consumer is gone.
pub type BatchSend = Box<dyn FnMut(Table) -> Result<(), ()> + Send>;

/// Accumulates finished rows into whole columnar batches on the worker thread.
/// Only cell-bearing rows count toward a batch (variable-only rows are dropped,
/// exactly as the batch table does); every `batch_size` such rows a [`Table`]
/// is built and sent. The [`BatchBuilder`] carries forward-fill state and the
/// growing canonical column set across batches, so - since rows arrive in
/// program order - concatenating the emitted batches reconstructs the whole-file
/// table byte-for-byte.
pub struct BatchStreamSink {
    /// `None` once finished, which releases the channel.
    send: Option<BatchSend>,
    builder: BatchBuilder,
    buffer: Vec<Row>,
    /// Emptied rows kept for reuse: after a batch is built the buffered rows'
    /// allocations are cleared (not freed) into this pool, and `accept` hands
    /// them back to the interpreter to refill instead of allocating fresh.
    recycle: Vec<Row>,
    batch_size: usize,
    /// Whether to accumulate variable-change events (opt-in `include_variables`).
    record_variables: bool,
    /// Unbounded channel the accumulated [`VariableEvents`] are sent on once, at
    /// finish. Unbounded so the send never blocks the worker (the events are
    /// small and only read after the batch stream is drained).
    events_sender: std::sync::mpsc::Sender<VariableEvents>,
    /// Growing sparse event log, sent whole at finish.
    events: VariableEvents,
    /// Interned variable-name -> `name_id`, stable across the run.
    name_ids: HashMap<String, u32>,
    /// Count of cell-bearing (output) rows emitted so far - the `row_idx` a
    /// change is attributed to (see [`VariableEvents`]).
    output_row_count: u32,
    /// Frame changes with the output row they were first seen at.
    frame_events: FrameEvents,
}

impl BatchStreamSink {
    /// Buffer a finished row and flush a batch once `batch_size` cell-bearing
    /// rows have accumulated. Variable-only rows carry no output cells and are
    /// dropped from the batch table, but their variable changes are still
    /// recorded into the sparse event log when `record_variables` is on.
    fn accept(&mut self, mut row: Row) -> Result<Option<Row>, RunError> {
        if self.record_variables {
            for (name, value) in &row.variable_changes {
                let id = match self.name_ids.get(name) {
                    Some(&id) => id,
                    None => {
                        let id = self.events.names.len() as u32;
                        self.events.names.push(name.clone());
                        self.name_ids.insert(name.clone(), id);
                        id
                    }
                };
                // Recorded at the current output-row count: a change on this row
                // (before the increment below) gets its own index; a change on a
                // variable-only row gets the next output row's index.
                self.events.row_idx.push(self.output_row_count);
                self.events.name_id.push(id);
                self.events.value.push(*value);
            }
        }
        // Same row attribution as the variable changes above.
        for event in row.frame_events.drain(..) {
            self.frame_events.push(self.output_row_count, event);
        }
        // A variable-only row carries no output cell: it is not buffered, so hand
        // its (cleared) allocation straight back for reuse.
        if row.cells.is_empty() {
            row.reset_for_reuse();
            return Ok(Some(row));
        }
        self.output_row_count += 1;
        self.buffer.push(row);
        if self.buffer.len() >= self.batch_size {
            self.emit()?;
        }
        // Hand back a pooled row (refilled after the last emit) so the caller
        // refills a retained allocation instead of allocating a fresh one.
        Ok(self.recycle.pop())
    }

    /// Send the accumulated variable-change events once, at finish. A no-op when
    /// not recording. Best-effort: a hung-up consumer just misses the events.
    fn send_events(&mut self) {
        if self.record_variables {
            let _ = self.events_sender.send(std::mem::take(&mut self.events));
        }
    }

    /// Build and send the buffered rows as one [`Table`], threading the
    /// forward-fill carry into the next batch. A no-op when the buffer is empty
    /// (no trailing empty batch). Returns `StreamClosed` if the consumer hung up.
    pub(crate) fn emit(&mut self) -> Result<(), RunError> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        // Take the buffered rows out to build the batch, then recycle their
        // allocations: `build_batch_owned` moves each cell value into the
        // columnar builders, so once it returns the row buffers are free to be
        // cleared and pooled rather than dropped.
        let mut rows = std::mem::take(&mut self.buffer);
        let table = self.builder.build_batch_owned(&mut rows);
        self.recycle.reserve(rows.len());
        for mut row in rows.drain(..) {
            row.reset_for_reuse();
            self.recycle.push(row);
        }
        // `rows` is now empty but keeps its `Vec<Row>` capacity - reinstate it as
        // the buffer so the outer vector is not reallocated each batch either.
        self.buffer = rows;
        match self.send.as_mut() {
            Some(send) => send(table).map_err(|_| ParsingError::StreamClosed.at_run(Cause::Stream)),
            None => Err(ParsingError::StreamClosed.at_run(Cause::Stream)),
        }
    }

    /// Send the trailing batch and the variable events, then release the channel.
    fn close(&mut self) -> Result<(), RunError> {
        self.emit()?;
        self.send_events();
        self.send = None;
        Ok(())
    }
}

/// The interpreter's output handle. A block starts a row with `start_row`;
/// statements fill it via `last_mut`; starting the next row (or finishing)
/// flushes the previous one to the sink. Empty rows - blocks that only
/// affected internal state - are dropped at flush time, mirroring the old
/// whole-table pruning.
pub struct OutputRows {
    current: Row,
    sink: RowSink,
    /// Whether per-block variable deltas are recorded on rows. On for the
    /// streaming sink (the row iterator consumes them); off for the batch/table
    /// collect path, which prunes variable-only rows.
    record_variables: bool,
    /// Optional curve flattener sitting between the interpreter and the
    /// sink: arc and spline rows are replaced by sampled runs of G1 rows
    /// before they reach the sink (see [`crate::flatten`]).
    flattener: Option<crate::flatten::Flattener>,
    arc_frame: Option<crate::frame::Matrix3>,
    /// Reused output buffer for the flattener (one allocation per run, not per row).
    flattened: Vec<Row>,
    /// Whether the once-per-run G91 warning has fired (see `flush`).
    warned_g91: bool,
    /// Set while a subprogram runs: the main-program line of the outermost
    /// call and the call path (`OUTER/INNER`), stamped on every row.
    call_context: Option<CallContext>,
    /// Stamp each row with its `block_id` (#163).
    number_blocks: bool,
    /// The call path and subprogram line to stamp on the row being filled.
    current_subprogram: Option<(String, usize)>,
    /// Cells from `start` (modal G groups, F) for the first row with output.
    seed: Vec<(&'static str, Value)>,
    /// Modal G groups and F as the rows carried them, for the final state.
    modal: ModalTracker,
    /// The main program text, for errors raised at flush time.
    source: Option<crate::interpreter::SourceText>,
    /// Line of the block that last ran the end-of-block frame check.
    frame_check_line: usize,
}

/// The modal state the rows carry (G groups, F, T, transformation), kept as
/// rows are flushed for the final state and the feed check (alarm 10860).
#[derive(Debug, Default, Clone)]
struct ModalTracker {
    g_groups: Vec<(&'static str, String)>,
    /// G group columns seen that are not modal, so they are classified once.
    non_modal: Vec<&'static str>,
    /// Whether the active motion takes its speed from F.
    motion_uses_feed: bool,
    /// Unit class of the active feed type (group 15); `None` until known.
    feed_class: Option<FeedClass>,
    /// FZ (feed per tooth) programmed for the active feed class.
    tooth_feed: bool,
    /// The active path feed; `None` when none was programmed for the active
    /// feed type.
    feed: Option<f64>,
    /// The feed type code that deleted F, for the error message.
    feed_deleted_by: Option<String>,
    tool: Option<String>,
    transformation: Option<String>,
    fgroup: Option<String>,
    /// Per-axis setting column (`FGREF[A]`, `JERKLIM[X]`) and value.
    axis_settings: Vec<(&'static str, f64)>,
    /// Whether a setting still to be warned about is programmed while the G code it acts under is not active or not known.
    inactive_setting: bool,
    /// Columns already warned about for an active G code they do not act under, so each warns once per run.
    inactive_warned: Vec<&'static str>,
    /// G group columns already warned about for an unknown reset value, so each warns once per run.
    unknown_group_warned: Vec<&'static str>,
    /// Off when F is not a configured axis: the feed is then not modelled.
    check_feed: bool,
    /// The columns of the channel axes: a value in one of them is a motion.
    motion_axes: Vec<&'static str>,
}

/// A per-axis setting that does not act, or may not act, in the current block.
struct InactiveSetting<'a> {
    column: &'static str,
    value: f64,
    command: &'static str,
    /// G group column the setting depends on, and the code it acts under.
    group: &'static str,
    required: &'static str,
    /// The active code of that group; `None` while the group is unset.
    active: Option<&'a str>,
}

/// A path motion block with no feed: why, for the error message.
pub(crate) struct MissingFeed {
    motion: String,
    deleted_by: Option<String>,
}

/// Why a flushed row is rejected.
pub(crate) enum TrackError {
    MissingFeed(MissingFeed),
    /// G4 with axis words: G4 must stand alone in its block (manual 3.14.7).
    DwellNotAlone,
}

/// Unit class of a feed type: F is deleted only when the class changes
/// (Axes and spindles 7.2.1, 7.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeedClass {
    InverseTime,
    TraversingTime,
    PerMinute,
    PerRevolution,
}

/// The class of a group 15 code; `None` for G962/G972, which keep the
/// linear or revolutional feed that was active.
fn feed_class(code: &str) -> Option<FeedClass> {
    match code {
        "G93" => Some(FeedClass::InverseTime),
        "G931" => Some(FeedClass::TraversingTime),
        "G94" | "G961" | "G971" | "G942" => Some(FeedClass::PerMinute),
        "G95" | "G96" | "G97" | "G952" | "G973" => Some(FeedClass::PerRevolution),
        _ => None,
    }
}

/// Motion commands whose path speed comes from F. G0 is rapid traverse and
/// the thread commands take the pitch, not F.
fn uses_path_feed(motion: &str) -> bool {
    !matches!(motion, "G0" | "G33" | "G331" | "G332" | "G34" | "G35" | "G335" | "G336")
}

impl ModalTracker {
    /// Whether a block moves: it holds a value for a channel axis. No other
    /// numeric cell (a repeat count, a block address, a setting) counts.
    fn moves(&self, cells: &CellMap) -> bool {
        cells
            .iter()
            .any(|(key, value)| matches!(value, Value::Float(_)) && self.motion_axes.contains(key))
    }

    /// Set a modal group; returns true when the code changed. Runs per row,
    /// so an unchanged group costs one lookup and one compare.
    fn set_group(&mut self, group: &'static str, code: &str) -> bool {
        if let Some((_, current)) = self.g_groups.iter_mut().find(|(name, _)| key_eq(name, group)) {
            if current == code {
                return false;
            }
            *current = code.to_string();
        } else if self.non_modal.iter().any(|name| key_eq(name, group)) {
            return false;
        } else if MODAL_G_GROUPS.contains(&group) {
            self.g_groups.push((group, code.to_string()));
        } else {
            self.non_modal.push(group);
            return false;
        }
        if key_eq(group, "gg01_motion") {
            self.motion_uses_feed = uses_path_feed(code);
        } else if key_eq(group, "gg15_feed_type") {
            self.feed_class = feed_class(code).or(self.feed_class);
        }
        if !self.axis_settings.is_empty() {
            self.note_inactive_settings();
        }
        true
    }

    fn group(&self, group: &str) -> Option<&str> {
        self.g_groups
            .iter()
            .find(|(name, _)| key_eq(name, group))
            .map(|(_, code)| code.as_str())
    }

    // Out of line, like the two below: `track` runs for every row, and few programs write a setting.
    #[inline(never)]
    fn set_axis_setting(&mut self, column: &'static str, value: f64) {
        match self.axis_settings.iter_mut().find(|(name, _)| key_eq(name, column)) {
            Some((_, current)) => *current = value,
            None => self.axis_settings.push((column, value)),
        }
        self.note_inactive_settings();
    }

    /// The settings still to be warned about: a value other than the default
    /// while the G code the setting acts under is not the active one. The
    /// active code is `None` while the group is unset: its reset value is
    /// machine data (MD20150), which the interpreter does not know.
    fn inactive_settings(&self) -> impl Iterator<Item = InactiveSetting<'_>> + '_ {
        self.axis_settings.iter().filter_map(|(column, value)| {
            let spec = AxisSetting::of_column(column)?.0.spec();
            let (group, required) = spec.acts_under?;
            let active = self.group(group);
            let warned = match active {
                Some(_) => self.inactive_warned.contains(column),
                None => self.unknown_group_warned.contains(&group),
            };
            (spec.default != Some(*value) && active != Some(required) && !warned).then_some(InactiveSetting {
                column,
                value: *value,
                command: spec.command,
                group,
                required,
                active,
            })
        })
    }

    /// Runs only when a setting or a G group changes, so `track` tests one flag per row.
    #[inline(never)]
    fn note_inactive_settings(&mut self) {
        let inactive = self.inactive_settings().next().is_some();
        self.inactive_setting = inactive;
    }

    /// Warn about each setting a motion block runs without: once per column
    /// under a known G code, once per G group while its reset value decides.
    #[cold]
    #[inline(never)]
    fn warn_inactive_settings(&mut self, line_no: usize) {
        let mut columns: Vec<&'static str> = Vec::new();
        let mut groups: Vec<&'static str> = Vec::new();
        for setting in self.inactive_settings() {
            let InactiveSetting {
                column,
                value,
                command,
                group,
                required,
                active,
            } = setting;
            match active {
                Some(active) => {
                    crate::state::emit_warning(format_args!(
                        "Warning [line {line_no}]: {column}={value} has no effect while {active} is active, because {command} acts only under {required}; the value stays in its column"
                    ));
                    columns.push(column);
                }
                None if !groups.contains(&group) => {
                    crate::state::emit_warning(format_args!(
                        "Warning [line {line_no}]: {column}={value} acts only under {required}, and the program has not programmed a G code of {group} yet, so its effect depends on the reset value of that G group; state the reset value in start[\"g_groups\"][\"{group}\"]"
                    ));
                    groups.push(group);
                }
                None => {}
            }
        }
        self.inactive_warned.extend(columns);
        self.unknown_group_warned.extend(groups);
        self.inactive_setting = false;
    }

    fn set_text(slot: &mut Option<String>, text: &str) {
        if slot.as_deref() != Some(text) {
            *slot = Some(text.to_string());
        }
    }

    /// Track one flushed row and check its feed: a block that traverses a
    /// path needs a feed programmed for the active feed type (alarm 10860).
    fn track(&mut self, cells: &CellMap, line_no: usize) -> Result<(), TrackError> {
        if cells.is_empty() {
            return Ok(());
        }
        let mut feed: Option<f64> = None;
        let mut block_feed = false;
        let mut tooth_feed = false;
        let mut dwell = false;
        let mut no_feed_motion = false;
        let mut tapping = false;
        let mut class_changed: Option<&str> = None;
        let mut preset = false;
        for (key, value) in cells.iter() {
            match value {
                Value::Str(text) if key_eq(key, "non_returning_function_call") => preset = is_preset_call(text),
                Value::Str(code) if key.starts_with("gg") => {
                    if key_eq(key, "gg02_wait") {
                        dwell |= code == "G4";
                        // Reference and fixed-point approach do not use F; G63 does.
                        no_feed_motion |= matches!(code.as_str(), "G74" | "G75");
                        tapping |= code == "G63";
                    } else if key_eq(key, "gg15_feed_type") {
                        let before = self.feed_class;
                        if self.set_group(key, code) && before.is_some() && before != self.feed_class {
                            class_changed = Some(code);
                        }
                    } else {
                        self.set_group(key, code);
                    }
                }
                Value::Str(text) if key_eq(key, "T") => Self::set_text(&mut self.tool, text),
                Value::Str(text) if key_eq(key, TRANSFORMATION_COLUMN) => {
                    Self::set_text(&mut self.transformation, text)
                }
                Value::Str(text) if key_eq(key, FGROUP_COLUMN) => Self::set_text(&mut self.fgroup, text),
                Value::Float(value) if key_eq(key, "F") => feed = Some(*value),
                Value::Float(_) if key_eq(key, "FZ") => tooth_feed = true,
                Value::Float(_) if key_eq(key, "FB") => block_feed = true,
                Value::Float(value) if AxisSetting::of_column(key).is_some() => self.set_axis_setting(key, *value),
                _ => {}
            }
        }
        // A change of feed unit class deletes F and FZ (Axes and spindles 7.2.1, 7.2.2).
        if let Some(code) = class_changed {
            if feed.is_none() {
                self.feed = None;
                self.feed_deleted_by = Some(code.to_string());
            }
            if !tooth_feed {
                self.tooth_feed = false;
            }
        }
        if let Some(value) = feed {
            self.feed = Some(value);
            self.feed_deleted_by = None;
        }
        if tooth_feed {
            self.tooth_feed = true;
            self.feed_deleted_by = None;
        }
        // Axis cells are only looked at when they can matter.
        if dwell && self.moves(cells) {
            return Err(TrackError::DwellNotAlone);
        }
        if self.inactive_setting && self.moves(cells) {
            self.warn_inactive_settings(line_no);
        }
        // FZ is a feed per tooth, so it only stands in for F under a revolutional feed.
        let tooth = self.tooth_feed && self.feed_class.is_none_or(|class| class == FeedClass::PerRevolution);
        let missing = self.check_feed
            && self.feed.is_none()
            && !tooth
            && !block_feed
            && (self.motion_uses_feed || tapping)
            && !no_feed_motion
            && !dwell
            && !preset
            && self.moves(cells);
        if missing {
            return Err(TrackError::MissingFeed(MissingFeed {
                motion: if tapping {
                    "G63".to_string()
                } else {
                    self.group("gg01_motion").unwrap_or_default().to_string()
                },
                deleted_by: self.feed_deleted_by.clone(),
            }));
        }
        Ok(())
    }
}

impl OutputRows {
    pub fn collect() -> Self {
        OutputRows {
            current: Row::default(),
            sink: RowSink::Collect(Vec::new()),
            record_variables: false,
            flattener: None,
            arc_frame: None,
            flattened: Vec::new(),
            warned_g91: false,
            call_context: None,
            number_blocks: false,
            current_subprogram: None,
            seed: Vec::new(),
            modal: ModalTracker::default(),
            source: None,
            frame_check_line: 0,
        }
    }

    #[allow(dead_code)] // used by the python-feature bindings, not the bin
    pub fn stream(sender: std::sync::mpsc::SyncSender<Row>) -> Self {
        OutputRows {
            current: Row::default(),
            sink: RowSink::Stream(sender),
            record_variables: true,
            flattener: None,
            arc_frame: None,
            flattened: Vec::new(),
            warned_g91: false,
            call_context: None,
            number_blocks: false,
            current_subprogram: None,
            seed: Vec::new(),
            modal: ModalTracker::default(),
            source: None,
            frame_check_line: 0,
        }
    }

    /// A batch-streaming sink: finished rows are accumulated into a
    /// `BatchBuilder` on the worker thread and emitted as whole [`Table`]s every
    /// `batch_size` output rows. Variable deltas are not recorded (the batch
    /// table drops variable-only rows), so this behaves like the collect path
    /// for parallelization purposes.
    #[allow(dead_code)] // used by the python-feature bindings, not the bin
    #[allow(clippy::too_many_arguments)]
    pub fn batch_stream(
        sender: std::sync::mpsc::SyncSender<Table>,
        batch_size: usize,
        disable_forward_fill: bool,
        record_variables: bool,
        events_sender: std::sync::mpsc::Sender<VariableEvents>,
    ) -> Self {
        // Back-compatible entry point: never emits line_no.
        Self::batch_stream_with_line_numbers(
            sender,
            batch_size,
            disable_forward_fill,
            record_variables,
            events_sender,
            false,
        )
    }

    /// As [`batch_stream`](Self::batch_stream), but with the opt-in `line_no`
    /// column. Separate constructor so `batch_stream`'s signature stays stable.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_stream_with_line_numbers(
        sender: std::sync::mpsc::SyncSender<Table>,
        batch_size: usize,
        disable_forward_fill: bool,
        record_variables: bool,
        events_sender: std::sync::mpsc::Sender<VariableEvents>,
        emit_line_no: bool,
    ) -> Self {
        Self::batch_stream_to(
            Box::new(move |table| sender.send(table).map_err(|_| ())),
            batch_size,
            disable_forward_fill,
            record_variables,
            events_sender,
            emit_line_no,
        )
    }

    /// As [`batch_stream_with_line_numbers`](Self::batch_stream_with_line_numbers),
    /// sending each table through `send`.
    pub fn batch_stream_to(
        send: BatchSend,
        batch_size: usize,
        disable_forward_fill: bool,
        record_variables: bool,
        events_sender: std::sync::mpsc::Sender<VariableEvents>,
        emit_line_no: bool,
    ) -> Self {
        OutputRows {
            current: Row::default(),
            sink: RowSink::Batch(BatchStreamSink {
                send: Some(send),
                builder: BatchBuilder::new(disable_forward_fill).with_line_numbers(emit_line_no),
                buffer: Vec::new(),
                recycle: Vec::new(),
                batch_size,
                record_variables,
                events_sender,
                events: VariableEvents::default(),
                name_ids: HashMap::new(),
                output_row_count: 0,
                frame_events: FrameEvents::default(),
            }),
            // Recording variable deltas on rows is what feeds the batch event
            // log: on only when the caller opted in via `include_variables`.
            record_variables,
            flattener: None,
            arc_frame: None,
            flattened: Vec::new(),
            warned_g91: false,
            call_context: None,
            number_blocks: false,
            current_subprogram: None,
            seed: Vec::new(),
            modal: ModalTracker::default(),
            source: None,
            frame_check_line: 0,
        }
    }

    /// Move a batch sink behind a shared handle and return the handle, so the
    /// external-variable provider can flush finished rows before it is asked.
    /// `None` for sinks that hold no batches.
    pub(crate) fn share_batch_sink(&mut self) -> Option<std::sync::Arc<std::sync::Mutex<BatchStreamSink>>> {
        let sink = std::mem::replace(&mut self.sink, RowSink::Collect(Vec::new()));
        match sink {
            RowSink::Batch(sink) => {
                let shared = std::sync::Arc::new(std::sync::Mutex::new(sink));
                self.sink = RowSink::SharedBatch(shared.clone());
                Some(shared)
            }
            RowSink::SharedBatch(shared) => {
                self.sink = RowSink::SharedBatch(shared.clone());
                Some(shared)
            }
            other => {
                self.sink = other;
                None
            }
        }
    }

    /// Stamp every row with the `block_id` of its line (#163); the batch
    /// sinks put it in the `block_id` column.
    pub(crate) fn number_blocks(&mut self) {
        self.number_blocks = true;
        match &mut self.sink {
            RowSink::Batch(sink) => sink.builder.emit_block_ids = true,
            RowSink::SharedBatch(sink) => sink.lock().expect("batch sink mutex poisoned").builder.emit_block_ids = true,
            RowSink::Collect(_) | RowSink::Stream(_) => {}
        }
    }

    /// Set or clear the subprogram stamp for the rows started from here on,
    /// returning the previous one.
    pub(crate) fn set_call_context(&mut self, context: Option<CallContext>) -> Option<CallContext> {
        std::mem::replace(&mut self.call_context, context)
    }

    pub(crate) fn call_context(&self) -> Option<&CallContext> {
        self.call_context.as_ref()
    }

    /// Install a curve flattener: every subsequent row passes through it on
    /// its way to the sink (arcs and splines come out as sampled G1 runs).
    pub fn set_flattener(&mut self, flattener: crate::flatten::Flattener) {
        self.flattener = Some(flattener);
    }

    /// Hand the axis starts the interpreter assumed in this block to the
    /// flattener, before the block's row reaches it.
    /// End-of-block frame check: report a changed programmable frame in the
    /// `frame_*` columns and as a frame event, whichever the run asked for.
    pub fn note_frame_change(&mut self, state: &mut crate::state::State) {
        if !state.ext.include_frame && !state.ext.include_frame_events {
            return;
        }
        let previous_line = std::mem::replace(&mut self.frame_check_line, self.current.line_no);
        let Some((frame, kind)) = state.take_frame_change() else {
            return;
        };
        if state.ext.include_frame {
            self.seed_frame(frame);
        }
        if state.ext.include_frame_events {
            let line_no = match kind {
                FrameKind::Start => 0,
                // Seen one block late: the frame comes back after the suppressing block.
                FrameKind::Restore => previous_line,
                _ => self.current.line_no,
            };
            self.current.frame_events.push(FrameEvent { kind, line_no, frame });
        }
    }

    /// Put a changed programmable frame on the next row that has a cell: a
    /// frame block emits no row of its own.
    fn seed_frame(&mut self, frame: [f64; 12]) {
        self.seed.retain(|(key, _)| !FRAME_COLUMNS.contains(key));
        self.seed.extend(
            FRAME_COLUMNS
                .iter()
                .zip(frame)
                .map(|(&key, value)| (key, Value::Float(value))),
        );
    }

    pub fn finish_block_frame(&mut self, state: &mut crate::state::State, line_no: usize) -> Result<(), RunError> {
        self.arc_frame = state.finish_block_frame(&mut self.current.cells, line_no, self.flattener.is_some())?;
        Ok(())
    }

    pub fn seed_assumed_starts(&mut self, starts: &mut Vec<(String, f64)>) {
        for (axis, machine_value) in starts.drain(..) {
            if let Some(flattener) = self.flattener.as_mut() {
                flattener.seed_unknown_position(&axis, machine_value);
            }
        }
    }

    /// Number of committed rows in a `Collect` sink (0 for streaming sinks).
    /// Lets the experimental resumable VM (#47) pause at a row boundary.
    #[allow(dead_code)]
    pub(crate) fn collected_len(&self) -> usize {
        match &self.sink {
            RowSink::Collect(rows) => rows.len(),
            _ => 0,
        }
    }

    /// Deep-clone a checkpointable `Collect`-sink output: the committed rows,
    /// the in-flight row, and the warn latches. `None` when the sink is a
    /// streaming channel or a flattener is installed (their state isn't
    /// snapshottable this simply). For the experimental resumable VM (#47);
    /// the whole-file forward-fill happens later in `Table::from_rows`, so a
    /// Collect snapshot needs no columnar carry.
    #[allow(dead_code)]
    pub(crate) fn snapshot_collect(&self) -> Option<OutputRows> {
        if self.flattener.is_some() {
            return None;
        }
        match &self.sink {
            RowSink::Collect(rows) => Some(OutputRows {
                current: self.current.clone(),
                sink: RowSink::Collect(rows.clone()),
                record_variables: self.record_variables,
                flattener: None,
                arc_frame: None,
                flattened: Vec::new(),
                warned_g91: self.warned_g91,
                call_context: self.call_context.clone(),
                number_blocks: self.number_blocks,
                current_subprogram: self.current_subprogram.clone(),
                seed: self.seed.clone(),
                modal: self.modal.clone(),
                source: self.source.clone(),
                frame_check_line: self.frame_check_line,
            }),
            _ => None,
        }
    }

    /// Return a recycled row to the sink's pool. Used when a single `deliver`
    /// yields more recycled rows than the one the caller can reuse as `current`
    /// (the flattener fans one block out to many rows): the surplus goes back to
    /// the pool instead of being freed, so recycling stays effective on
    /// flattened paths too. A no-op for the non-recycling sinks.
    fn reclaim(&mut self, row: Row) {
        match &mut self.sink {
            RowSink::Batch(sink) => sink.recycle.push(row),
            RowSink::SharedBatch(sink) => sink.lock().expect("batch sink mutex poisoned").recycle.push(row),
            _ => {}
        }
    }

    /// Route a row to the sink, passing it through the flattener first when one
    /// is installed, and returning an emptied row the sink no longer needs
    /// (batch path) so the caller can reuse its allocation as the next
    /// `current`. `None` when nothing is available to recycle.
    fn deliver(&mut self, row: Row) -> Result<Option<Row>, RunError> {
        if let Some(mut flattener) = self.flattener.take() {
            let mut flattened = std::mem::take(&mut self.flattened);
            if let Some(frame) = self.arc_frame.take() {
                flattener
                    .push_framed_arc(row, &mut flattened, frame)
                    .map_err(|error| error.at_run(Cause::Modal))?;
            } else {
                flattener.push(row, &mut flattened);
            }
            self.flattener = Some(flattener);
            // Keep one recycled row for the caller to reuse; hand any others the
            // sink returns this call straight back to the pool so they are not
            // freed (a flattened block delivers many rows in one `deliver`).
            let mut recycled = None;
            let mut result = Ok(());
            for row in flattened.drain(..) {
                if result.is_err() {
                    continue;
                }
                match self.deliver_to_sink(row) {
                    Ok(Some(r)) => {
                        if let Some(prev) = recycled.replace(r) {
                            self.reclaim(prev);
                        }
                    }
                    Ok(None) => {}
                    Err(error) => result = Err(error),
                }
            }
            self.flattened = flattened;
            return result.map(|()| recycled);
        }
        self.deliver_to_sink(row)
    }

    /// Route a finished row to the sink: collected, streamed row-at-a-time, or
    /// fed to the worker-side batch producer.
    fn deliver_to_sink(&mut self, row: Row) -> Result<Option<Row>, RunError> {
        match &mut self.sink {
            RowSink::Collect(rows) => {
                rows.push(row);
                Ok(None)
            }
            // The receiver hung up: the consumer stopped iterating. Abort
            // interpretation instead of running the rest of the program.
            RowSink::Stream(sender) => sender
                .send(row)
                .map(|_| None)
                .map_err(|_| ParsingError::StreamClosed.at_run(Cause::Stream)),
            RowSink::Batch(sink) => sink.accept(row),
            RowSink::SharedBatch(sink) => sink.lock().expect("batch sink mutex poisoned").accept(row),
        }
    }

    /// End the row of the previous block, so that its error precedes one of the next block.
    pub(crate) fn close_row(&mut self) -> Result<(), RunError> {
        self.flush()
    }

    fn flush(&mut self) -> Result<(), RunError> {
        if self.current.cells.is_empty()
            && self.current.variable_changes.is_empty()
            && self.current.frame_events.is_empty()
        {
            return Ok(());
        }
        let mut row = std::mem::take(&mut self.current);
        // Stamped here, not at start: a block that yields no cell stays empty.
        if let Some((path, line)) = self.current_subprogram.take() {
            if !row.cells.is_empty() {
                row.cells.insert(SUBPROGRAM_COLUMN, Value::Str(path));
                row.cells.insert(SUBPROGRAM_LINE_COLUMN, Value::Float(line as f64));
            }
        }
        rekey_g4_dwell(&mut row);
        // Track before seeding: seeded values are start state, not words of this block.
        if let Err(error) = self.modal.track(&row.cells, row.line_no) {
            return Err(self.track_error(&row, error));
        }
        if !self.seed.is_empty() && !row.cells.is_empty() {
            for (key, value) in self.seed.drain(..) {
                if row.cells.get(key).is_none() {
                    row.cells.insert(key, value);
                }
            }
        }
        // G91 is parsed but incremental dimensioning is NOT applied: every
        // axis value is emitted as if absolute, so positions are wrong from
        // this block on. Loud once-per-run warning - never butcher silently.
        if !self.warned_g91 {
            if matches!(row.cells.get("gg14_wp_measure_mode"), Some(Value::Str(code)) if code == "G91") {
                crate::state::emit_warning(format_args!(
                    "Warning [line {}]: G91 incremental dimensioning is not interpreted - axis values are emitted as absolute positions and will be wrong from this block on",
                    row.line_no
                ));
                self.warned_g91 = true;
            }
        }
        // `mem::take` above left `current` as an empty (unallocated) default; if
        // the sink handed back a pooled row, adopt its retained allocation for
        // the next block instead of allocating fresh on the first cell insert.
        if let Some(recycled) = self.deliver(row)? {
            self.current = recycled;
        }
        Ok(())
    }

    /// Begin the row for the block at `line_no`, flushing the previous row.
    pub fn start_row(&mut self, line_no: usize) -> Result<(), RunError> {
        self.flush()?;
        match &self.call_context {
            Some(context) => {
                self.current.line_no = context.call_line;
                self.current_subprogram = Some((context.path.clone(), line_no));
            }
            None => {
                self.current.line_no = line_no;
                self.current_subprogram = None;
            }
        }
        if self.number_blocks {
            return self.number_row(line_no);
        }
        Ok(())
    }

    /// Give the row of the block at `line_no` its `block_id`.
    #[inline(never)]
    fn number_row(&mut self, line_no: usize) -> Result<(), RunError> {
        let first_block = self
            .call_context
            .as_ref()
            .map_or(Some(0), |context| context.first_block);
        // Never a null id: a source without a number is a defect of the run setup.
        let id = first_block
            .zip(line_no.checked_sub(1))
            .and_then(|(first, index)| u32::try_from(index).ok()?.checked_add(first));
        self.current.block_id = Some(id.ok_or_else(|| {
            ParsingError::ParseError {
                message: format!("internal error: line {line_no} of the running source has no block id"),
            }
            .at_run(Cause::Internal)
        })?);
        Ok(())
    }

    /// The row currently being filled. Named after `Vec::last_mut`, which
    /// this type replaced; always `Some`.
    pub fn last_mut(&mut self) -> Option<&mut CellMap> {
        Some(&mut self.current.cells)
    }

    /// Record a variable assignment on the row currently being filled.
    /// Only the streaming iterator consumes variable deltas, so this is a
    /// no-op in collect mode: the batch path keeps pruning variable-only
    /// rows at flush and carries no delta allocations.
    pub fn record_variable_change(&mut self, key: &str, value: f64) {
        if self.record_variables {
            self.current.variable_changes.push((key.to_string(), value));
        }
    }

    /// Cells the first row with output gets where it sets no value itself:
    /// the start state's modal G groups and F.
    pub(crate) fn seed_first_row(&mut self, seed: Vec<(&'static str, Value)>) {
        for (key, value) in &seed {
            match value {
                Value::Str(text) if *key == "T" => self.modal.tool = Some(text.clone()),
                Value::Str(text) if *key == TRANSFORMATION_COLUMN => self.modal.transformation = Some(text.clone()),
                Value::Str(text) if *key == FGROUP_COLUMN => self.modal.fgroup = Some(text.clone()),
                Value::Float(value) if AxisSetting::of_column(key).is_some() => {
                    self.modal.set_axis_setting(key, *value)
                }
                Value::Str(code) => {
                    self.modal.set_group(key, code);
                }
                Value::Float(feed) if *key == "F" => self.modal.feed = Some(*feed),
                _ => {}
            }
        }
        self.seed = seed;
    }

    /// The program text, for the line shown in errors raised at flush time,
    /// and what the modal checks take from the configured axes: the columns
    /// of the channel axes, and whether F is an axis (only then is the feed
    /// checked).
    pub(crate) fn set_source(&mut self, source: crate::interpreter::SourceText, state: &crate::state::State) {
        self.source = Some(source);
        self.modal.check_feed = state.is_axis("F");
        self.modal.motion_axes = state.channel_axis_columns();
    }

    #[cold]
    fn track_error(&self, row: &Row, error: TrackError) -> RunError {
        let preview = self
            .source
            .as_ref()
            .and_then(|source| source.as_str().lines().nth(row.line_no.saturating_sub(1)))
            .unwrap_or("")
            .to_string();
        let place = match (row.cells.get(SUBPROGRAM_COLUMN), row.cells.get(SUBPROGRAM_LINE_COLUMN)) {
            (Some(Value::Str(path)), Some(Value::Float(line))) => format!(" (in subprogram {path}, line {line})"),
            _ => String::new(),
        };
        let missing = match error {
            TrackError::MissingFeed(missing) => missing,
            TrackError::DwellNotAlone => {
                return ParsingError::ParsingContext {
                    line_no: row.line_no,
                    column: None,
                    preview,
                    context: "dwell".to_string(),
                    message: format!("G4 must stand alone in its block{place}, without axis words (manual 3.14.7)"),
                }
                // Which words are axis words is the machine's.
                .at_run(Cause::Machine);
            }
        };
        let reason = match missing.deleted_by {
            Some(code) => format!(
                "the feed type changed to {code} and F was not programmed again (a change of feed unit deletes F)"
            ),
            None => "no feed rate F has been programmed".to_string(),
        };
        ParsingError::FeedNotProgrammed {
            line_no: row.line_no,
            preview,
            message: format!(
                "{} block traverses a path{place}, but {reason}. Program F in this block or before it, \
                 or pass the control's default feed (SD42110 $SC_DEFAULT_FEED) in start (key \"feed\").",
                missing.motion
            ),
        }
        .at_run(Cause::Modal)
    }

    /// As [`OutputRows::finish`], storing the modal state of the last row in
    /// `state` for the final state.
    pub(crate) fn finish_into(mut self, state: &mut crate::state::State) -> Result<Vec<Row>, RunError> {
        self.flush()?;
        // A run that ends on a suppressing block, or without any block, still owes its last
        // frame. It follows the last row, so that row is flushed first.
        self.note_frame_change(state);
        let mut g_groups: Vec<(String, String)> = self
            .modal
            .g_groups
            .iter()
            .map(|(group, code)| (group.to_string(), code.clone()))
            .collect();
        g_groups.sort();
        state.g_groups = g_groups;
        state.feed = self.modal.feed;
        state.tool = self.modal.tool.clone();
        state.transformation = self.modal.transformation.clone();
        state.fgroup = self.modal.fgroup.clone();
        for setting in AxisSetting::ALL {
            let mut values: Vec<(String, f64)> = self
                .modal
                .axis_settings
                .iter()
                .filter_map(|(column, value)| match AxisSetting::of_column(column) {
                    Some((of, axis)) if of == setting => Some((axis.to_string(), *value)),
                    _ => None,
                })
                .collect();
            values.sort_by(|a, b| a.0.cmp(&b.0));
            state.axis_settings[setting] = values;
        }
        let (rows, frame_events) = self.finish_with_events()?;
        if state.ext.include_frame_events {
            state.frame_events = frame_events;
        }
        Ok(rows)
    }

    /// Flush the trailing row and return the collected rows (empty when
    /// streaming).
    #[allow(dead_code)] // tests and the experiments finish without a state
    pub fn finish(self) -> Result<Vec<Row>, RunError> {
        self.finish_with_events().map(|(rows, _)| rows)
    }

    /// As [`finish`](Self::finish), with the frame events a batch sink recorded.
    fn finish_with_events(mut self) -> Result<(Vec<Row>, Option<FrameEvents>), RunError> {
        self.flush()?;
        // A program ending inside a spline still owes its buffered curve.
        if let Some(mut flattener) = self.flattener.take() {
            let mut flattened = Vec::new();
            flattener.finish(&mut flattened);
            for row in flattened {
                self.deliver_to_sink(row)?;
            }
        }
        match self.sink {
            RowSink::Collect(rows) => Ok((rows, None)),
            RowSink::Stream(_) => Ok((Vec::new(), None)),
            // Send the trailing partial batch (the buffered rows since the last
            // full batch), then close the channel by dropping the sender.
            RowSink::Batch(mut sink) => {
                sink.close()?;
                Ok((Vec::new(), Some(sink.frame_events)))
            }
            RowSink::SharedBatch(sink) => {
                let mut sink = sink.lock().expect("batch sink mutex poisoned");
                sink.close()?;
                Ok((Vec::new(), Some(std::mem::take(&mut sink.frame_events))))
            }
        }
    }
}

/// A single typed column. Values are optional: `None` is a null cell.
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    Float(Vec<Option<f64>>),
    Int(Vec<Option<i64>>),
    Str(Vec<Option<String>>),
    /// The G-group columns: a few distinct values, repeated over long runs.
    Dict(DictColumn),
    StrList(Vec<Option<Vec<String>>>),
}

/// A string column stored as one code per row into the batch's distinct
/// values, so filling a modal G-group down a batch writes integers instead of
/// allocating a `String` per row.
#[derive(Debug, Clone, Default)]
pub struct DictColumn {
    /// Distinct values, in order of first appearance in this batch.
    pub values: Vec<String>,
    /// Per row: an index into `values`, or [`DictColumn::NULL`].
    pub codes: Vec<u32>,
}

/// Equal when the cells are equal, whatever order the values were first seen in.
impl PartialEq for DictColumn {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl DictColumn {
    /// The code of a null cell.
    pub const NULL: u32 = u32::MAX;

    pub fn len(&self) -> usize {
        self.codes.len()
    }

    #[allow(dead_code)] // used via the rlib API
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// The value at `row`, `None` for a null cell.
    pub fn get(&self, row: usize) -> Option<&str> {
        self.values.get(self.codes[row] as usize).map(String::as_str)
    }

    /// The column's cells in row order.
    pub fn iter(&self) -> impl Iterator<Item = Option<&str>> + '_ {
        self.codes
            .iter()
            .map(|&code| self.values.get(code as usize).map(String::as_str))
    }

    /// The code for `value`, adding it to `values` when new.
    fn code_for(&mut self, value: &str) -> u32 {
        match self.values.iter().position(|v| v == value) {
            Some(code) => code as u32,
            None => {
                self.values.push(value.to_string());
                (self.values.len() - 1) as u32
            }
        }
    }
}

/// A G-group column as per-row indices into `categories` (its commands in
/// manual order), `None` for a null cell. A value outside `categories` is an
/// error naming the group and the value, never a null.
#[allow(dead_code)] // used by the python-feature bindings, not the bin
pub fn g_group_codes(name: &str, categories: &[&str], column: &Column) -> Result<Vec<Option<u8>>, String> {
    let position = |value: &str| -> Result<u8, String> {
        categories
            .iter()
            .position(|c| *c == value)
            .and_then(|i| u8::try_from(i).ok())
            .ok_or_else(|| {
                format!(
                    "G-group column '{}' got '{}', which is not one of its commands",
                    name, value
                )
            })
    };
    match column {
        Column::Dict(column) => {
            // Map each distinct value once, then translate the per-row codes.
            let remap: Vec<u8> = column.values.iter().map(|v| position(v)).collect::<Result<_, _>>()?;
            Ok(column
                .codes
                .iter()
                .map(|&code| remap.get(code as usize).copied())
                .collect())
        }
        Column::Str(values) => values.iter().map(|v| v.as_deref().map(position).transpose()).collect(),
        other => Err(format!(
            "G-group column '{}' has dtype {}, expected str",
            name,
            other.dtype_name()
        )),
    }
}

impl Column {
    pub fn len(&self) -> usize {
        match self {
            Column::Float(v) => v.len(),
            Column::Int(v) => v.len(),
            Column::Str(v) => v.len(),
            Column::Dict(v) => v.len(),
            Column::StrList(v) => v.len(),
        }
    }

    #[allow(dead_code)] // used via the rlib API
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Name of the dtype as understood by the Python wrapper.
    #[allow(dead_code)] // used by the python-feature bindings, not the bin
    pub fn dtype_name(&self) -> &'static str {
        match self {
            Column::Float(_) => "f64",
            Column::Int(_) => "i64",
            Column::Str(_) | Column::Dict(_) => "str",
            Column::StrList(_) => "list[str]",
        }
    }

    /// Forward-fill null cells with the last non-null value, seeded by the
    /// value carried from the previous batch (`None` for the first / only
    /// batch). Returns the last non-null value after filling - the seed for the
    /// next batch (or the incoming seed unchanged when the batch was all-null).
    /// Passing `None` reproduces the whole-table forward-fill exactly.
    fn forward_fill_seeded(&mut self, seed: Option<Carry>) -> Option<Carry> {
        fn fill<T: Clone>(v: &mut [Option<T>], seed: Option<T>) -> Option<T> {
            let mut last: Option<T> = seed;
            for cell in v.iter_mut() {
                match cell {
                    Some(value) => last = Some(value.clone()),
                    None => *cell = last.clone(),
                }
            }
            last
        }
        match self {
            Column::Float(v) => fill(v, seed.map(Carry::into_float)).map(Carry::Float),
            Column::Int(v) => fill(v, seed.map(Carry::into_int)).map(Carry::Int),
            Column::Str(v) => fill(v, seed.map(Carry::into_str)).map(Carry::Str),
            Column::Dict(column) => {
                let mut last = match seed {
                    Some(seed) => column.code_for(&seed.into_str()),
                    None => DictColumn::NULL,
                };
                for code in column.codes.iter_mut() {
                    if *code == DictColumn::NULL {
                        *code = last;
                    } else {
                        last = *code;
                    }
                }
                column.values.get(last as usize).cloned().map(Carry::Str)
            }
            Column::StrList(v) => fill(v, seed.map(Carry::into_str_list)).map(Carry::StrList),
        }
    }
}

/// A single forward-fill carry value, matching the column type it belongs to.
/// The column a name maps to is stable across batches (`X` is always a float
/// column, `N` always an int column, ...), so the carried value is always read
/// back into the same variant.
#[derive(Debug, Clone)]
enum Carry {
    Float(f64),
    Int(i64),
    Str(String),
    StrList(Vec<String>),
}

impl Carry {
    fn into_float(self) -> f64 {
        match self {
            Carry::Float(v) => v,
            _ => unreachable!("carry type mismatch for a float column"),
        }
    }
    fn into_int(self) -> i64 {
        match self {
            Carry::Int(v) => v,
            _ => unreachable!("carry type mismatch for an int column"),
        }
    }
    fn into_str(self) -> String {
        match self {
            Carry::Str(v) => v,
            _ => unreachable!("carry type mismatch for a str column"),
        }
    }
    fn into_str_list(self) -> Vec<String> {
        match self {
            Carry::StrList(v) => v,
            _ => unreachable!("carry type mismatch for a list column"),
        }
    }
}

/// Ordered collection of named, typed, equal-length columns.
#[derive(Debug, Clone, Default)]
pub struct Table {
    pub columns: Vec<(String, Column)>,
}

/// The dedicated axis columns that get a fixed position in the output.
const KNOWN_AXIS_COLUMNS: &[&str] = &[
    "X", "Y", "Z", "A", "B", "C", "D", "E", "F", "S", "U", "V", "RA1", "RA2", "RA3", "RA4", "RA5", "RA6",
];

/// Text of a numeric tool selection (`T2`, `T=3`) for the string `T` column.
pub(crate) fn tool_number_text(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

/// The call path of the subprogram that produced a row (`OUTER/INNER`); null
/// for main-program rows.
pub const SUBPROGRAM_COLUMN: &str = "subprogram";
/// The line of that row's block inside the innermost subprogram's text.
pub const SUBPROGRAM_LINE_COLUMN: &str = "subprogram_line";

/// The number of runs programmed with `P` on a subprogram call (manual
/// 4.2.3.3); null on rows without one.
pub const CALL_REPETITIONS_COLUMN: &str = "call_repetitions";

/// The kinematic transformation in effect: the last TRAORI, TRANSMIT, TRACYL,
/// TRAANG, TRACON or TRAFOOF call as written. Modal, so forward-filled.
pub const TRANSFORMATION_COLUMN: &str = "transformation";

/// The [`TRANSFORMATION_COLUMN`] value of a call, if it selects or deselects
/// a transformation: uppercased, without whitespace.
pub fn transformation_value(call: &str) -> Option<String> {
    let name = call.split('(').next().unwrap_or("").trim();
    ["TRAORI", "TRANSMIT", "TRACYL", "TRAANG", "TRACON", "TRAFOOF"]
        .iter()
        .any(|kw| kw.eq_ignore_ascii_case(name))
        .then(|| call.split_whitespace().collect::<String>().to_uppercase())
}

pub fn is_string_column(name: &str) -> bool {
    is_dict_column(name)
        || matches!(
            name,
            "T" | "non_returning_function_call" | "comment" | SUBPROGRAM_COLUMN | TRANSFORMATION_COLUMN
        )
}

/// String columns held as per-batch dictionary codes: the G groups and the
/// feed group, which take a few distinct values repeated over long runs.
fn is_dict_column(name: &str) -> bool {
    MODAL_G_GROUPS.contains(&name) || NON_MODAL_G_GROUPS.contains(&name) || name == FGROUP_COLUMN
}

/// Modal feed-group column (`FGROUP(<axes>)`, manual 3.7.1): the channel axes
/// the path feed `F` refers to, comma-separated as programmed, on the block
/// that programs it. `FGROUP()` gives the empty string, which means the
/// machine-data default set; rows before any `FGROUP` are null, which means
/// the same. The interpreter does not know that default, so it never names
/// the axes in it.
pub const FGROUP_COLUMN: &str = "FGROUP";

/// The feed group and the per-axis setting columns (`FGREF[<axis>]`,
/// `ACC[<axis>]`, ...), which are placed together after the axis columns. A
/// setting column exists only for an axis the program sets; null before the
/// first assignment means the control default.
fn is_axis_qualifier_column(name: &str) -> bool {
    name == FGROUP_COLUMN || AxisSetting::of_column(name).is_some()
}

/// Whether a column is forward-filled in the sanitized table: value columns
/// (anything typed numeric by name, except the spline block addresses) and
/// the modal G-group columns. Shared by the batch table and the streaming
/// iterator so both fill identically.
pub fn is_forward_filled_column(name: &str) -> bool {
    let is_value = name != "M"
        && name != NON_MODAL_FEED_COLUMN
        && name != FLATTENED_COLUMN
        && name != DWELL_COLUMN
        && name != SUBPROGRAM_LINE_COLUMN
        && name != CALL_REPETITIONS_COLUMN
        && !is_string_column(name)
        && !BLOCK_ADDRESSES.contains(&name);
    is_value || MODAL_G_GROUPS.contains(&name) || name == FGROUP_COLUMN || name == TRANSFORMATION_COLUMN
}

/// Non-modal feed `FB=` (Axes and spindles 7.4.10): applies to its own block
/// only, so it is never forward-filled.
pub const NON_MODAL_FEED_COLUMN: &str = "FB";

/// Per-block dwell-time column: on a `G4` block the `F` word is the dwell
/// time in seconds (`S` the dwell in spindle revolutions) - a block-local
/// parameter, NOT a feed/speed change. Like the block addresses it is never
/// forward-filled.
pub const DWELL_COLUMN: &str = "dwell";

/// On a G4 block, move the F (or, failing that, S) value out of the modal
/// feed/speed columns into the per-block [`DWELL_COLUMN`]. Without this the
/// dwell time forward-fills as the feed rate (`G4 F0.01` leaves F = 0.01
/// mm/min for every following block until the next real F word), corrupting
/// any downstream time computation.
fn rekey_g4_dwell(row: &mut Row) {
    let is_g4 = matches!(row.cells.get("gg02_wait"), Some(Value::Str(code)) if code == "G4");
    if !is_g4 {
        return;
    }
    // Consume BOTH F and S: whichever is not the dwell value must still not
    // forward-fill into the modal feed/spindle columns.
    let f = row.cells.remove("F");
    let s = row.cells.remove("S");
    if let Some(value) = f.or(s) {
        row.cells.insert(intern_column(DWELL_COLUMN), value);
    }
}

/// Whether a recorded call is `PRESETON(...)` or `PRESETONS(...)`: its row
/// carries new axis values without a movement.
pub(crate) fn is_preset_call(text: &str) -> bool {
    let name = text.split('(').next().unwrap_or("").trim();
    text.contains('(') && (name.eq_ignore_ascii_case("PRESETON") || name.eq_ignore_ascii_case("PRESETONS"))
}

/// Marker column emitted by the curve flattener: `1.0` on rows it generated
/// (intermediate polyline samples), absent on programmed positions - so
/// filtering on null recovers the original toolpath points. Per-row like the
/// block addresses: never forward-filled.
pub const FLATTENED_COLUMN: &str = "flattened";

/// The programmable frame per row (`include_frame`): the rotation `R`
/// row-major and the translation `t` in machine XYZ = R * local XYZ + t.
pub const FRAME_COLUMNS: [&str; 12] = [
    "frame_r11",
    "frame_r12",
    "frame_r13",
    "frame_r21",
    "frame_r22",
    "frame_r23",
    "frame_r31",
    "frame_r32",
    "frame_r33",
    "frame_tx",
    "frame_ty",
    "frame_tz",
];

/// Leading column carrying each output row's 1-based source line number (the
/// `Row::line_no` the streaming path yields). One value per row, never
/// forward-filled and never null; loops and jumps produce repeated /
/// non-monotonic values, exactly matching `nc_to_rows`. Not a cell key, so it
/// sits outside `canonical_order` and is prepended to every batch. Opt-in via
/// the batch/dataframe `include_line_numbers` flag (default off).
pub const LINE_NO_COLUMN: &str = "line_no";

/// Column with the source-map id of each row's line (#163): the main-program
/// line, or the line of the innermost subprogram for a row inside a call.
pub const BLOCK_ID_COLUMN: &str = "block_id";

/// Canonical output-column order over the set of columns present so far:
/// N, modal then non-modal G-group columns, the fixed axis columns, any
/// remaining value columns (e.g. user extra axes) in alphabetical order, the
/// feed group and its reference radii, the spline/arc block addresses, then
/// T, M, function calls and comment. Column
/// names are `&'static str` (constant vocabulary or interned row keys), so the
/// order is comparison-by-content and independent of which `&'static str`
/// instance carries a given name.
fn canonical_order(present: &FxSet<&'static str>) -> Vec<&'static str> {
    let mut ordered: Vec<&'static str> = Vec::new();
    let push_if_present = |name: &'static str, ordered: &mut Vec<&'static str>| {
        if present.contains(name) && !ordered.contains(&name) {
            ordered.push(name);
        }
    };
    push_if_present("N", &mut ordered);
    for &name in MODAL_G_GROUPS.iter().chain(NON_MODAL_G_GROUPS.iter()) {
        push_if_present(name, &mut ordered);
    }
    for &name in KNOWN_AXIS_COLUMNS {
        push_if_present(name, &mut ordered);
    }
    // Any remaining value columns (e.g. user-configured extra axes), in
    // deterministic alphabetical order.
    let mut extra: Vec<&'static str> = present
        .iter()
        .copied()
        .filter(|name| {
            !ordered.contains(name)
                && !BLOCK_ADDRESSES.contains(name)
                && *name != FLATTENED_COLUMN
                && *name != DWELL_COLUMN
                && !is_axis_qualifier_column(name)
                && !matches!(
                    *name,
                    "T" | "M"
                        | "non_returning_function_call"
                        | CALL_REPETITIONS_COLUMN
                        | "comment"
                        | SUBPROGRAM_COLUMN
                        | SUBPROGRAM_LINE_COLUMN
                        | TRANSFORMATION_COLUMN
                )
        })
        .collect();
    extra.sort_unstable();
    ordered.extend(extra);
    // The feed group, its reference radii and the dynamics percentages qualify the axis columns.
    push_if_present(intern_column(FGROUP_COLUMN), &mut ordered);
    for setting in AxisSetting::ALL {
        let mut columns: Vec<&'static str> = present
            .iter()
            .copied()
            .filter(|name| AxisSetting::of_column(name).is_some_and(|(of, _)| of == setting))
            .collect();
        columns.sort_unstable();
        ordered.extend(columns);
    }
    // Block addresses (spline PW/SD/PL) come after the axes.
    for &name in BLOCK_ADDRESSES {
        push_if_present(name, &mut ordered);
    }
    push_if_present(intern_column(DWELL_COLUMN), &mut ordered);
    push_if_present(intern_column(FLATTENED_COLUMN), &mut ordered);
    for name in [
        TRANSFORMATION_COLUMN,
        "T",
        "M",
        "non_returning_function_call",
        CALL_REPETITIONS_COLUMN,
        SUBPROGRAM_COLUMN,
        SUBPROGRAM_LINE_COLUMN,
        "comment",
    ] {
        push_if_present(name, &mut ordered);
    }
    ordered
}

/// Incremental, column-wise output builder. Produces one [`Table`] per batch of
/// rows while carrying forward-fill state and the growing canonical column set
/// across batches, so concatenating the batches reconstructs the whole-file
/// table. A fresh builder handed all rows in a single call reproduces the old
/// whole-table `Table::from_rows` byte-for-byte - which is exactly how
/// `from_rows` is now implemented.
pub struct BatchBuilder {
    disable_forward_fill: bool,
    /// Prepend the `line_no` source-line column to every batch (opt-in).
    emit_line_no: bool,
    /// Put the rows' `block_id` after `line_no` (opt-in).
    pub(crate) emit_block_ids: bool,
    /// Columns seen in any batch so far, in canonical order. Grows monotonically
    /// so a column, once emitted, stays in every later batch (forward-filled or
    /// null), which is what lets the batches concatenate back to the whole
    /// table.
    columns: Vec<&'static str>,
    /// Last carried non-null value per forward-filled column.
    fill: FxMap<&'static str, Carry>,
    /// Position in `columns` of a cell key, by the key's address and length:
    /// rows reuse a few interned key instances, so this skips hashing the
    /// name for every cell. Cleared whenever `columns` changes.
    slots: FxMap<(usize, usize), u32>,
}

impl BatchBuilder {
    pub fn new(disable_forward_fill: bool) -> Self {
        BatchBuilder {
            disable_forward_fill,
            emit_line_no: false,
            emit_block_ids: false,
            columns: Vec::new(),
            fill: FxMap::default(),
            slots: FxMap::default(),
        }
    }

    /// Opt into the leading `line_no` column (default off). Builder-style so
    /// `BatchBuilder::new(..)` stays a stable single-argument constructor for
    /// existing Rust callers.
    pub fn with_line_numbers(mut self, emit_line_no: bool) -> Self {
        self.emit_line_no = emit_line_no;
        self
    }

    /// Opt into the `block_id` column (default off), filled from [`Row::block_id`].
    pub fn with_block_ids(mut self, emit_block_ids: bool) -> Self {
        self.emit_block_ids = emit_block_ids;
        self
    }

    /// Build the [`Table`] for one batch of rows, updating the carried
    /// forward-fill state and canonical column set.
    ///
    /// This is a single row-major pass: each row's cells are dispatched to
    /// their column builder (rows carry only a handful of cells each), instead
    /// of re-scanning every row once per column. The result is byte-identical
    /// to a per-column scan - each column builder pre-fills nulls and only the
    /// cells actually present overwrite them.
    pub fn build_batch(&mut self, rows: &[Row]) -> Table {
        // Skip rows that carry no output values (blocks that only affected
        // internal state, e.g. definitions - their variable_changes are a
        // streaming-only concern). Keep the source line number alongside the
        // cells for when `emit_line_no` is set.
        let block_ids = self.block_ids(rows);
        self.build(
            rows.iter()
                .filter(|r| !r.cells.is_empty())
                .map(|r| (r.line_no, BatchCells::Shared(&r.cells)))
                .collect(),
            block_ids,
        )
    }

    /// As [`build_batch`](Self::build_batch), but moves the cell values out of
    /// `rows` (left empty) instead of cloning their strings.
    pub(crate) fn build_batch_owned(&mut self, rows: &mut [Row]) -> Table {
        let block_ids = self.block_ids(rows);
        self.build(
            rows.iter_mut()
                .filter(|r| !r.cells.is_empty())
                .map(|r| (r.line_no, BatchCells::Owned(&mut r.cells)))
                .collect(),
            block_ids,
        )
    }

    /// The `block_id` column of the rows with output, when the batches carry it.
    fn block_ids(&self, rows: &[Row]) -> Option<Column> {
        let number = |row: &Row| row.block_id.expect("start_row numbers every row of a numbered run");
        self.emit_block_ids.then(|| {
            let kept = rows.iter().filter(|row| !row.cells.is_empty());
            Column::Int(kept.map(|row| Some(i64::from(number(row)))).collect())
        })
    }

    fn build(&mut self, mut kept: Vec<(usize, BatchCells)>, block_ids: Option<Column>) -> Table {
        let height = kept.len();
        // One typed builder per known column, each pre-filled with `height`
        // nulls. A column first seen in this batch gets a builder appended and
        // is moved to its canonical place after the pass.
        let mut names: Vec<&'static str> = self.columns.clone();
        let mut builders: Vec<ColumnBuilder> = names.iter().map(|&name| ColumnBuilder::new(name, height)).collect();

        // Single row-major pass: dispatch each present cell to its column
        // builder. Interning does not guarantee one instance per name, so a
        // key instance not seen before is matched by content once.
        let slots = &mut self.slots;
        for (row_index, (_, cells)) in kept.iter_mut().enumerate() {
            cells.for_each(|key, value| {
                let instance = (key.as_ptr() as usize, key.len());
                let position = match slots.get(&instance) {
                    Some(&position) => position as usize,
                    None => {
                        let position = names.iter().position(|&name| name == key).unwrap_or_else(|| {
                            names.push(key);
                            builders.push(ColumnBuilder::new(key, height));
                            names.len() - 1
                        });
                        slots.insert(instance, position as u32);
                        position
                    }
                };
                builders[position].set(row_index, value);
            });
        }

        if names.len() != self.columns.len() {
            // New columns: grow the canonical set and reorder the builders.
            let present: FxSet<&'static str> = names.iter().copied().collect();
            self.columns = canonical_order(&present);
            let mut by_name: FxMap<&'static str, ColumnBuilder> = names.into_iter().zip(builders).collect();
            builders = self
                .columns
                .iter()
                .map(|name| by_name.remove(name).expect("every present column has a builder"))
                .collect();
            self.slots.clear();
        }

        // Opt-in (default off): the source line number leads every batch, one
        // value per kept row, never null and never forward-filled. It is not a
        // cell key, so it stays out of `self.columns` / `canonical_order` and is
        // simply prepended. Default off keeps the output schema unchanged.
        let extra = usize::from(self.emit_line_no) + usize::from(block_ids.is_some());
        let mut columns: Vec<(String, Column)> = Vec::with_capacity(self.columns.len() + extra);
        if self.emit_line_no {
            let line_no_column = Column::Int(kept.iter().map(|&(line_no, _)| Some(line_no as i64)).collect());
            columns.push((LINE_NO_COLUMN.to_string(), line_no_column));
        }
        if let Some(block_ids) = block_ids {
            columns.push((BLOCK_ID_COLUMN.to_string(), block_ids));
        }
        for (&name, builder) in self.columns.iter().zip(builders) {
            let mut column = builder.into_column();
            // Block addresses (spline PW/SD/PL) are never forward-filled: a
            // point weight applies only to the point it is programmed with.
            if !self.disable_forward_fill && is_forward_filled_column(name) {
                let seed = self.fill.get(name).cloned();
                if let Some(last) = column.forward_fill_seeded(seed) {
                    self.fill.insert(name, last);
                }
            }
            columns.push((name.to_string(), column));
        }
        Table { columns }
    }
}

/// One kept row's cells for [`BatchBuilder::build`]: borrowed (values are
/// cloned) or owned by a row about to be recycled (values are moved out).
enum BatchCells<'a> {
    Shared(&'a CellMap),
    Owned(&'a mut CellMap),
}

impl BatchCells<'_> {
    fn for_each(&mut self, mut f: impl FnMut(&'static str, Value)) {
        match self {
            BatchCells::Shared(cells) => cells.iter().for_each(|(&key, value)| f(key, value.clone())),
            BatchCells::Owned(cells) => cells.drain().for_each(|(key, value)| f(key, value)),
        }
    }
}

/// A typed, null-prefilled column under construction. Mirrors [`Column`] but
/// accepts cells one at a time by row index (`set`), converting each [`Value`]
/// with the same name-based typing rules as the old per-column scan. Empty
/// cells stay the pre-filled `None`.
enum ColumnBuilder {
    Float(Vec<Option<f64>>),
    Int(Vec<Option<i64>>),
    Str(Vec<Option<String>>),
    Dict(DictColumn),
    StrList(Vec<Option<Vec<String>>>),
}

impl ColumnBuilder {
    fn new(name: &str, height: usize) -> Self {
        if name == "N" || name == SUBPROGRAM_LINE_COLUMN || name == CALL_REPETITIONS_COLUMN {
            ColumnBuilder::Int(vec![None; height])
        } else if name == "M" {
            ColumnBuilder::StrList(vec![None; height])
        } else if is_dict_column(name) {
            ColumnBuilder::Dict(DictColumn {
                values: Vec::new(),
                codes: vec![DictColumn::NULL; height],
            })
        } else if is_string_column(name) {
            ColumnBuilder::Str(vec![None; height])
        } else {
            ColumnBuilder::Float(vec![None; height])
        }
    }

    fn set(&mut self, row_index: usize, value: Value) {
        match self {
            ColumnBuilder::Int(column) => {
                // Block numbers: original integer lexeme, float fallback.
                column[row_index] = match value {
                    Value::Str(s) => s
                        .parse::<i64>()
                        .ok()
                        .or_else(|| s.parse::<f64>().ok().map(|v| v as i64)),
                    Value::Float(f) => Some(f as i64),
                    _ => None,
                };
            }
            ColumnBuilder::StrList(column) => {
                column[row_index] = match value {
                    Value::StrList(l) => Some(l),
                    Value::Str(s) => Some(vec![s]),
                    _ => None,
                };
            }
            ColumnBuilder::Str(column) => {
                column[row_index] = match value {
                    Value::Str(s) => Some(s),
                    Value::Float(f) => Some(f.to_string()),
                    _ => None,
                };
            }
            ColumnBuilder::Dict(column) => {
                column.codes[row_index] = match value {
                    Value::Str(s) => column.code_for(&s),
                    Value::Float(f) => column.code_for(&f.to_string()),
                    _ => DictColumn::NULL,
                };
            }
            ColumnBuilder::Float(column) => {
                column[row_index] = match value {
                    Value::Float(f) => Some(f),
                    Value::Str(s) => s.parse::<f64>().ok(),
                    _ => None,
                };
            }
        }
    }

    fn into_column(self) -> Column {
        match self {
            ColumnBuilder::Float(v) => Column::Float(v),
            ColumnBuilder::Int(v) => Column::Int(v),
            ColumnBuilder::Str(v) => Column::Str(v),
            ColumnBuilder::Dict(v) => Column::Dict(v),
            ColumnBuilder::StrList(v) => Column::StrList(v),
        }
    }
}

impl Table {
    /// Build a sanitized table from interpreter rows: typed columns in the
    /// canonical order (N, G-group columns, axes, other value columns, T, M,
    /// function calls, comment), with axis and modal G-group columns
    /// forward-filled unless disabled. Equivalent to a single [`BatchBuilder`]
    /// batch over all rows.
    pub fn from_rows(rows: &[Row], disable_forward_fill: bool) -> Table {
        // The whole-file / CLI path never emits line_no (opt-in, default off).
        // The rows of a numbered run all carry their block id.
        let numbered = rows.first().is_some_and(|row| row.block_id.is_some());
        BatchBuilder::new(disable_forward_fill)
            .with_block_ids(numbered)
            .build_batch(rows)
    }

    pub fn height(&self) -> usize {
        self.columns.first().map_or(0, |(_, c)| c.len())
    }
}

/// Write the table as CSV. List columns (M codes) are exploded: a row with a
/// multi-element list is written as multiple CSV rows, duplicating the other
/// cells, matching the behavior of the previous polars-based writer. Floats
/// are written with three decimals, nulls as empty fields.
pub fn write_csv<W: std::io::Write>(table: &Table, writer: W) -> Result<(), std::io::Error> {
    let mut w = csv::Writer::from_writer(writer);
    w.write_record(table.columns.iter().map(|(name, _)| name.as_str()))?;

    let height = table.height();
    for row in 0..height {
        // How many CSV rows does this table row explode into?
        let copies = table
            .columns
            .iter()
            .map(|(_, c)| match c {
                Column::StrList(v) => v[row].as_ref().map_or(1, |l| l.len().max(1)),
                _ => 1,
            })
            .max()
            .unwrap_or(1);

        for copy in 0..copies {
            let mut record: Vec<String> = Vec::with_capacity(table.columns.len());
            for (_, column) in &table.columns {
                record.push(match column {
                    Column::Float(v) => v[row].map_or(String::new(), |f| format!("{:.3}", f)),
                    Column::Int(v) => v[row].map_or(String::new(), |i| i.to_string()),
                    Column::Str(v) => v[row].clone().unwrap_or_default(),
                    Column::Dict(v) => v.get(row).unwrap_or_default().to_string(),
                    Column::StrList(v) => v[row].as_ref().and_then(|l| l.get(copy)).cloned().unwrap_or_default(),
                });
            }
            w.write_record(&record)?;
        }
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// G-group cells map to their manual-order index; a value outside the group is an error, never a null.
    #[test]
    fn g_group_codes_index_the_manual_order() {
        let categories = crate::modal_groups::g_group_values("gg01_motion").unwrap();
        let mut column = DictColumn::default();
        let g1 = column.code_for("G1");
        let g0 = column.code_for("G0");
        column.codes = vec![g1, DictColumn::NULL, g0, g1];
        let codes = g_group_codes("gg01_motion", categories, &Column::Dict(column)).unwrap();
        assert_eq!(codes, vec![Some(1), None, Some(0), Some(1)]);

        let strings = Column::Str(vec![Some("G2".to_string()), None]);
        assert_eq!(
            g_group_codes("gg01_motion", categories, &strings).unwrap(),
            vec![Some(2), None]
        );

        let mut bad = DictColumn::default();
        bad.codes = vec![bad.code_for("G17")];
        let err = g_group_codes("gg01_motion", categories, &Column::Dict(bad)).unwrap_err();
        assert!(err.contains("gg01_motion") && err.contains("'G17'"), "{err}");
    }

    /// Moving cell values out of recycled rows builds the same batches as
    /// cloning them, forward-fill carry included.
    #[test]
    fn owned_batches_match_borrowed_batches() {
        let mut rows: Vec<Row> = (0..6)
            .map(|i| {
                let mut row = Row {
                    line_no: i + 1,
                    block_id: None,
                    ..Row::default()
                };
                if i != 2 {
                    row.cells.insert(intern_column("X"), Value::Float(i as f64));
                }
                if i % 2 == 0 {
                    row.cells
                        .insert(intern_column("gg01_motion"), Value::Str(format!("G{}", i % 4)));
                }
                if i == 3 {
                    row.cells.insert("M", Value::StrList(vec!["M3".into(), "M8".into()]));
                    row.cells.insert("N", Value::Str("30".into()));
                }
                row
            })
            .collect();
        let mut shared = BatchBuilder::new(false).with_line_numbers(true);
        let mut owned = BatchBuilder::new(false).with_line_numbers(true);
        for batch in rows.chunks_mut(4) {
            let expected = shared.build_batch(batch);
            let got = owned.build_batch_owned(batch);
            assert_eq!(expected.columns, got.columns);
            assert!(batch.iter().all(|row| row.cells.is_empty()));
        }
    }

    /// Text of every cell of a column, `None` for a null.
    fn cell_text(column: &Column) -> Vec<Option<String>> {
        match column {
            Column::Float(v) => v.iter().map(|c| c.map(|f| f.to_string())).collect(),
            Column::Int(v) => v.iter().map(|c| c.map(|i| i.to_string())).collect(),
            Column::Str(v) => v.clone(),
            Column::Dict(v) => v.iter().map(|c| c.map(str::to_string)).collect(),
            Column::StrList(v) => v.iter().map(|c| c.as_ref().map(|l| l.join(" "))).collect(),
        }
    }

    /// Rows where the G-group values change, go missing, and a column (`Y`,
    /// then `gg06_plane_select`) first appears after the first batch.
    fn mixed_rows(count: usize) -> Vec<Row> {
        (0..count)
            .map(|i| {
                let mut row = Row {
                    line_no: i + 1,
                    block_id: None,
                    ..Row::default()
                };
                row.cells.insert(intern_column("X"), Value::Float(i as f64));
                if i % 5 == 1 {
                    row.cells
                        .insert(intern_column("gg01_motion"), Value::Str(format!("G{}", i % 3)));
                }
                if i == 7 {
                    row.cells.insert(intern_column("gg02_wait"), Value::Str("G4".into()));
                }
                if i >= 9 {
                    row.cells.insert(intern_column("Y"), Value::Float(-(i as f64)));
                }
                if i == 13 {
                    row.cells
                        .insert(intern_column("gg06_plane_select"), Value::Str("G18".into()));
                }
                row
            })
            .collect()
    }

    /// Batches of any size concatenate to the whole-table build: G-group
    /// columns carry their value across batch boundaries, and a column that
    /// first appears in a later batch lands in its canonical position.
    #[test]
    fn batches_concatenate_to_the_whole_table() {
        let rows = mixed_rows(20);
        for disable_forward_fill in [false, true] {
            let whole = Table::from_rows(&rows, disable_forward_fill);
            let names: Vec<&str> = whole.columns.iter().map(|(name, _)| name.as_str()).collect();
            assert_eq!(names, ["gg01_motion", "gg06_plane_select", "gg02_wait", "X", "Y"]);
            for batch_size in [1, 3, 4, 7, 20] {
                let mut builder = BatchBuilder::new(disable_forward_fill);
                let mut offset = 0;
                for batch in rows.chunks(batch_size) {
                    let table = builder.build_batch(batch);
                    for (name, column) in &table.columns {
                        let (_, expected) = whole.columns.iter().find(|(n, _)| n == name).unwrap();
                        assert_eq!(
                            cell_text(column),
                            cell_text(expected)[offset..offset + batch.len()],
                            "column {name}, batch size {batch_size}, rows from {offset}"
                        );
                    }
                    // A column absent from this batch is all null in the whole table so far.
                    for (name, expected) in &whole.columns {
                        if !table.columns.iter().any(|(n, _)| n == name) {
                            assert!(cell_text(expected)[..offset + batch.len()].iter().all(Option::is_none));
                        }
                    }
                    offset += batch.len();
                }
            }
        }
    }

    /// G-group columns are dictionary columns: the modal one fills down, the
    /// non-modal one stays on its own row.
    #[test]
    fn g_group_columns_are_dictionary_encoded() {
        let table = Table::from_rows(&mixed_rows(10), false);
        let column = |name: &str| &table.columns.iter().find(|(n, _)| n == name).unwrap().1;
        let Column::Dict(motion) = column("gg01_motion") else {
            panic!("gg01_motion is not a dictionary column");
        };
        assert_eq!(motion.values, ["G1", "G0"]);
        assert_eq!(motion.get(0), None);
        assert_eq!(motion.get(5), Some("G1"));
        assert_eq!(motion.get(6), Some("G0"));
        let Column::Dict(wait) = column("gg02_wait") else {
            panic!("gg02_wait is not a dictionary column");
        };
        assert_eq!(wait.iter().filter(|cell| cell.is_some()).count(), 1);
        assert_eq!(wait.get(7), Some("G4"));
        assert_eq!(column("gg01_motion").dtype_name(), "str");
    }
}

#[cfg(test)]
mod feed_tests {
    use crate::interpreter::nc_to_table;
    use crate::start::{StartInputs, StartState};

    fn run(program: &str, feed: Option<f64>) -> Result<(), crate::errors::ParsingError> {
        let inputs = StartInputs {
            start: feed.map(|feed| StartState {
                feed: Some(feed),
                ..StartState::default()
            }),
            ..StartInputs::default()
        };
        nc_to_table(program, Some(&inputs), None, None, 1000, false, None, false, None).map(|_| ())
    }

    fn missing_on(program: &str) -> usize {
        let error = run(program, None).expect_err(program);
        assert_eq!(error.kind(), "feed_not_programmed", "{error}");
        error.location().unwrap().line
    }

    #[test]
    fn a_path_motion_needs_a_feed() {
        for program in [
            "G1 X1",
            "G2 X1 Y1 I1 J0",
            "G3 X1 Y1 CR=5",
            "CIP X1 Y1",
            "BSPLINE X1\nX2",
            "G1 E5",
        ] {
            assert_eq!(missing_on(program), 1, "{program}");
        }
        assert_eq!(missing_on("G0 X1\nG1 X2\nF100"), 2);
        // The motion is modal: X2 is still a G1 block.
        assert_eq!(missing_on("G1\nX2"), 2);
    }

    #[test]
    fn feed_group_axes_need_the_same_feed() {
        // FGROUP only chooses which axes F refers to (manual 7.2.6): a block
        // moving a synchronized axis or only a rotary axis still needs F.
        assert_eq!(missing_on("FGROUP(X,A)\nG1 A10"), 2);
        assert_eq!(missing_on("FGROUP(X)\nG1 Y10"), 2);
        assert_eq!(missing_on("FGROUP(X,A)\nFGREF[A]=10\nG1 A10"), 3);
        // FGROUP and FGREF move nothing and do not delete F.
        run("G1\nFGROUP(X,A)\nFGREF[A]=10", None).unwrap();
        run("G1 F100 X1\nFGROUP(X,A)\nFGREF[A]=10\nA10", None).unwrap();
    }

    #[test]
    fn rapid_dwell_and_threads_need_no_feed() {
        for program in [
            "G0 X1 Y2",
            "G0 X1\nG4 F2\nG0 X2",
            "G33 Z10 K2",
            "G74 X0",
            "G1 F100 X1",
            "F100\nG1 X1",
            "G1\nM3 S100",
        ] {
            run(program, None).unwrap_or_else(|e| panic!("{program}: {e}"));
        }
        // A dwell F is a time, not a feed.
        assert_eq!(missing_on("G4 F2\nG1 X1"), 2);
    }

    #[test]
    fn the_start_feed_counts_as_programmed() {
        run("G1 X1", Some(500.0)).unwrap();
    }

    #[test]
    fn a_feed_type_change_deletes_the_feed() {
        let line = missing_on("G94 G1 X1 F100\nG95 X2");
        assert_eq!(line, 2);
        let error = run("G94 G1 X1 F100\nG95\nX2", None).unwrap_err();
        assert!(error.to_string().contains("changed to G95"), "{error}");
        for program in [
            "G94 G1 X1 F100\nG95 X2 F0.1",
            "G94 G1 X1 F100\nG94 X2",
            "G94 G1 X1 F100\nG96 S100 F0.2 X2",
        ] {
            run(program, None).unwrap_or_else(|e| panic!("{program}: {e}"));
        }
        // Only a change of unit class deletes F.
        assert_eq!(missing_on("G96 S100 G1 X1 F0.1\nG961\nX2"), 3);
        assert_eq!(missing_on("G94 G1 X1 F100\nG93\nX2"), 3);
        for program in [
            "G95 G1 F0.1 X1\nG96 S100\nX2",
            "G96 S100 G1 F0.1 X1\nG97 S500\nX2",
            "G94 G1 F100 X1\nG942\nX2",
            "G94 G1 F100 X1\nG962\nX2",
        ] {
            run(program, None).unwrap_or_else(|e| panic!("{program}: {e}"));
        }
        // G93 keeps its F from block to block (the manual only recommends a new F).
        run("G93 G1 X1 F2\nX2", None).unwrap();
    }

    #[test]
    fn a_seeded_feed_is_state_and_a_class_change_deletes_it() {
        let inputs = StartInputs {
            start: Some(StartState {
                feed: Some(100.0),
                g_groups: vec![("gg15_feed_type".into(), "G94".into())],
                ..StartState::default()
            }),
            ..StartInputs::default()
        };
        let error = nc_to_table("G95\nG1 X1", Some(&inputs), None, None, 1000, false, None, false, None).unwrap_err();
        assert_eq!(error.kind(), "feed_not_programmed", "{error}");
        assert_eq!(error.location().unwrap().line, 2);
        let error = nc_to_table("G95 G1 X1", Some(&inputs), None, None, 1000, false, None, false, None).unwrap_err();
        assert_eq!(error.location().unwrap().line, 1);
    }

    #[test]
    fn tooth_feed_and_non_modal_feed_count() {
        // The manual's FZ example (Axes and spindles 7.2.1).
        run("G0 X100 Y50\nG1 G95 FZ=0.02\nT3 D1\nM3 S200\nX20", None).unwrap();
        // FZ does not survive a change to a per-minute feed.
        assert_eq!(missing_on("G1 G95 FZ=0.02 X1\nG94 X2"), 2);
        // FB applies to its own block only (7.4.10).
        run("G1 X1 FB=100", None).unwrap();
        assert_eq!(missing_on("G1 X1 FB=100\nX2"), 2);
    }

    #[test]
    fn tapping_needs_a_feed_and_a_dwell_stands_alone() {
        assert_eq!(missing_on("G0 X0\nG63 Z-10 S300"), 2);
        run("G63 Z-10 S300 F600", None).unwrap();
        let error = run("G1 F100 X1\nG1 X2 G4 F2", None).unwrap_err();
        assert!(error.to_string().contains("G4 must stand alone"), "{error}");
        assert_eq!(error.location().unwrap().line, 2);
        run("G1 F100 X1\nG4 F2\nX2", None).unwrap();
    }

    #[test]
    fn a_missing_feed_inside_a_subprogram_names_the_call() {
        let extensions = crate::subprogram::Extensions {
            subprograms: [("MOVE".to_string(), "PROC MOVE\nG1 X5\nM17\n".to_string())].into(),
            ..Default::default()
        };
        let error = crate::interpreter::nc_to_table_with(
            "G0 X0\nMOVE\n",
            None,
            None,
            None,
            1000,
            false,
            None,
            false,
            None,
            extensions,
        )
        .unwrap_err();
        assert_eq!(error.location().unwrap().line, 2);
        assert!(error.to_string().contains("in subprogram MOVE, line 2"), "{error}");
    }
}
