//interpreter.rs
use crate::errors::{Cause, ParsingError, RunError};
use crate::interpret_rules::{interpret_blocks, BlockFlow};
use crate::output::{OutputRows, Row, Table};
use crate::start::StartInputs;
use crate::state::{self, State};
use crate::subprogram::Extensions;
use crate::types::{NCParser, Rule};
use pest::Parser;
use std::collections::HashMap;
use std::sync::Arc;

/// Program text shared between the driver that interprets it and the state's
/// diagnostics, so a run holds a single copy of the source. Converting from a
/// `&str` copies once; an owned `String`, an `Arc<str>` or any other
/// [`SourceText::new`] buffer is shared as is.
#[derive(Clone)]
pub struct SourceText(Arc<dyn AsRef<str> + Send + Sync>);

impl SourceText {
    pub fn new<T: AsRef<str> + Send + Sync + 'static>(text: T) -> Self {
        SourceText(Arc::new(text))
    }

    /// The program text, without a leading byte order mark.
    pub fn as_str(&self) -> &str {
        without_byte_order_mark((*self.0).as_ref())
    }
}

/// `text` without one leading U+FEFF: editors and CAM posts write it as an
/// encoding mark, and it is not part of the program (#141).
pub(crate) fn without_byte_order_mark(text: &str) -> &str {
    text.strip_prefix('\u{FEFF}').unwrap_or(text)
}

impl std::fmt::Debug for SourceText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceText").field("len", &self.as_str().len()).finish()
    }
}

impl From<&str> for SourceText {
    fn from(text: &str) -> Self {
        SourceText(Arc::new(Box::<str>::from(text)))
    }
}

impl From<&String> for SourceText {
    fn from(text: &String) -> Self {
        SourceText::from(text.as_str())
    }
}

impl From<String> for SourceText {
    fn from(text: String) -> Self {
        SourceText::new(text)
    }
}

impl From<Arc<str>> for SourceText {
    fn from(text: Arc<str>) -> Self {
        SourceText::new(text)
    }
}

const DEFAULT_AXIS_IDENTIFIERS: &[&str] = &[
    "N", "X", "Y", "Z", "A", "B", "C", "D", "E", "F", "S", "U", "V", "RA1", "RA2", "RA3", "RA4", "RA5", "RA6",
];

/// Main function: interpret the input program into a sanitized output table.
pub fn nc_to_table(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
    iteration_limit: usize,
    disable_forward_fill: bool,
    axis_index_map: Option<HashMap<String, usize>>, // axis identifier to index mapping
    allow_undefined_variables: bool,
    flatten_tolerance: Option<f64>,
) -> Result<(Table, state::State), ParsingError> {
    nc_to_table_with(
        input,
        inputs,
        axis_identifiers,
        extra_axes,
        iteration_limit,
        disable_forward_fill,
        axis_index_map,
        allow_undefined_variables,
        flatten_tolerance,
        Extensions::default(),
    )
}

/// As [`nc_to_table`], with subprogram texts and an external-variable
/// provider (see [`crate::subprogram`]).
#[allow(clippy::too_many_arguments)]
pub fn nc_to_table_with(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
    iteration_limit: usize,
    disable_forward_fill: bool,
    axis_index_map: Option<HashMap<String, usize>>,
    allow_undefined_variables: bool,
    flatten_tolerance: Option<f64>,
    extensions: Extensions,
) -> Result<(Table, state::State), ParsingError> {
    run_table(
        input.into(),
        inputs,
        axis_identifiers,
        extra_axes,
        iteration_limit,
        disable_forward_fill,
        axis_index_map,
        allow_undefined_variables,
        flatten_tolerance,
        extensions,
    )
    .map_err(ParsingError::from)
}

/// [`nc_to_table_with`], with the origin of its error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_table(
    source: SourceText,
    inputs: Option<&StartInputs>,
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
    iteration_limit: usize,
    disable_forward_fill: bool,
    axis_index_map: Option<HashMap<String, usize>>,
    allow_undefined_variables: bool,
    flatten_tolerance: Option<f64>,
    extensions: Extensions,
) -> Result<(Table, state::State), RunError> {
    let input_error = |error: ParsingError| error.at_run(Cause::Input);
    let options = RunOptions::resolve(
        axis_identifiers,
        extra_axes,
        iteration_limit,
        axis_index_map,
        allow_undefined_variables,
    )
    .map_err(input_error)?;
    let mut state = State::new(options);
    let extensions = extensions.checked().map_err(input_error)?;
    state.ext = crate::subprogram::ExtState::new(extensions, source.as_str()).map_err(input_error)?;
    // Definitions, variables and start are global: applied before the main
    // program opens its own level.
    let seed = apply_inputs(inputs, &mut state).map_err(input_error)?;
    state.ext.begin_main();
    let mut output = OutputRows::collect();
    if state.ext.number_blocks {
        output.number_blocks();
    }
    output.seed_first_row(seed);
    install_flattener(&mut output, &state, flatten_tolerance).map_err(input_error)?;
    output.set_source(source.clone(), &state);
    interpret_source(source, &mut state, &mut output)?;
    let rows = output.finish_into(&mut state)?;

    let table = Table::from_rows(&rows, disable_forward_fill);
    Ok((table, state))
}

/// Apply `definitions`, `variables` and `start`, returning the first-row seed.
fn apply_inputs(inputs: Option<&StartInputs>, state: &mut State) -> Result<crate::start::Seed, ParsingError> {
    match inputs {
        Some(inputs) => inputs.apply(state),
        None => Ok(Vec::new()),
    }
}

/// The options every entry point takes, checked and resolved: the axes by
/// canonical name, `axis_index_map` keyed by them, and the loop limit. A run
/// builds its state only from this value, so no entry point can skip a check,
/// and a caller that starts a worker thread resolves it first and so refuses
/// a bad option before the run starts.
#[derive(Debug, Clone)]
pub struct RunOptions {
    axis_identifiers: Vec<String>,
    iteration_limit: usize,
    axis_index_map: Option<HashMap<String, usize>>,
    allow_undefined_variables: bool,
}

/// The resolved options as `State::new` stores them.
pub(crate) struct ResolvedOptions {
    pub axis_identifiers: Vec<String>,
    pub iteration_limit: usize,
    pub axis_index_map: Option<HashMap<String, usize>>,
    pub allow_undefined_variables: bool,
}

impl RunOptions {
    /// The parts, for `State::new` alone: nothing else may take a state's options apart.
    pub(crate) fn into_parts(self) -> ResolvedOptions {
        ResolvedOptions {
            axis_identifiers: self.axis_identifiers,
            iteration_limit: self.iteration_limit,
            axis_index_map: self.axis_index_map,
            allow_undefined_variables: self.allow_undefined_variables,
        }
    }

    /// Options of a test that names its axes and its loop limit.
    #[cfg(test)]
    pub(crate) fn for_test(axes: &[&str], iteration_limit: usize) -> Self {
        let axes = axes.iter().map(|axis| axis.to_string()).collect();
        Self::resolve(Some(axes), None, iteration_limit, None, false).expect("valid test options")
    }

    /// Check the options; a bad one is an `invalid_input` error.
    pub fn resolve(
        axis_identifiers: Option<Vec<String>>,
        extra_axes: Option<Vec<String>>,
        iteration_limit: usize,
        axis_index_map: Option<HashMap<String, usize>>,
        allow_undefined_variables: bool,
    ) -> Result<Self, ParsingError> {
        // A limit of 0 would stop every loop on its first pass.
        if iteration_limit < 1 {
            return Err(ParsingError::InvalidInput {
                field: "iteration_limit".to_string(),
                message: format!("must be at least 1, got {iteration_limit}"),
            });
        }
        let axis_identifiers = resolve_axis_identifiers(axis_identifiers, extra_axes)?;
        let axis_index_map = axis_index_map
            .map(|map| canonical_axis_index_map(&axis_identifiers, map))
            .transpose()?;
        Ok(RunOptions {
            axis_identifiers,
            iteration_limit,
            axis_index_map,
            allow_undefined_variables,
        })
    }
}

/// The axes of a run by canonical name: the override or the defaults, then
/// the extra axes. A name whose axis is already known counts once, whatever
/// its spelling. A name the grammar cannot read is an `invalid_input` error.
fn resolve_axis_identifiers(
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
) -> Result<Vec<String>, ParsingError> {
    let base = match axis_identifiers {
        Some(names) => names,
        None => DEFAULT_AXIS_IDENTIFIERS.iter().map(|&s| s.to_string()).collect(),
    };
    let configured = base
        .into_iter()
        .map(|name| ("axis_identifiers", name))
        .chain(extra_axes.into_iter().flatten().map(|name| ("extra_axes", name)));
    let mut axes: Vec<String> = Vec::new();
    for (field, name) in configured {
        if !is_identifier(&name) {
            return Err(ParsingError::InvalidInput {
                field: field.to_string(),
                message: format!(
                    "{name:?} cannot be an axis name: a name is ASCII letters, digits and underscores, \
                     and does not start with a digit"
                ),
            });
        }
        let axis = state::canonical_axis_name(&name);
        if !axes.contains(&axis) {
            axes.push(axis);
        }
    }
    Ok(axes)
}

/// Whether `name` has the shape of the grammar's `identifier` rule, the only
/// form in which a program can write an axis name.
fn is_identifier(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// `axis_index_map` keyed by canonical axis name, which is how
/// `State::get_axis_index` looks an axis up. A key that is not an axis, or
/// two keys that name the same axis, is an `invalid_input` error (#170).
fn canonical_axis_index_map(
    axis_identifiers: &[String],
    map: HashMap<String, usize>,
) -> Result<HashMap<String, usize>, ParsingError> {
    let invalid = |message: String| ParsingError::InvalidInput {
        field: "axis_index_map".to_string(),
        message,
    };
    // Sorted, so the key an error names does not depend on hash order.
    let mut entries: Vec<(String, usize)> = map.into_iter().collect();
    entries.sort();
    let mut canonical: HashMap<String, usize> = HashMap::with_capacity(entries.len());
    let mut written: HashMap<String, String> = HashMap::with_capacity(entries.len());
    for (key, index) in entries {
        let axis = state::canonical_axis_name(&key);
        if !axis_identifiers.contains(&axis) {
            return Err(invalid(format!(
                "'{key}' is not an axis; the axes are {} (extend them with extra_axes or axis_identifiers)",
                axis_identifiers.join(", ")
            )));
        }
        if let Some(other) = written.get(&axis) {
            return Err(invalid(format!(
                "'{other}' and '{key}' name the same axis {axis} (axis names are not case-sensitive)"
            )));
        }
        canonical.insert(axis.clone(), index);
        written.insert(axis, key);
    }
    Ok(canonical)
}

/// Install the curve flattener on the output when a tolerance was given
/// (see [`crate::flatten`]): G2/G3 arcs and spline blocks come out as runs
/// of G1 rows sampled within `flatten_tolerance` of the true curve.
fn install_flattener(
    output: &mut OutputRows,
    state: &State,
    flatten_tolerance: Option<f64>,
) -> Result<(), ParsingError> {
    if let Some(tolerance) = flatten_tolerance {
        let mut flattener = crate::flatten::Flattener::new(tolerance, &state.axis_identifiers)?;
        // Seed with the machine positions the state already knows (`start`
        // may have established the start point of the first arc/spline of
        // the main program).
        for axis in state.axes.keys() {
            if let Some(machine_value) = state.get_axis_machine(axis) {
                flattener.seed_position(axis, machine_value);
            }
        }
        output.set_flattener(flattener);
    }
    Ok(())
}

/// Streaming twin of `nc_to_table`: interpret the program pushing each
/// finished `Row` (which carries its own `line_no`) into `sender`, returning
/// the final state. The Python-facing `nc_to_rows` splits each `Row` into the
/// `(line_no, row)` tuple it yields. Blocks on the channel when the consumer is
/// slower than the interpreter; aborts with `StreamClosed` when it hangs up.
/// That hang-up is the supported cancel contract for the Python-facing
/// `nc_to_rows` iterator: dropping it closes this end of the channel, the
/// next send here returns `StreamClosed`, and the thread unwinds promptly
/// instead of running the rest of the program.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // used by the python-feature bindings, not the bin
pub fn nc_to_row_stream(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
    iteration_limit: usize,
    axis_index_map: Option<HashMap<String, usize>>,
    allow_undefined_variables: bool,
    flatten_tolerance: Option<f64>,
    sender: std::sync::mpsc::SyncSender<Row>,
) -> Result<state::State, ParsingError> {
    nc_to_row_stream_with_comment_rows(
        input,
        inputs,
        axis_identifiers,
        extra_axes,
        iteration_limit,
        axis_index_map,
        allow_undefined_variables,
        flatten_tolerance,
        true,
        sender,
    )
}

/// As [`nc_to_row_stream`]; with `comment_rows` false a line that holds only
/// a comment gives no row, as a blank line does.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // used by the python-feature bindings, not the bin
pub fn nc_to_row_stream_with_comment_rows(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
    iteration_limit: usize,
    axis_index_map: Option<HashMap<String, usize>>,
    allow_undefined_variables: bool,
    flatten_tolerance: Option<f64>,
    comment_rows: bool,
    sender: std::sync::mpsc::SyncSender<Row>,
) -> Result<state::State, ParsingError> {
    let options = RunOptions::resolve(
        axis_identifiers,
        extra_axes,
        iteration_limit,
        axis_index_map,
        allow_undefined_variables,
    )?;
    run_row_stream(input, inputs, options, flatten_tolerance, comment_rows, sender)
}

/// The row stream of a run whose options are resolved.
pub(crate) fn run_row_stream(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    options: RunOptions,
    flatten_tolerance: Option<f64>,
    comment_rows: bool,
    sender: std::sync::mpsc::SyncSender<Row>,
) -> Result<state::State, ParsingError> {
    let mut state = State::new(options);
    state.ext.omit_comment_rows = !comment_rows;
    let seed = apply_inputs(inputs, &mut state)?;
    let mut output = OutputRows::stream(sender);
    output.seed_first_row(seed);
    install_flattener(&mut output, &state, flatten_tolerance)?;
    let source: SourceText = input.into();
    output.set_source(source.clone(), &state);
    interpret_source(source, &mut state, &mut output)?;
    output.finish_into(&mut state)?;
    Ok(state)
}

/// Batch-streaming twin of `nc_to_table`: interpret the program building
/// completed columnar batches on this worker thread and pushing each finished
/// [`Table`] into `sender` (every `batch_size` output rows, plus a trailing
/// partial batch). Forward-fill state is carried across batches, so - rows being
/// produced in program order - concatenating the batches reconstructs the
/// whole-file table. Blocks on the channel when the consumer is slower;
/// aborts with `StreamClosed` when the consumer hangs up - the same
/// drop-to-cancel contract as `nc_to_row_stream`, backing the Python-facing
/// `nc_to_batches` iterator.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // used by the python-feature bindings, not the bin
#[allow(clippy::too_many_arguments)]
pub fn nc_to_batch_stream(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
    iteration_limit: usize,
    disable_forward_fill: bool,
    axis_index_map: Option<HashMap<String, usize>>,
    allow_undefined_variables: bool,
    flatten_tolerance: Option<f64>,
    batch_size: usize,
    sender: std::sync::mpsc::SyncSender<Table>,
    include_variables: bool,
    events_sender: std::sync::mpsc::Sender<crate::output::VariableEvents>,
) -> Result<state::State, ParsingError> {
    // Back-compatible entry point: never emits the opt-in line_no column.
    nc_to_batch_stream_with_line_numbers(
        input,
        inputs,
        axis_identifiers,
        extra_axes,
        iteration_limit,
        disable_forward_fill,
        axis_index_map,
        allow_undefined_variables,
        flatten_tolerance,
        batch_size,
        false,
        sender,
        include_variables,
        events_sender,
    )
}

/// As [`nc_to_batch_stream`], but with the opt-in `line_no` column. Separate
/// function so `nc_to_batch_stream`'s signature stays stable for existing Rust
/// callers.
#[allow(clippy::too_many_arguments)]
pub fn nc_to_batch_stream_with_line_numbers(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
    iteration_limit: usize,
    disable_forward_fill: bool,
    axis_index_map: Option<HashMap<String, usize>>,
    allow_undefined_variables: bool,
    flatten_tolerance: Option<f64>,
    batch_size: usize,
    emit_line_no: bool,
    sender: std::sync::mpsc::SyncSender<Table>,
    include_variables: bool,
    events_sender: std::sync::mpsc::Sender<crate::output::VariableEvents>,
) -> Result<state::State, ParsingError> {
    nc_to_batch_stream_with(
        input,
        inputs,
        axis_identifiers,
        extra_axes,
        iteration_limit,
        disable_forward_fill,
        axis_index_map,
        allow_undefined_variables,
        flatten_tolerance,
        batch_size,
        emit_line_no,
        Box::new(move |table| sender.send(table).map_err(|_| ())),
        include_variables,
        events_sender,
        Extensions::default(),
    )
}

/// As [`nc_to_batch_stream_with_line_numbers`], sending each batch through
/// `send` and running with `extensions` (see [`crate::subprogram`]). Before
/// the external-variable provider is called, the rows finished so far are
/// sent as a batch, so the consumer has them when it is asked.
#[allow(clippy::too_many_arguments)]
pub fn nc_to_batch_stream_with(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    axis_identifiers: Option<Vec<String>>,
    extra_axes: Option<Vec<String>>,
    iteration_limit: usize,
    disable_forward_fill: bool,
    axis_index_map: Option<HashMap<String, usize>>,
    allow_undefined_variables: bool,
    flatten_tolerance: Option<f64>,
    batch_size: usize,
    emit_line_no: bool,
    send: crate::output::BatchSend,
    include_variables: bool,
    events_sender: std::sync::mpsc::Sender<crate::output::VariableEvents>,
    extensions: Extensions,
) -> Result<state::State, ParsingError> {
    let options = RunOptions::resolve(
        axis_identifiers,
        extra_axes,
        iteration_limit,
        axis_index_map,
        allow_undefined_variables,
    )?;
    run_batch_stream(
        input,
        inputs,
        options,
        disable_forward_fill,
        flatten_tolerance,
        batch_size,
        emit_line_no,
        send,
        include_variables,
        events_sender,
        extensions.checked()?,
    )
}

/// The batch stream of a run whose options and extensions are checked.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_batch_stream(
    input: impl Into<SourceText>,
    inputs: Option<&StartInputs>,
    options: RunOptions,
    disable_forward_fill: bool,
    flatten_tolerance: Option<f64>,
    batch_size: usize,
    emit_line_no: bool,
    send: crate::output::BatchSend,
    include_variables: bool,
    events_sender: std::sync::mpsc::Sender<crate::output::VariableEvents>,
    extensions: crate::subprogram::CheckedExtensions,
) -> Result<state::State, ParsingError> {
    let mut state = State::new(options);
    let source: SourceText = input.into();
    let defer_rows = extensions.defer_rows;
    let reject_undeclared = extensions.reject_undeclared_assignments;
    let list_undeclared = extensions.include_undeclared_names || reject_undeclared;
    state.ext = crate::subprogram::ExtState::new(extensions, source.as_str())?;
    let seed = apply_inputs(inputs, &mut state)?;
    state.ext.begin_main();
    // After the inputs: definition files and `variables` declare names, they are not checked.
    if list_undeclared {
        state.undeclared = Some(Default::default());
    }
    let mut output = OutputRows::batch_stream_to(
        send,
        batch_size,
        disable_forward_fill,
        include_variables,
        events_sender,
        emit_line_no,
    );
    if state.ext.number_blocks {
        output.number_blocks();
    }
    if state.ext.has_external() && !defer_rows {
        state.ext.flush = output.share_batch_sink();
    }
    output.seed_first_row(seed);
    install_flattener(&mut output, &state, flatten_tolerance)?;
    output.set_source(source.clone(), &state);
    interpret_source(source, &mut state, &mut output)?;
    output.finish_into(&mut state)?;
    // Raised after the last row, so the error names every undeclared name of the run.
    if reject_undeclared {
        if let Some(error) = state.undeclared_error() {
            return Err(error.at_run(Cause::Undeclared).into());
        }
    }
    Ok(state)
}

/// Interpret a file, pushing rows into `output`.
#[cfg(test)]
fn interpret_file(input: &str, state: &mut State, output: &mut OutputRows) -> Result<(), ParsingError> {
    Ok(interpret_source(SourceText::from(input), state, output)?)
}

/// As [`interpret_file`], sharing `source` with the state's diagnostics.
pub(crate) fn interpret_source(source: SourceText, state: &mut State, output: &mut OutputRows) -> Result<(), RunError> {
    let result = run_source(source, state, output);
    // Only the end of the run knows how many were skipped; a run that stops says it too.
    if let Some(warning) = state.skipped_actions.warning() {
        state::emit_warning(format_args!("{warning}"));
    }
    result
}

fn run_source(source: SourceText, state: &mut State, output: &mut OutputRows) -> Result<(), RunError> {
    state.set_source(source.clone());
    let input = source.as_str();

    // Validate control-structure nesting first: a PEG reports an unclosed
    // IF/WHILE at the end of the file; the line scan reports the opener.
    let shape = crate::structure_scan::check_structures(input).map_err(ParsingError::in_text)?;

    // Stage-1 fast path: structure-free programs (all CAM output) are
    // interpreted line by line - trivial lines through the byte decoder,
    // the rest through pest, retaining one line at a time when there are no
    // jumps. NC_STAGE1=0 disables it.
    if !shape.has_block_structures && crate::line_driver::stage1_enabled() {
        return match crate::line_driver::interpret_lines(input, output, state)? {
            BlockFlow::Continue | BlockFlow::EndProgram => Ok(()),
            BlockFlow::Jump(request) => Err(request.into_not_found_error(state)),
        };
    }

    let file = NCParser::parse(Rule::file, input)
        .map_err(|e| {
            let line = error_position(&e).0;
            syntax_error(&e, line, state.get_line(line), "initial file parsing").in_text()
        })?
        .next()
        .ok_or_else(|| {
            ParsingError::ParseError {
                message: "No blocks found".to_string(),
            }
            .at_run(Cause::Internal)
        })?;

    let blocks = file.into_inner().next().ok_or_else(|| {
        ParsingError::ParseError {
            message: "No inner blocks found".to_string(),
        }
        .at_run(Cause::Internal)
    })?;

    // Experimental: the explicit-stack VM (#47) runs the same structured path
    // when NC_VM=1, for differential parity against the recursive walker.
    let flow = if crate::interpret_rules::vm::vm_enabled() {
        crate::interpret_rules::vm::run(blocks.into(), output, state)?
    } else {
        interpret_blocks(blocks.into(), output, state)?
    };
    match flow {
        BlockFlow::Continue | BlockFlow::EndProgram => Ok(()),
        // A jump that no scope could resolve: the destination does not exist
        // in the programmed search direction (alarm 14080 on a real control).
        BlockFlow::Jump(request) => Err(request.into_not_found_error(state)),
    }
}

/// The 1-based (line, column) where a pest parse error starts.
pub(crate) fn error_position(error: &pest::error::Error<Rule>) -> (usize, usize) {
    match &error.line_col {
        pest::error::LineColLocation::Pos(pos) => *pos,
        pest::error::LineColLocation::Span(start, _) => *start,
    }
}

/// The `parse_context` error for a pest parse error on source line `line_no`,
/// whose text is `line`. Every grammar entry point reports through here, so
/// the preview and the details are built in one place.
pub(crate) fn syntax_error(
    error: &pest::error::Error<Rule>,
    line_no: usize,
    line: Option<&str>,
    context: &str,
) -> ParsingError {
    ParsingError::ParsingContext {
        line_no,
        column: Some(error_position(error).1),
        preview: state::line_preview(line),
        context: context.to_string(),
        message: syntax_message(error, line),
    }
}

/// The details of a pest parse error on a line whose text is `line`.
pub(crate) fn syntax_message(error: &pest::error::Error<Rule>, line: Option<&str>) -> String {
    match line {
        Some(line) => with_mark_note(line_parse_message(line, error), line),
        None => describe_parse_error(error),
    }
}

/// `message` with a note when the code of `line` holds a byte order mark.
fn with_mark_note(message: String, line: &str) -> String {
    match byte_order_mark_note(line) {
        Some(note) => format!("{message}. {note}"),
        None => message,
    }
}

/// The 1-based column, in characters, of the first U+FEFF in the code of
/// `line`. A mark inside a string or the comment is text and is not counted.
pub(crate) fn code_byte_order_mark(line: &str) -> Option<usize> {
    let mut in_string = false;
    for (index, c) in line.chars().enumerate() {
        match c {
            '"' => in_string = !in_string,
            ';' if !in_string => return None,
            '\u{FEFF}' if !in_string => return Some(index + 1),
            _ => {}
        }
    }
    None
}

/// Names a U+FEFF in the code of `line`: it has zero width, so the line looks valid when shown (#141).
pub(crate) fn byte_order_mark_note(line: &str) -> Option<String> {
    let column = code_byte_order_mark(line)?;
    Some(format!(
        "The line holds a byte order mark (U+FEFF) at column {column}, a character that is not displayed. \
         Only one mark at the very start of the text is skipped"
    ))
}

/// The message of the parse error `error` on the line `line`: what the line
/// grammar says of that line, so that every driver and the source map word
/// one error alike. `error` words it when the line parses on its own.
fn line_parse_message(line: &str, error: &pest::error::Error<Rule>) -> String {
    let line = line.trim_end_matches(['\r', '\n']);
    match NCParser::parse(Rule::source_line, line) {
        Err(line_error) => line_error_text(line, &line_error),
        Ok(_) => describe_parse_error(error),
    }
}

/// The message of `error`, which parsing `line` as a `source_line` gave, as the source map shows it.
#[cfg_attr(not(test), allow(dead_code))] // The CLI binary has no map.
pub(crate) fn describe_line_error(line: &str, error: &pest::error::Error<Rule>) -> String {
    with_mark_note(line_error_text(line, error), line)
}

fn line_error_text(line: &str, error: &pest::error::Error<Rule>) -> String {
    use pest::error::ErrorVariant;
    // A line that fails at its first character makes pest name only the entry
    // rule; behind a blank it names what may start a line.
    if matches!(&error.variant, ErrorVariant::ParsingError { positives, .. } if positives[..] == [Rule::source_line]) {
        if let Err(indented) = NCParser::parse(Rule::source_line, &format!(" {line}")) {
            return describe_error(&indented, "the end of the line");
        }
    }
    describe_error(error, "the end of the line")
}

/// Turn a pest parse error of a whole text into a human message: the
/// expected-rule set is mapped to user-facing phrasing and deduplicated
/// instead of leaking grammar-internal rule names.
pub(crate) fn describe_parse_error(error: &pest::error::Error<Rule>) -> String {
    describe_error(error, "the end of the program")
}

/// `end` names the end of the parsed text: a line or a program.
fn describe_error(error: &pest::error::Error<Rule>, end: &'static str) -> String {
    use pest::error::ErrorVariant;
    // `X1 ELSE X2` fails deep inside the statement rules ("expected a
    // number" for the E of ELSE); the misplaced keyword is the real cause.
    if let Some((keyword, _)) = crate::structure_scan::misplaced_structure_keyword(error.line()) {
        return crate::structure_scan::misplaced_keyword_message(&keyword);
    }
    if let Some((label, keyword, _)) = crate::structure_scan::labelled_structure_keyword(error.line()) {
        return crate::structure_scan::labelled_structure_message(&label, &keyword);
    }
    match &error.variant {
        ErrorVariant::ParsingError { positives, .. } if !positives.is_empty() => {
            // Every block may hold a synchronized action, which is skipped: not worth offering.
            let positives: Vec<Rule> = positives
                .iter()
                .copied()
                .filter(|rule| !matches!(rule, Rule::synchronized_action | Rule::sync_action_kw | Rule::sync_id))
                .collect();
            let positives = &positives[..];
            if let Some(message) = describe_structure_head_text(error, positives) {
                return message;
            }
            if let Some(message) = describe_trailing_text(error, positives) {
                return message;
            }
            let mut expected: Vec<&'static str> = Vec::new();
            let rules = positives.iter().flat_map(|rule| match rule {
                // concat_operand wraps `string_value | expression`; list its parts
                // so the message names what may actually appear there.
                Rule::concat_operand | Rule::function_arguments => vec![Rule::expression, Rule::string_value],
                // The empty place of an omitted argument is no text to expect.
                Rule::omitted_argument => vec![],
                // Never suggested: the interpreter refuses a block that has one.
                Rule::skip_marker => vec![],
                // Where a line may start, the heads and closers the line
                // grammar lists one by one are the control statements.
                Rule::structure_line
                | Rule::structure_word
                | Rule::block_if_kw
                | Rule::while_kw
                | Rule::for_kw
                | Rule::until_kw
                | Rule::endif_kw
                | Rule::endwhile_kw
                | Rule::endfor_kw
                | Rule::endloop_kw
                    if positives.contains(&Rule::control) =>
                {
                    vec![Rule::control]
                }
                other => vec![*other],
            });
            for rule in rules {
                let description = match rule {
                    Rule::EOI => end,
                    rule => describe_rule(rule),
                };
                if !expected.contains(&description) {
                    expected.push(description);
                }
            }
            format!("expected {}", expected.join(", or "))
        }
        _ => format!("{}", error),
    }
}

/// A block parsed completely but more text follows on the same line, where
/// only a comment or the line end is allowed. In real programs this is a
/// second statement glued onto the first (two DEFs on one line, #58); naming
/// the trailing text makes that visible, where "expected the end of the
/// program" did not.
fn describe_trailing_text(error: &pest::error::Error<Rule>, positives: &[Rule]) -> Option<String> {
    let only_block_terminators = positives
        .iter()
        .all(|rule| matches!(rule, Rule::EOI | Rule::comment | Rule::newline));
    if !only_block_terminators {
        return None;
    }
    let shown = text_from_error_column(error)?;
    Some(format!(
        "unexpected text '{shown}' after a complete block: only a comment (;...) or the end of the line may follow here. If this is a second statement, put it on its own line"
    ))
}

/// Text after a structure head (`WHILE R1<3 X1`, `LOOP X1`, `ELSE X2`): the
/// grammar wants a comment or the line end there, because the keyword stands
/// alone in its block (#84).
fn describe_structure_head_text(error: &pest::error::Error<Rule>, positives: &[Rule]) -> Option<String> {
    if !positives.contains(&Rule::comment) {
        return None;
    }
    let keyword = crate::structure_scan::first_structure_word(error.line())?;
    if !matches!(keyword.as_str(), "WHILE" | "FOR" | "LOOP" | "REPEAT" | "ELSE") {
        return None;
    }
    let shown = text_from_error_column(error)?;
    Some(format!(
        "unexpected text '{shown}' on the {keyword} line: a control-structure keyword stands alone in its block and only a comment (;...) may follow it. If this is a statement of the body, put it on the next line"
    ))
}

/// The rest of the error line from the error column, trimmed and cut to 40
/// characters; None when nothing follows.
fn text_from_error_column(error: &pest::error::Error<Rule>) -> Option<String> {
    let column = match error.line_col {
        pest::error::LineColLocation::Pos((_, col)) | pest::error::LineColLocation::Span((_, col), _) => col,
    };
    let rest: String = error.line().chars().skip(column.saturating_sub(1)).collect();
    let rest = rest.trim();
    if rest.is_empty() {
        return None;
    }
    let shown: String = rest.chars().take(40).collect();
    let ellipsis = if shown.chars().count() < rest.chars().count() {
        "..."
    } else {
        ""
    };
    Some(format!("{shown}{ellipsis}"))
}

/// What the parser expected where `rule` is named. The match lists every
/// rule, so a new grammar rule cannot get the wording of another by default.
fn describe_rule(rule: Rule) -> &'static str {
    match rule {
        Rule::file
        | Rule::single_line
        | Rule::sparse_lines
        | Rule::source_line
        | Rule::blocks
        | Rule::block
        | Rule::block_number_set => "an NC block",
        Rule::newline => "a new line",
        Rule::EOI => "the end of the program",
        Rule::comment => "a comment (;...)",
        Rule::statement => "a statement",
        Rule::axis_word => "an axis word (e.g. X12.5)",
        Rule::variable_single_char => "an axis letter",
        Rule::assignment => "an assignment",
        Rule::assignment_multi => "an array assignment (SET/REP)",
        Rule::axis_increment => "an incremental value IC(...)",
        Rule::expression | Rule::primary => "an expression",
        Rule::value | Rule::number | Rule::integer => "a number",
        Rule::based_integer => "a hexadecimal ('H7F') or binary ('B1001') constant",
        Rule::identifier | Rule::variable | Rule::reserved => "a name",
        Rule::variable_array => "an array element",
        Rule::indices => "array indices",
        Rule::nc_variable => "a $-variable",
        Rule::arith_fun | Rule::arith_fun_name => "an arithmetic function",
        Rule::function_arguments | Rule::function_argument | Rule::argument_slot | Rule::omitted_argument => {
            "function arguments"
        }
        Rule::non_returning_function_call | Rule::call_target | Rule::pcall_kw => "a subprogram call",
        Rule::call_path => "the path of a PCALL",
        Rule::call_repetitions | Rule::call_repetitions_literal => "a repeat count (P...)",
        Rule::string_value | Rule::string | Rule::QUOTE => "a quoted string",
        Rule::string_expression | Rule::concat_operand => "a string concatenation (<<)",
        Rule::tool_selection => "a tool selection (T=\"...\")",
        Rule::definition => "a variable definition (DEF)",
        Rule::data_type => "a data type (REAL/INT/BOOL)",
        Rule::def_attr | Rule::def_attr_word => "an attribute of a definition",
        Rule::proc_header | Rule::proc_kw | Rule::extern_decl | Rule::extern_kw | Rule::redef_decl | Rule::redef_kw => {
            "a declaration (PROC/EXTERN/REDEF)"
        }
        Rule::proc_params | Rule::proc_param | Rule::var_kw => "a parameter of the PROC header",
        Rule::proc_array => "the array bounds of a parameter",
        Rule::proc_attr => "an attribute of the PROC header (SAVE, ...)",
        Rule::return_statement | Rule::ret_kw => "RET",
        Rule::control => "a control statement",
        Rule::condition => "a condition",
        Rule::body_end_kw | Rule::closer_kw | Rule::structure_line_kw => "a control-structure keyword (ELSE/ENDIF/...)",
        Rule::structure_head_kw | Rule::structure_line | Rule::structure_word => "a control-structure keyword",
        Rule::head_end => "the end of the line",
        Rule::relational_operator => "a comparison operator",
        Rule::if_statement | Rule::if_goto_statement | Rule::if_head | Rule::block_if_kw | Rule::if_word => "IF",
        Rule::while_statement | Rule::while_head | Rule::while_kw => "WHILE",
        Rule::for_statement | Rule::for_head | Rule::for_kw => "FOR",
        Rule::repeat_until_statement | Rule::repeat_kw => "REPEAT",
        Rule::loop_statement | Rule::loop_kw => "LOOP",
        Rule::to_kw => "TO",
        Rule::until_line | Rule::until_kw => "UNTIL",
        Rule::else_kw => "ELSE",
        Rule::endif_kw => "ENDIF",
        Rule::endwhile_kw => "ENDWHILE",
        Rule::endfor_kw => "ENDFOR",
        Rule::endloop_kw => "ENDLOOP",
        Rule::skip_marker => "a block skip marker (/)",
        Rule::case_statement | Rule::case_kw => "CASE",
        Rule::case_arm => "a CASE arm (<constant> GOTO...)",
        Rule::case_default | Rule::default_kw => "DEFAULT",
        Rule::of_kw => "OF",
        Rule::goto_statement | Rule::goto_kw => "a jump (GOTO/GOTOF/GOTOB/GOTOC)",
        Rule::gotos_statement => "GOTOS",
        Rule::goto_target => "a jump destination (label or block number)",
        Rule::label_def | Rule::label_name => "a jump label",
        Rule::block_number => "a block number",
        Rule::frame_op | Rule::frame_kw | Rule::frame_g_code => "a frame instruction (TRANS/ROT/...)",
        Rule::frame_chain | Rule::frame_term | Rule::frame_fun => "a frame value (CTRANS/CROT/...)",
        Rule::m_command => "an M code",
        Rule::synchronized_action | Rule::sync_action_kw | Rule::sync_id => "a synchronized action",
        Rule::unseparated_words | Rule::call_shaped | Rule::din_word => "a word",
        Rule::g_command | Rule::g_command_numbered => "a G code",
        Rule::op
        | Rule::op_add
        | Rule::op_sub
        | Rule::op_mul
        | Rule::op_div
        | Rule::op_int_div
        | Rule::op_mod
        | Rule::prefix
        | Rule::neg
        | Rule::not_op
        | Rule::op_and
        | Rule::op_or
        | Rule::op_xor
        | Rule::op_b_and
        | Rule::op_b_or
        | Rule::op_b_xor => "an operator",
        Rule::value_array | Rule::value_repeating | Rule::value_none => "SET/REP values",
        Rule::WHITESPACE => "whitespace",
    }
}

#[cfg(test)]
mod parse_speed {
    // NCParser and pest::Parser arrive via the glob from the parent module's
    // imports; explicit re-imports here would be redundant (though legal -
    // a glob import may be shadowed, only two explicit imports collide).
    use super::*;
    use std::fmt::Write as _;
    use std::time::Instant;

    /// Deterministic pseudo-random generator (LCG) so the benchmark input is
    /// reproducible without pulling in a rand dependency.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn coord(&mut self) -> f64 {
            (self.next() % 2_000_000) as f64 / 1000.0 - 1000.0
        }
    }

    /// Generate a large-format-additive-style flood file: mostly linear moves
    /// in XYZ, sometimes ABC, an E axis, an external axis, occasional modal
    /// G codes, block numbers, comments and spline sections.
    fn generate_flood(lines: usize) -> String {
        let mut rng = Lcg(42);
        let mut out = String::with_capacity(lines * 40);
        out.push_str("; synthetic parse benchmark\nG54 G90 G17\nG1 F2400\nX0 Y0 Z0 E0\n");
        let mut in_spline = false;
        for i in 0..lines {
            let x = rng.coord();
            let y = rng.coord();
            let z = rng.coord();
            match rng.next() % 1000 {
                0..=699 => {
                    let _ = writeln!(out, "X{:.3} Y{:.3} Z{:.3}", x, y, z);
                }
                700..=849 => {
                    let _ = writeln!(out, "X{:.3} Y{:.3} Z{:.3} E{:.3}", x, y, z, rng.coord().abs());
                }
                850..=909 => {
                    let _ = writeln!(out, "G1 X{:.3} Y{:.3} F{}", x, y, 1200 + rng.next() % 4800);
                }
                910..=949 => {
                    let _ = writeln!(
                        out,
                        "X{:.3} Y{:.3} Z{:.3} A{:.3} B{:.3} C{:.3}",
                        x,
                        y,
                        z,
                        rng.coord() / 10.0,
                        rng.coord() / 10.0,
                        rng.coord() / 10.0
                    );
                }
                950..=969 => {
                    let _ = writeln!(out, "X{:.3} Y{:.3} ELX={:.3}", x, y, rng.coord());
                }
                970..=984 => {
                    let _ = writeln!(out, "N{} X{:.3} Y{:.3}", i, x, y);
                }
                985..=994 => {
                    let _ = writeln!(out, "; layer {} progress marker", i);
                }
                _ => {
                    if in_spline {
                        out.push_str("G1\n");
                    } else {
                        out.push_str("BSPLINE\n");
                    }
                    in_spline = !in_spline;
                    let _ = writeln!(out, "X{:.3} Y{:.3} Z{:.3} PW=1.5", x, y, z);
                }
            }
        }
        out.push_str("M30\n");
        out
    }

    /// Not a correctness test: prints parse/interpret throughput for a 1M
    /// line flood file. Run with:
    /// cargo test --release --lib parse_speed -- --ignored --nocapture
    #[test]
    #[ignore = "performance benchmark, run explicitly in release mode"]
    fn parse_speed_1m_lines() {
        let lines = std::env::var("BENCH_LINES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1_000_000usize);
        // BENCH_FILE parses a real program instead of the synthetic flood;
        // BENCH_MODE isolates a single line shape to attribute parse cost.
        if let Ok(path) = std::env::var("BENCH_FILE") {
            let input = std::fs::read_to_string(&path).expect("BENCH_FILE must be readable");
            let lines = input.lines().count();
            println!(
                "input: {} ({} lines, {:.1} MB)",
                path,
                lines,
                input.len() as f64 / 1_048_576.0
            );
            let start = Instant::now();
            let pairs = NCParser::parse(Rule::file, &input).expect("BENCH_FILE must parse");
            let parse_time = start.elapsed();
            println!(
                "pest parse:      {:>8.2?}  ({:.0} klines/s, {:.1} MB/s)",
                parse_time,
                lines as f64 / parse_time.as_secs_f64() / 1000.0,
                input.len() as f64 / 1_048_576.0 / parse_time.as_secs_f64()
            );
            println!("tree pairs: {}", pairs.flatten().count());

            return;
        }
        let input = match std::env::var("BENCH_MODE").as_deref() {
            Ok("xyz") => {
                let mut rng = Lcg(42);
                let mut out = String::with_capacity(lines * 40);
                for _ in 0..lines {
                    let _ = writeln!(out, "X{:.3} Y{:.3} Z{:.3}", rng.coord(), rng.coord(), rng.coord());
                }
                out
            }
            Ok("g1") => {
                let mut rng = Lcg(42);
                let mut out = String::with_capacity(lines * 40);
                for _ in 0..lines {
                    let _ = writeln!(out, "G1 X{:.3} Y{:.3} F2400", rng.coord(), rng.coord());
                }
                out
            }
            Ok("g54") => "G54\n".repeat(lines),
            Ok("elx") => {
                let mut rng = Lcg(42);
                let mut out = String::with_capacity(lines * 40);
                for _ in 0..lines {
                    let _ = writeln!(out, "X{:.3} Y{:.3} ELX={:.3}", rng.coord(), rng.coord(), rng.coord());
                }
                out
            }
            Ok("comment") => "; layer progress marker\n".repeat(lines),
            Ok("bspline") => "BSPLINE\n".repeat(lines),
            _ => generate_flood(lines),
        };
        println!("input: {} lines, {:.1} MB", lines, input.len() as f64 / 1_048_576.0);

        let start = Instant::now();
        let pairs = NCParser::parse(Rule::file, &input).expect("benchmark input must parse");
        let parse_time = start.elapsed();
        println!(
            "pest parse:      {:>8.2?}  ({:.0} klines/s, {:.1} MB/s)",
            parse_time,
            lines as f64 / parse_time.as_secs_f64() / 1000.0,
            input.len() as f64 / 1_048_576.0 / parse_time.as_secs_f64()
        );

        let start = Instant::now();
        let token_count = pairs.flatten().count();
        println!("tree iteration:  {:>8.2?}  ({} pairs)", start.elapsed(), token_count);

        let start = Instant::now();
        let (table, _state) =
            nc_to_table(&input, None, None, None, 10_000, false, None, false, None).expect("interpret");
        println!(
            "full nc_to_table:{:>8.2?}  ({} rows, {} columns)",
            start.elapsed(),
            table.columns.first().map_or(0, |(_, c)| c.len()),
            table.columns.len()
        );
    }
}

#[cfg(test)]
mod interpret_speed {
    use super::*;
    use std::time::Instant;

    /// Times pure interpret+materialize into a collect sink (no CSV, no
    /// python, no table build), plus the whole nc_to_table. Run with:
    /// BENCH_FILE=... cargo test --release --lib interpret_speed -- --ignored --nocapture
    #[test]
    #[ignore = "performance benchmark, run explicitly in release mode"]
    fn interpret_speed_bench() {
        let path = std::env::var("BENCH_FILE").expect("set BENCH_FILE");
        let input = std::fs::read_to_string(&path).expect("readable");
        let lines = input.lines().count();
        println!(
            "input: {} ({} lines, {:.1} MB)",
            path,
            lines,
            input.len() as f64 / 1_048_576.0
        );
        let extra = Some(vec!["ELX".to_string()]);
        let aim = Some(HashMap::from([("E".to_string(), 4usize), ("ELX".to_string(), 5usize)]));

        // interpret + materialize into a Vec<Row> collect sink (no table build)
        let start = Instant::now();
        let mut state = State::new(RunOptions::resolve(None, extra.clone(), 10_000, aim.clone(), true).unwrap());
        let mut output = OutputRows::collect();
        interpret_file(&input, &mut state, &mut output).expect("interpret");
        let rows = output.finish().expect("finish");
        let materialize = start.elapsed();
        println!(
            "interpret+materialize (collect): {:>8.2?}  ({} rows)",
            materialize,
            rows.len()
        );

        let start = Instant::now();
        let _table = Table::from_rows(&rows, false);
        println!("table build:                     {:>8.2?}", start.elapsed());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axis_settings::AxisSetting;
    use crate::output::Column;

    fn interpret(input: &str) -> Table {
        let (table, _state) =
            nc_to_table(input, None, None, None, 10000, false, None, false, None).expect("program should interpret");
        table
    }

    /// Interpret through the batch path with `include_line_numbers` on. A
    /// large batch size keeps small programs to a single batch, so the one
    /// emitted [`Table`] carries the whole program's `line_no` column.
    fn interpret_with_line_numbers(input: &str) -> Table {
        let (tx, rx) = std::sync::mpsc::sync_channel(64);
        let (events_tx, _events_rx) = std::sync::mpsc::channel();
        nc_to_batch_stream_with_line_numbers(
            input, None, None, None, 10000, false, None, false, None, 1_000_000, true, tx, false, events_tx,
        )
        .expect("program should interpret");
        rx.into_iter().next().expect("one batch for a small program")
    }

    fn ints<'a>(table: &'a Table, name: &str) -> &'a [Option<i64>] {
        table
            .columns
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, c)| match c {
                Column::Int(v) => v.as_slice(),
                other => panic!("column {name} is not an int column: {other:?}"),
            })
            .unwrap_or_else(|| panic!("column {name} missing; have {:?}", column_names(table)))
    }

    /// An owned program is shared with the state's diagnostics, not copied.
    #[test]
    fn owned_source_is_shared_with_diagnostics() {
        let program = String::from("G1 X0 Y0 F100\nX10 Y=\n");
        let ptr = program.as_ptr();
        let source = SourceText::from(program);
        assert_eq!(source.as_str().as_ptr(), ptr);
        let mut state = State::new(RunOptions::resolve(None, None, 10000, None, false).unwrap());
        state.set_source(source.clone());
        assert_eq!(state.get_line(2), Some("X10 Y="));
        assert_eq!(state.get_line(2).unwrap().as_ptr(), source.as_str()[14..].as_ptr());
        let err = nc_to_table(
            String::from("G1 X0\nX10 Y=\n"),
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            None,
        )
        .expect_err("a dangling assignment does not parse");
        assert!(err.to_string().contains("X10 Y="), "{err}");
    }

    /// `include_line_numbers` (default off) prepends a `line_no` column: one
    /// 1-based source line per output row, repeated under a loop and
    /// non-monotonic across a jump - matching what `nc_to_rows` yields.
    #[test]
    fn line_no_column_is_opt_in_and_tracks_source_lines() {
        // Default off: the ordinary path never emits a line_no column.
        let table = interpret("G1 X0 Y0 F100\nX10\n");
        assert!(!column_names(&table).contains(&"line_no"));

        // Opt-in: line_no leads the columns and is 1-based.
        let table = interpret_with_line_numbers("G1 X0 Y0 F100\nX10\nX20\n");
        assert_eq!(column_names(&table).first(), Some(&"line_no"));
        assert_eq!(ints(&table, "line_no"), &[Some(1), Some(2), Some(3)]);

        // WHILE loop: the body (line 3) repeats; line 4 assigns a plain
        // variable and emits no output row; line 6 follows the loop.
        let table = interpret_with_line_numbers("R1=0\nWHILE R1<2\nX=R1\nR1=R1+1\nENDWHILE\nX9\n");
        assert_eq!(ints(&table, "line_no"), &[Some(3), Some(3), Some(6)]);

        // GOTO reorders execution: only the source lines that ran appear, in
        // execution order (line 1, then the jump target line 4).
        let table = interpret_with_line_numbers("N10 X1\nGOTOF 40\nN30 X999\nN40 X4\n");
        assert_eq!(ints(&table, "line_no"), &[Some(1), Some(4)]);
    }

    #[test]
    fn a_byte_order_mark_counts_only_in_code() {
        for (line, column) in [
            ("\u{FEFF}G1", Some(1)),
            ("N10 \u{FEFF}IF R1==1", Some(5)),
            ("MSG(\"\u{FEFF}\") \u{FEFF}G1 X1", Some(10)),
            ("MSG(\"a;b\") \u{FEFF}G1", Some(12)),
            ("MSG(\"\u{FEFF}\")", None),
            ("G1 X= ; \u{FEFF}", None),
            ("G1 X1", None),
        ] {
            assert_eq!(code_byte_order_mark(line), column, "{line:?}");
        }
    }

    #[test]
    fn a_leading_byte_order_mark_is_skipped() {
        for program in [
            "G1 X10 F100\nX20\n",
            "R1=0\nWHILE R1<1\nG1 X10 F100\nR1=R1+1\nENDWHILE\nX20\n",
        ] {
            let marked = format!("\u{FEFF}{program}");
            assert_eq!(floats(&interpret(&marked), "X"), floats(&interpret(program), "X"));
        }
        assert!(nc_to_table(
            "G1 X1 F100\n\u{FEFF}X2\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            None
        )
        .is_err());
    }

    fn floats<'a>(table: &'a Table, name: &str) -> &'a [Option<f64>] {
        table
            .columns
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, c)| match c {
                Column::Float(v) => v.as_slice(),
                other => panic!("column {name} is not a float column: {other:?}"),
            })
            .unwrap_or_else(|| panic!("column {name} missing; have {:?}", column_names(table)))
    }

    fn column_names(table: &Table) -> Vec<&str> {
        table.columns.iter().map(|(n, _)| n.as_str()).collect()
    }

    fn strs(table: &Table, name: &str) -> Vec<Option<String>> {
        match &table.columns.iter().find(|(n, _)| n == name).expect("column present").1 {
            Column::Str(v) => v.clone(),
            Column::Dict(v) => v.iter().map(|cell| cell.map(str::to_string)).collect(),
            other => panic!("column {name} is not a str column: {other:?}"),
        }
    }

    /// FGROUP is modal feed-group state, not a subprogram call (#107).
    #[test]
    fn fgroup_is_modal_state() {
        let table = interpret("G1 X0 Y0 F1000\nFGROUP(RA1,ra2, RA3)\nG1 X10\nFGROUP()\nX20\n");
        assert!(!column_names(&table).contains(&"non_returning_function_call"));
        let some = |v: &str| Some(v.to_string());
        assert_eq!(
            strs(&table, "FGROUP"),
            &[None, some("RA1,RA2,RA3"), some("RA1,RA2,RA3"), some(""), some("")]
        );
        assert!(matches!(
            table.columns.iter().find(|(n, _)| n == "FGROUP").unwrap().1,
            Column::Dict(_)
        ));
    }

    /// FGROUP takes channel axis names only.
    #[test]
    fn fgroup_rejects_unknown_axis() {
        let err = nc_to_table("FGROUP(X,Q7)\n", None, None, None, 10000, false, None, false, None)
            .expect_err("Q7 is not an axis");
        assert!(
            matches!(err, ParsingError::UnexpectedAxis { ref axis, .. } if axis == "Q7"),
            "{err:?}"
        );
    }

    /// FGREF[<axis>] is accepted by axis name without an axis_index_map and
    /// forward-filled per axis; it never becomes a variable (#107).
    #[test]
    fn fgref_is_modal_per_axis() {
        let (table, state) = nc_to_table(
            "G1 X0 F100\nFGREF[RA1]=300\nX1\nfgref[a]=360/(2*3.5)\nFGREF[RA1]=R1+10\nX2\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            true,
            None,
        )
        .expect("program should interpret");
        assert_eq!(
            floats(&table, "FGREF[RA1]"),
            &[None, Some(300.0), Some(300.0), Some(300.0), Some(10.0), Some(10.0)]
        );
        let a = floats(&table, "FGREF[A]");
        assert_eq!(a[..3], [None, None, None]);
        assert_eq!(a[3], Some(360.0 / 7.0));
        assert!(!state.symbol_table.keys().any(|k| k.starts_with("FGREF")));
        let names = column_names(&table);
        let fgref_at = names.iter().position(|n| *n == "FGREF[A]").unwrap();
        assert_eq!(names[fgref_at + 1], "FGREF[RA1]");
    }

    /// #170: the map is keyed by canonical axis name whatever case the caller wrote.
    #[test]
    fn axis_index_map_keys_are_canonical_axis_names() {
        let axes = resolve_axis_identifiers(None, Some(vec!["ELX".to_string()])).unwrap();
        let map = |entries: &[(&str, usize)]| entries.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        let canonical = canonical_axis_index_map(&axes, map(&[("x", 1), ("Elx", 4)])).unwrap();
        assert_eq!(canonical, map(&[("X", 1), ("ELX", 4)]));
        assert_eq!(canonical_axis_index_map(&axes, canonical.clone()).unwrap(), canonical);

        let message = |entries: &[(&str, usize)]| {
            let error = canonical_axis_index_map(&axes, map(entries)).unwrap_err();
            assert_eq!(error.kind(), "invalid_input");
            error.to_string()
        };
        assert!(message(&[("AX1", 1)]).contains("'AX1' is not an axis"));
        assert!(message(&[("x", 1), ("X", 2)]).contains("'X' and 'x' name the same axis X"));
    }

    /// The configured axes are canonical once, so every later lookup agrees.
    #[test]
    fn configured_axes_are_canonical_axis_names() {
        let names = |names: &[&str]| Some(names.iter().map(|n| n.to_string()).collect::<Vec<_>>());
        // An axis named again counts once, whatever its spelling.
        assert_eq!(
            resolve_axis_identifiers(names(&["x", "y", "X"]), names(&["elx", "ELX", "Y", "_a1"])).unwrap(),
            ["X", "Y", "ELX", "_A1"]
        );
        let defaults = resolve_axis_identifiers(None, None).unwrap();
        assert_eq!(resolve_axis_identifiers(None, names(&["E", "e"])).unwrap(), defaults);

        for name in ["", " ELX", "ELX\n", "E 1", "X-1", "EL.X", "1X", "straße"] {
            let error = resolve_axis_identifiers(None, names(&[name])).unwrap_err();
            assert_eq!(error.kind(), "invalid_input");
            let expected = format!("Invalid extra_axes: {name:?} cannot be an axis name");
            assert!(error.to_string().starts_with(&expected), "{error}");
        }
        let error = resolve_axis_identifiers(names(&["X", "Y Z"]), None).unwrap_err();
        assert!(error
            .to_string()
            .starts_with("Invalid axis_identifiers: \"Y Z\" cannot"));
    }

    /// An axis_index_map entry no longer turns FGREF into an indexed variable.
    #[test]
    fn fgref_ignores_axis_index_map() {
        let map = HashMap::from([("RA1".to_string(), 1)]);
        let (table, state) = nc_to_table(
            "FGREF[RA1]=300\nX1\n",
            None,
            None,
            None,
            10000,
            false,
            Some(map),
            false,
            None,
        )
        .expect("program should interpret");
        assert_eq!(floats(&table, "FGREF[RA1]"), &[Some(300.0), Some(300.0)]);
        assert!(!state.symbol_table.contains_key("FGREF[1]"));
    }

    #[test]
    fn fgref_rejects_unknown_axis() {
        let err = nc_to_table("FGREF[Q7]=1\n", None, None, None, 10000, false, None, false, None)
            .expect_err("Q7 is not an axis");
        assert!(
            matches!(err, ParsingError::UnexpectedAxis { ref axis, .. } if axis == "Q7"),
            "{err:?}"
        );
    }

    fn run_plain(src: &str) -> Result<(Table, State), ParsingError> {
        nc_to_table(src, None, None, None, 10000, false, None, true, None)
    }

    /// ACC, JERKLIM and VELOLIM are modal per axis like FGREF (#168): one
    /// forward-filled column per command and axis, never a variable.
    #[test]
    fn dynamics_overrides_are_modal_per_axis() {
        let (table, state) = run_plain(
            "X0
JERKLIM[X]=150
X1
acc[ra1]=R1*2+80 VELOLIM[Y]=50
JERKLIM[X]=R1+1
X2
",
        )
        .unwrap();
        assert_eq!(
            floats(&table, "JERKLIM[X]"),
            &[None, Some(150.0), Some(150.0), Some(150.0), Some(1.0), Some(1.0)]
        );
        assert_eq!(
            floats(&table, "ACC[RA1]")[2..],
            [None, Some(80.0), Some(80.0), Some(80.0)]
        );
        assert_eq!(floats(&table, "VELOLIM[Y]")[3..], [Some(50.0), Some(50.0), Some(50.0)]);
        assert!(!state
            .symbol_table
            .keys()
            .any(|k| k.starts_with("ACC") || k.starts_with("JERKLIM") || k.starts_with("VELOLIM")));
        let settings = &state.axis_settings;
        assert_eq!(settings[AxisSetting::Acc], vec![("RA1".to_string(), 80.0)]);
        assert_eq!(settings[AxisSetting::Jerklim], vec![("X".to_string(), 1.0)]);
        assert_eq!(settings[AxisSetting::Velolim], vec![("Y".to_string(), 50.0)]);
        assert!(settings[AxisSetting::Fgref].is_empty());
        let names = column_names(&table);
        let at = names.iter().position(|n| *n == "ACC[RA1]").unwrap();
        assert_eq!(names[at..at + 3], ["ACC[RA1]", "JERKLIM[X]", "VELOLIM[Y]"]);
        // A program that sets none of them gets no such column.
        let (table, _) = run_plain("X0\nFGREF[A]=1\n").unwrap();
        assert_eq!(column_names(&table), ["X", "FGREF[A]"]);
    }

    /// An axis_index_map entry does not turn the overrides into indexed variables.
    #[test]
    fn dynamics_overrides_ignore_axis_index_map() {
        let map = HashMap::from([("X".to_string(), 1)]);
        let (table, state) = nc_to_table(
            "JERKLIM[X]=150 ACC[X]=80 VELOLIM[X]=50\nX1\n",
            None,
            None,
            None,
            10000,
            false,
            Some(map),
            false,
            None,
        )
        .expect("program should interpret");
        for (column, value) in [("JERKLIM[X]", 150.0), ("ACC[X]", 80.0), ("VELOLIM[X]", 50.0)] {
            assert_eq!(floats(&table, column), &[Some(value), Some(value)]);
        }
        assert!(!state.symbol_table.keys().any(|k| k.ends_with("[1]")));
    }

    /// Only a value for a channel axis is a motion: the repeat count of a
    /// call is a number in the row and no axis.
    #[test]
    fn a_repeat_count_is_no_motion() {
        let jerklim_warnings = |src: &str| {
            let (result, warnings) = crate::state::capture_warnings(|| run_plain(src));
            result.unwrap_or_else(|err| panic!("{src}: {err}"));
            warnings
                .into_iter()
                .filter(|warning| warning.contains("JERKLIM[X]=75"))
                .collect::<Vec<_>>()
        };
        let warnings = jerklim_warnings("BRISK JERKLIM[X]=75\nFOO P3\nX1\n");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].starts_with("Warning [line 3]: "), "{warnings:?}");
        assert!(jerklim_warnings("BRISK JERKLIM[X]=75\nFOO P3\n").is_empty());
        // The feed check asks the same question: a call with a repeat count needs no feed.
        nc_to_table("G1\nFOO P3\n", None, None, None, 10000, false, None, false, None).unwrap();
        let error = nc_to_table("G1\nFOO P3 X1\n", None, None, None, 10000, false, None, false, None).unwrap_err();
        assert_eq!(error.kind(), "feed_not_programmed");
    }

    #[test]
    fn dynamics_overrides_check_their_range() {
        for ok in [
            "ACC[X]=1",
            "ACC[X]=200",
            "JERKLIM[X]=1",
            "JERKLIM[X]=200",
            "VELOLIM[X]=1",
            "VELOLIM[X]=100",
        ] {
            run_plain(ok).unwrap_or_else(|err| panic!("{ok}: {err}"));
        }
        for (bad, max) in [
            ("ACC[X]=0", 200),
            ("ACC[X]=201", 200),
            ("JERKLIM[X]=0.5", 200),
            ("JERKLIM[X]=R1+201", 200),
            ("VELOLIM[X]=0", 100),
            ("VELOLIM[X]=101", 100),
            ("ACC[X]=-50", 200),
            // A fraction is refused, not rounded: the manual does not settle the conversion.
            ("ACC[X]=50.5", 200),
            ("JERKLIM[X]=99.9", 200),
            ("VELOLIM[X]=R1+10.25", 100),
            ("ACC[X]=100/3", 200),
        ] {
            let err = run_plain(&format!("X1\n{bad}\n")).expect_err(bad);
            let expected = format!("the percentage must be a whole number from 1 to {max}");
            assert!(
                matches!(&err, ParsingError::ValueOutOfRange { expected: rule, .. } if *rule == expected),
                "{bad}: {err:?}"
            );
            assert_eq!(err.kind(), "value_out_of_range");
            assert_eq!(err.location().unwrap().line, 2, "{bad}");
        }
        // A whole number written or computed as a REAL is accepted.
        let (table, _) = run_plain("ACC[X]=50.0 JERKLIM[X]=0.5*100\nX1").unwrap();
        assert_eq!(floats(&table, "ACC[X]"), &[Some(50.0), Some(50.0)]);
        assert_eq!(floats(&table, "JERKLIM[X]"), &[Some(50.0), Some(50.0)]);
        // Rounding noise of the computation is not a fraction; the whole number is stored.
        let (table, state) = run_plain("R1=0.07\nACC[X]=1.1*100 VELOLIM[X]=0.29*100 JERKLIM[X]=R1*100\nX1").unwrap();
        for (column, value) in [("ACC[X]", 110.0), ("VELOLIM[X]", 29.0), ("JERKLIM[X]", 7.0)] {
            assert_eq!(floats(&table, column).last(), Some(&Some(value)), "{column}");
        }
        assert_eq!(state.axis_settings[AxisSetting::Jerklim], vec![("X".to_string(), 7.0)]);
        // FGREF takes any radius of 0 or more.
        run_plain("FGREF[A]=1000 FGREF[B]=0 FGREF[C]=0.001").unwrap();
        let err = run_plain("X1\nFGREF[A]=-0.5").unwrap_err();
        assert_eq!((err.kind(), err.location().unwrap().line), ("value_out_of_range", 2));
    }

    #[test]
    fn dynamics_overrides_reject_other_forms() {
        let kind_of = |src: &str| {
            let err = run_plain(src).expect_err(src);
            assert_eq!(err.location().map(|at| at.line), Some(1), "{src}: {err}");
            err.kind()
        };
        for src in [
            "ACC[Q7]=50",
            "JERKLIM[F]=50",
            "VELOLIM[N]=50",
            "ACC[1]=50",
            "ACC[X,Y]=50",
            "FGREF[T]=5",
        ] {
            assert_eq!(kind_of(src), "unexpected_axis", "{src}");
        }
        // The message lists the channel axes only, not the addresses N, F, S, D and T.
        let message = run_plain("ACC[Q7]=50").unwrap_err().to_string();
        assert_eq!(
            message,
            "Unexpected axis 'Q7'. Valid axes are: X, Y, Z, A, B, C, E, U, V, RA1, RA2, RA3, RA4, RA5, RA6"
        );
        for src in [
            // Coupling variants (manual 4.14.2.2).
            "ACCLIMA[X]=50",
            "JERKLIMA[X]=50",
            "velolima[X]=50",
            "R1=ACCLIMA[X]",
            // Spindles, for the commands with a spindle form and for those without.
            "ACC[SPI(1)]=50",
            "ACC[S1]=50",
            "ACC[S]=50",
            "VELOLIM[S]=50",
            "VELOLIM[SPI(2)]=50",
            "JERKLIM[S]=50",
            "JERKLIM[S1]=50",
            "JERKLIM[SPI(1)]=50",
            "FGREF[S1]=5",
            // A command without its axis index is no variable, written or read.
            "R1=ACC",
            "X=JERKLIM+1",
            "IF VELOLIMA==1 GOTOF END",
            "R1=FGREF",
            "ACC=50",
            "JERKLIM=IC(5)",
            "VELOLIMA=50",
            "FGREF=\"A\"",
            // Reads.
            "R1=JERKLIM[X]",
            "R1=ACC[X]+1",
            "X=VELOLIM[X]",
            // Array forms.
            "ACC[X]=SET(50,60)",
            "JERKLIM[X]=REP(50)",
        ] {
            assert_eq!(kind_of(src), "unsupported_statement", "{src}");
        }
        // The spindle form with parentheses is no statement of the grammar.
        assert_eq!(kind_of("ACC(S1)=50"), "parse_context");
        let message = run_plain("JERKLIM[S1]=50").unwrap_err().to_string();
        assert!(message.contains("JERKLIM has no spindle form"), "{message}");
        let message = run_plain("ACC[S]=50").unwrap_err().to_string();
        assert!(
            message.contains("Spindles are not modelled. Only ACC[<axis>]"),
            "{message}"
        );
    }

    /// A configured channel axis wins over the spindle reading of its name.
    #[test]
    fn dynamics_overrides_take_a_configured_axis_named_like_a_spindle() {
        let axes = ["X", "Q", "S1", "F", "N"].map(String::from).to_vec();
        let run = |src: &str| nc_to_table(src, None, Some(axes.clone()), None, 10000, false, None, true, None);
        let (table, state) = run("ACC[S1]=5 JERKLIM[S1]=6 VELOLIM[s1]=7 FGREF[S1]=8\nX1").unwrap();
        for (column, value) in [
            ("ACC[S1]", 5.0),
            ("JERKLIM[S1]", 6.0),
            ("VELOLIM[S1]", 7.0),
            ("FGREF[S1]", 8.0),
        ] {
            assert_eq!(floats(&table, column), &[Some(value), Some(value)], "{column}");
        }
        assert_eq!(state.axis_settings[AxisSetting::Acc], vec![("S1".to_string(), 5.0)]);
        // S2 and S are not configured, so they stay spindles; F and N are addresses.
        for (src, kind) in [
            ("ACC[S2]=5", "unsupported_statement"),
            ("ACC[S]=5", "unsupported_statement"),
            ("JERKLIM[SPI(1)]=5", "unsupported_statement"),
            ("ACC[F]=5", "unexpected_axis"),
            ("ACC[Y]=5", "unexpected_axis"),
        ] {
            assert_eq!(run(src).unwrap_err().kind(), kind, "{src}");
        }
        assert_eq!(
            run("ACC[Y]=5").unwrap_err().to_string(),
            "Unexpected axis 'Y'. Valid axes are: X, Q, S1"
        );
    }

    /// A setting is no variable: DEF cannot declare its name and FOR cannot count with it.
    #[test]
    fn dynamics_overrides_are_no_variables() {
        for src in [
            "DEF REAL ACC[X]=50",
            "DEF REAL FGREF[A]=50",
            "DEF REAL ACC[5]",
            "DEF INT JERKLIM",
            "DEF REAL VELOLIM=5",
            "DEF REAL ACCLIMA[2]=SET(1,2)",
            "DEF REAL OK=1, JERKLIMA",
        ] {
            let err = nc_to_table(src, None, None, None, 10000, false, None, true, None).expect_err(src);
            assert_eq!(err.kind(), "reserved_name_used_as_variable", "{src}: {err}");
            assert_eq!(err.location().map(|at| at.line), Some(1), "{src}");
            assert!(err.to_string().contains("names the per-axis setting"), "{err}");
        }
        // A block address keeps its own reason.
        let err = run_plain("DEF REAL PW").unwrap_err();
        assert!(err.to_string().contains("is a reserved block address"), "{err}");
        for (src, what) in [
            ("X0\nFOR ACC[X]=1 TO 3\nX1\nENDFOR", "ACC[X] is a per-axis setting"),
            ("X0\nFOR FGREF[A]=1 TO 3\nX1\nENDFOR", "FGREF[A] is a per-axis setting"),
            ("X0\nFOR Y=1 TO 3\nX1\nENDFOR", "Y is an axis"),
            ("X0\nFOR CR=1 TO 3\nX1\nENDFOR", "CR is a block address"),
        ] {
            let err = run_plain(src).expect_err(src);
            assert_eq!(err.kind(), "unsupported_statement", "{src}: {err}");
            assert_eq!(err.location().map(|at| at.line), Some(2), "{src}");
            assert!(err.to_string().contains(what), "{src}: {err}");
        }
        // An ordinary counter still counts, and a setting may follow it.
        let (table, _) = run_plain("FOR R1=1 TO 3\nACC[X]=R1*10\nX=R1\nENDFOR").unwrap();
        assert_eq!(floats(&table, "ACC[X]").last(), Some(&Some(30.0)));
    }

    /// A synchronized action is skipped whole; none of its words runs.
    #[test]
    fn synchronized_actions_are_skipped() {
        for src in [
            "DO ACC[X]=50",
            "ID=1 DO JERKLIM[X]=50",
            "IDS=2 DO FGREF[A]=5",
            "ID=1 DO R1=5",
            "do R1=5",
            "N10 DO $R1=$AC_TIME",
            "WHEN $AA_IM[X]>5 DO M3",
            "ID=1 WHENEVER $AA_IW[X]>5 DO R1=1",
            "ID=2 EVERY R1==1 DO POS[X]=10",
            "FROM $AA_IW[X]>=5 DO M8",
        ] {
            let (table, state) = run_plain(&format!("R1=1\n{src}\nX2")).expect(src);
            assert_eq!(state.symbol_table.get("R1"), Some(&1.0), "{src}");
            assert!(!column_names(&table).contains(&"M"), "{src}");
            assert_eq!(floats(&table, "X"), [None, Some(2.0)], "{src}");
        }
        let err = run_plain("R1=1\nX1 DO R1=5").expect_err("a word before the action");
        assert_eq!(
            (err.kind(), err.location().map(|at| at.line)),
            ("unsupported_statement", Some(2))
        );
        // The keywords stay usable as variable names, and a block the program never reaches is not refused.
        let (_, state) = run_plain("FROM=3 EVERY=FROM+1\nM30\nDO R1=5").unwrap();
        assert_eq!(state.symbol_table.get("EVERY"), Some(&4.0));
        // A name that only starts like a keyword is an ordinary call.
        run_plain("DOSOMETHING\nWHENCE(1)").unwrap();
    }

    /// $AA_IW[<axis>] / $AA_IM[<axis>] read the interpreted actual position
    /// (work / machine coordinates): the real-world layer loop
    /// `REPEAT ... UNTIL $AA_IW[Z] > H` must terminate instead of reading an
    /// undefined variable stuck at 0.0 until the iteration limit.
    #[test]
    fn actual_position_sysvars_read_axis_state() {
        let run = |src: &str| {
            nc_to_table(src, None, None, None, 10000, false, None, false, None).expect("program should interpret")
        };
        // Layer loop: Z climbs 1 mm per pass until above 4.5.
        let (table, state) = run("G1 X0 Y0 Z0 F100\nREPEAT\nZ=IC(1)\nUNTIL $AA_IW[Z] > 4.5\nM30\n");
        assert_eq!(state.axes["Z"], 5.0);
        assert_eq!(
            floats(&table, "Z"),
            &[
                Some(0.0),
                Some(1.0),
                Some(2.0),
                Some(3.0),
                Some(4.0),
                Some(5.0),
                Some(5.0)
            ]
        );
        // IW is the work coordinate, IM includes the active translation.
        let (_, state) = run("TRANS Z10\nG1 Z5 F100\nR1 = $AA_IW[Z]\nR2 = $AA_IM[Z]\nM30\n");
        assert_eq!(state.symbol_table["R1"], 5.0);
        assert_eq!(state.symbol_table["R2"], 15.0);
    }

    /// A frame instruction holds the machine position and re-derives the
    /// local coordinates: `$AA_IM` keeps its value across a `TRANS` or `ROT`,
    /// `$AA_IW` changes, and the rows agree with both.
    #[test]
    fn frame_instructions_hold_the_machine_position() {
        let run = |src: &str| {
            nc_to_table(src, None, None, None, 10000, false, None, false, None).expect("program should interpret")
        };
        let (_, state) = run("G1 Z5 F100\nTRANS Z10\nR1 = $AA_IW[Z]\nR2 = $AA_IM[Z]\nZ=IC(1)\nR3 = $AA_IM[Z]\nM30\n");
        assert_eq!(state.symbol_table["R1"], -5.0);
        assert_eq!(state.symbol_table["R2"], 5.0);
        assert_eq!(state.symbol_table["R3"], 6.0);
        // ROT Z90 then X2: local Y stays at the re-derived -1, so the machine
        // moves along +Y to (1, 2, 0); the bare ROT holds that point.
        let (table, state) = run("G1 X1 Y0 Z0 F100\nROT Z90\nG1 X2\nROT\nG1 X3\nR1 = $AA_IM[Y]\nM30\n");
        let close = |name: &str, want: &[f64]| {
            let got: Vec<f64> = floats(&table, name).iter().map(|v| v.expect("axis is set")).collect();
            assert_eq!(got.len(), want.len(), "{name}: {got:?}");
            assert!(
                got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9),
                "{name}: {got:?}"
            );
        };
        // Rows: the first G1, X2, X3 and M30 (the frame and R lines emit none).
        close("X", &[1.0, 1.0, 3.0, 3.0]);
        close("Y", &[0.0, 2.0, 2.0, 2.0]);
        assert_eq!(state.symbol_table["R1"], 2.0);
    }

    /// Machine-state boundaries stay loud: reading an actual position before
    /// the axis was ever positioned is an error (warning + 0.0 only under
    /// allow_undefined_variables), and $AA_IW/$AA_IM are read-only.
    #[test]
    fn actual_position_sysvars_boundaries() {
        let err = nc_to_table("R1 = $AA_IW[Z]\n", None, None, None, 10000, false, None, false, None).unwrap_err();
        assert!(format!("{err}").contains("before axis Z has a position"), "got: {err}");
        // With allow_undefined_variables it degrades to a warned 0.0.
        let (_, state) = nc_to_table("R1 = $AA_IW[Z]\n", None, None, None, 10000, false, None, true, None)
            .expect("allow_undefined_variables tolerates the early read");
        assert_eq!(state.symbol_table["R1"], 0.0);
        let err = nc_to_table(
            "G1 Z0 F100\n$AA_IW[Z] = 5\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            None,
        )
        .unwrap_err();
        assert!(format!("{err}").contains("read-only"), "got: {err}");
        // The guard is structural, not textual: whitespace inside the
        // subscript must not sneak the assignment past it.
        let err = nc_to_table(
            "G1 Z0 F100\n$AA_IW[ Z ] = 5\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            None,
        )
        .unwrap_err();
        assert!(format!("{err}").contains("read-only"), "got: {err}");
    }

    /// Logic operators in conditions (manual 4.1.3.2/4.1.3.3): AND/OR/XOR/
    /// NOT link truth values with comparisons at the manual's priorities;
    /// `IF (A == 1 AND B == 1)` is the ubiquitous real-world form.
    #[test]
    fn logic_operators_in_conditions() {
        let run = |src: &str| {
            nc_to_table(src, None, None, None, 10000, false, None, false, None)
                .expect("program should interpret")
                .0
        };
        // The guarded G1 X10 ran iff an X column exists in the output.
        let branch_ran = |src: &str| run(src).columns.iter().any(|(n, _)| n == "X");
        // Parenthesized comparisons joined by AND - both true and one false.
        assert!(branch_ran(
            "R1=1 R2=1\nIF ((R1 == 1) AND (R2 == 1))\nG1 X10 F100\nENDIF\nM30\n"
        ));
        assert!(!branch_ran(
            "R1=1 R2=0\nIF ((R1 == 1) AND (R2 == 1))\nG1 X10 F100\nENDIF\nM30\n"
        ));
        // OR and NOT.
        assert!(branch_ran(
            "R1=0 R2=1\nIF ((R1 == 1) OR (R2 == 1))\nG1 X10 F100\nENDIF\nM30\n"
        ));
        assert!(branch_ran("R1=0\nIF NOT R1\nG1 X10 F100\nENDIF\nM30\n"));
        // XOR.
        assert!(!branch_ran(
            "R1=1 R2=1\nIF ((R1==1) XOR (R2==1))\nG1 X10 F100\nENDIF\nM30\n"
        ));
        assert!(branch_ran(
            "R1=0 R2=1\nIF ((R1==1) XOR (R2==1))\nG1 X10 F100\nENDIF\nM30\n"
        ));
    }

    /// The manual's exact priority table (4.1.3.3): AND (7) binds TIGHTER
    /// than comparisons (11), so `A == 1 AND B == 1` groups as
    /// `(A == (1 AND B)) == 1` - the control's actual (surprising) grouping,
    /// reproduced faithfully rather than the intuitive one.
    #[test]
    fn operator_priorities_match_the_manual() {
        let value_of_r9 = |src: &str| {
            let (_, state) =
                nc_to_table(src, None, None, None, 10000, false, None, false, None).expect("program should interpret");
            state.symbol_table["R9"]
        };
        // A=0, B=0: 1 AND 0 = 0; 0 == 0 = TRUE(1); 1 == 1 = TRUE.
        assert_eq!(value_of_r9("R1=0 R2=0\nR9 = R1 == 1 AND R2 == 1\n"), 1.0);
        // Comparison results are assignable BOOL->REAL (manual example
        // R11=R10>=100).
        assert_eq!(value_of_r9("R10=150\nR9 = R10 >= 100\n"), 1.0);
        assert_eq!(value_of_r9("R10=50\nR9 = R10 >= 100\n"), 0.0);
        // Bit-by-bit operators, tier 4-6: B_AND above B_XOR above B_OR.
        assert_eq!(value_of_r9("R9 = 6 B_AND 3\n"), 2.0);
        assert_eq!(value_of_r9("R9 = 6 B_XOR 3\n"), 5.0);
        assert_eq!(value_of_r9("R9 = 6 B_OR 3\n"), 7.0);
        // AND has higher priority than OR: 1 OR (0 AND 0) = 1.
        assert_eq!(value_of_r9("R9 = 1 OR 0 AND 0\n"), 1.0);
        // Word boundaries: ANDGATE / ORIGIN / DIVISOR / MODAL are variables,
        // not operators followed by trailing names.
        assert_eq!(value_of_r9("ANDGATE=3 ORIGIN=4\nR9 = ANDGATE + ORIGIN\n"), 7.0);
        assert_eq!(value_of_r9("DIVISOR=2 MODAL=3\nR9 = DIVISOR * MODAL\n"), 6.0);
        // DIV/MOD still work word-bounded (and now case-insensitively).
        assert_eq!(value_of_r9("R9 = 7 DIV 2\n"), 3.0);
        assert_eq!(value_of_r9("R9 = 7 mod 2\n"), 1.0);
        // Bit-by-bit operators reject non-integer operands loudly instead of
        // silently truncating (manual 4.1.3.2: CHAR/INT only).
        let err = nc_to_table("R9 = 6.5 B_AND 3\n", None, None, None, 10000, false, None, false, None).unwrap_err();
        assert!(format!("{err}").contains("integer operands"), "got: {err}");
    }

    /// DEF STRING[n] declares string variables (manual 1.3: STRING is a
    /// standard data type): declaration with and without initialization,
    /// plus reassignment, must all parse; strings live outside the numeric
    /// pipeline and never produce output columns.
    #[test]
    fn def_string_variables() {
        let (table, state) = nc_to_table(
            "DEF STRING[28] CALIBRATION_TOOLPATH = \"move_grid_baseline\"\n\
             DEF STRING[200] _LOGFILENAME\n\
             DEF STRING[8] TAG = \"x\", NOTE = \"\"\n\
             _LOGFILENAME = \"LOG_TRACKER.MPF\"\n\
             G1 X0 Y0 F100\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            None,
        )
        .expect("program should interpret");
        assert_eq!(state.string_table["CALIBRATION_TOOLPATH"], "move_grid_baseline");
        assert_eq!(state.string_table["_LOGFILENAME"], "LOG_TRACKER.MPF");
        assert_eq!(state.string_table["TAG"], "x");
        assert_eq!(state.string_table["NOTE"], "");
        assert_eq!(floats(&table, "X").len(), 1);
    }

    /// Writing an individual character into a STRING variable,
    /// `STRING[<index>] = "<char>"` (manual 4.1.4.8): the index is 0-based and
    /// the right-hand side is one character. Real CAM output uses this to
    /// zero-pad a date (`WHILE INDEX(D," ")>0: D[INDEX(D," ")]="0"`); dropping
    /// it silently corrupts generated file names.
    /// Shared by the string-operation tests below: interpret `src` and hand
    /// back the final state, so each test is a one-line assert on
    /// `string_table`/`symbol_table`.
    fn string_state(src: &str) -> State {
        nc_to_table(src, None, None, None, 10000, false, None, false, None)
            .expect("program should interpret")
            .1
    }

    /// Shared by the string-operation error tests: interpret `src` and hand
    /// back the error text.
    fn string_err(src: &str) -> String {
        format!(
            "{}",
            nc_to_table(src, None, None, None, 10000, false, None, false, None).unwrap_err()
        )
    }

    /// STRING[<index>] = "<char>" overwrites one character in place (manual
    /// 4.1.4.8). Index 5 is the `N` in "AXIS N HERE" (0-based: A0 X1 I2 S3 ' '4 N5).
    #[test]
    fn string_char_write_replaces_one_character() {
        let s = string_state("DEF STRING[13] MSG = \"AXIS N HERE\"\nMSG[5] = \"X\"\n");
        assert_eq!(s.string_table["MSG"], "AXIS X HERE");
    }

    /// The base variable name is case-insensitive, like every other identifier.
    #[test]
    fn string_char_write_base_name_is_case_insensitive() {
        let s = string_state("DEF STRING[8] TAG = \"abc\"\ntag[0] = \"Z\"\n");
        assert_eq!(s.string_table["TAG"], "Zbc");
    }

    #[test]
    fn string_char_write_rejects_out_of_range_index() {
        let err = string_err("DEF STRING[3] STR = \"abc\"\nSTR[9] = \"0\"\n");
        assert!(err.contains("out of range"), "got: {err}");
    }

    #[test]
    fn string_char_write_rejects_multi_character_rhs() {
        let err = string_err("DEF STRING[3] STR = \"abc\"\nSTR[0] = \"xy\"\n");
        assert!(err.contains("exactly one character"), "got: {err}");
    }

    #[test]
    fn string_char_write_rejects_empty_rhs() {
        let err = string_err("DEF STRING[3] STR = \"abc\"\nSTR[0] = \"\"\n");
        assert!(err.contains("exactly one character"), "got: {err}");
    }

    #[test]
    fn string_char_write_rejects_non_string_target() {
        let err = string_err("DEF REAL ARR[4]\nARR[1] = \"x\"\n");
        assert!(err.contains("not a STRING variable"), "got: {err}");
    }

    /// Declaring a variable whose name collides with a reserved axis letter is
    /// rejected on a real control. With an initializer present, the collision -
    /// not a downstream value-type error - must be what the user sees.
    #[test]
    fn def_with_string_initializer_reports_axis_name_collision() {
        let err = string_err("DEF STRING[13] S = \"abc\"\n"); // S = spindle
        assert!(err.contains("conflicts with an axis name"), "got: {err}");
    }

    #[test]
    fn def_with_numeric_initializer_reports_axis_name_collision() {
        let err = string_err("DEF REAL X = 5\n");
        assert!(err.contains("conflicts with an axis name"), "got: {err}");
    }

    /// SPRINT's `%<m>d` pads with spaces, right-justified (manual 4.1.4.9), so
    /// a single-digit field leaves a gap - the gap the date-zeroing idiom below
    /// then fills.
    #[test]
    fn sprint_pads_integer_field_with_spaces() {
        let s = string_state("DEF STRING[13] DT\nDT = SPRINT(\"20%2d%2d%2dT%2d%2d\", 24, 5, 29, 13, 31)\n");
        assert_eq!(s.string_table["DT"], "2024 529T1331");
    }

    /// The real CAM idiom this feature exists for: format a date, then replace
    /// every space left by SPRINT's padding with "0".
    #[test]
    fn index_and_char_write_zero_pad_a_sprint_date() {
        let s = string_state(
            "DEF STRING[13] DT\n\
             DT = SPRINT(\"20%2d%2d%2dT%2d%2d\", 24, 5, 29, 13, 31)\n\
             WHILE (INDEX(DT, \" \") > 0)\n  DT[INDEX(DT, \" \")] = \"0\"\nENDWHILE\n",
        );
        assert_eq!(s.string_table["DT"], "20240529T1331");
    }

    /// SUBSTR(<string>, <index>, <length>) is 0-based (manual 4.1.4.7); NUMBER
    /// converts the extracted digits back to a REAL.
    #[test]
    fn substr_and_number_extract_a_date_field() {
        let s = string_state("DEF STRING[13] DT = \"20240529T1331\"\nR1 = NUMBER(SUBSTR(DT, 2, 2))\n");
        assert_eq!(s.symbol_table["R1"], 24.0);
        let s = string_state("DEF STRING[13] DT = \"20240529T1331\"\nR2 = NUMBER(SUBSTR(DT, 2, 6))\n");
        assert_eq!(s.symbol_table["R2"], 240529.0);
    }

    #[test]
    fn strlen_counts_characters() {
        let s = string_state("DEF STRING[13] DT = \"20240529T1331\"\nR3 = STRLEN(DT)\n");
        assert_eq!(s.symbol_table["R3"], 13.0);
    }

    #[test]
    fn index_returns_zero_based_position() {
        let s = string_state("DEF STRING[13] DT = \"20240529T1331\"\nR4 = INDEX(DT, \"T\")\n");
        assert_eq!(s.symbol_table["R4"], 8.0);
    }

    #[test]
    fn index_returns_negative_one_when_not_found() {
        let s = string_state("DEF STRING[13] DT = \"20240529T1331\"\nR5 = INDEX(DT, \"Q\")\n");
        assert_eq!(s.symbol_table["R5"], -1.0);
    }

    #[test]
    fn rindex_searches_from_the_right() {
        let s = string_state("DEF STRING[13] DT = \"20240529T1331\"\nR6 = RINDEX(DT, \"3\")\n");
        assert_eq!(s.symbol_table["R6"], 11.0);
    }

    /// `<<` joins quoted strings and STRING variables into one string.
    #[test]
    fn concat_operator_joins_strings_and_variables() {
        let s = string_state(
            "DEF STRING[13] DT = \"20240529T1331\"\n\
             DEF STRING[100] WF\n\
             WF = \"//NC:/DIR/CAL_\" << DT << \".TXT\"\n",
        );
        assert_eq!(s.string_table["WF"], "//NC:/DIR/CAL_20240529T1331.TXT");
    }

    /// A parenthesized string operand in a `<<` chain - `(DT)` or a
    /// parenthesized function call - must still be recognized as a string, not
    /// misrouted down the numeric path (`primary` allows `"(" ~ expression ~
    /// ")"`, so a variable/function can arrive wrapped in one or more pairs of
    /// parens).
    #[test]
    fn concat_operator_handles_parenthesized_string_operand() {
        let s = string_state(
            "DEF STRING[13] DT = \"20240529T1331\"\nDEF STRING[100] WF\nWF = \"pre_\" << (DT) << \"_post\"\n",
        );
        assert_eq!(s.string_table["WF"], "pre_20240529T1331_post");

        let s = string_state("DEF STRING[100] WF\nWF = \"n=\" << (SUBSTR(\"abcde\", 1, 2))\n");
        assert_eq!(s.string_table["WF"], "n=bc");
    }

    /// `<<` converts an INT to plain form and a REAL to up to 10 decimals with
    /// trailing zeros trimmed (manual 4.1.4.1) - distinct from SPRINT `%F`'s
    /// fixed six decimals.
    #[test]
    fn concat_operator_formats_numbers() {
        let s = string_state(
            "DEF INT IDX = 2\nDEF REAL VAL = 9.654\nDEF STRING[50] MSGS\nMSGS = \"i:\" << IDX << \"/v:\" << VAL\n",
        );
        assert_eq!(s.string_table["MSGS"], "i:2/v:9.654");
    }

    /// SPRINT's `%f`/`%.<n>f` decimal precision and `%s` string insertion.
    #[test]
    fn sprint_supports_precision_and_string_specifiers() {
        let s = string_state("DEF STRING[60] STR\nSTR = SPRINT(\"a=%f b=%.2f c=%s\", 3.5, 3.14159, \"XY\")\n");
        assert_eq!(s.string_table["STR"], "a=3.500000 b=3.14 c=XY");
    }

    /// SUBSTR's two-argument form runs to the end of the string.
    #[test]
    fn substr_two_arg_form_runs_to_the_end() {
        let s = string_state("DEF STRING[8] STR = \"abc\"\nDEF STRING[8] TAIL = SUBSTR(STR, 1)\n");
        assert_eq!(s.string_table["TAIL"], "bc");
    }

    /// A start position past the end of the string yields "" (manual 4.1.4.7).
    #[test]
    fn substr_start_past_end_yields_empty_string() {
        let s = string_state("DEF STRING[8] STR = \"abc\"\nDEF STRING[8] OOB = SUBSTR(STR, 9)\n");
        assert_eq!(s.string_table["OOB"], "");
    }

    /// An over-long length clamps to the end of the string (manual 4.1.4.7).
    #[test]
    fn substr_clamps_an_overlong_length() {
        let s = string_state("DEF STRING[8] STR = \"abc\"\nDEF STRING[8] LONG = SUBSTR(STR, 1, 99)\n");
        assert_eq!(s.string_table["LONG"], "bc");
    }

    #[test]
    fn isnumber_is_a_predicate_for_number() {
        let s = string_state("R7 = ISNUMBER(\"12.5\")\nR8 = ISNUMBER(\"x9\")\n");
        assert_eq!(s.symbol_table["R7"], 1.0);
        assert_eq!(s.symbol_table["R8"], 0.0);
    }

    /// Regression: a quoted string that is only whitespace keeps its content.
    /// The implicit WHITESPACE rule used to eat it, so INDEX(x, " ") never
    /// matched - exactly the space the date-zeroing idiom searches for.
    #[test]
    fn whitespace_only_string_literal_keeps_its_content() {
        let s = string_state("DEF STRING[8] STR = \" X\"\nR9 = INDEX(STR, \" \")\nR10 = STRLEN(STR)\n");
        assert_eq!(s.symbol_table["R9"], 0.0);
        assert_eq!(s.symbol_table["R10"], 2.0);
    }

    /// MATCH searches for a string in a string (manual 4.1.4.6): 0-based
    /// position of the first occurrence, -1 when absent (also when the search
    /// string is longer than the string searched).
    #[test]
    fn match_finds_a_substring_or_returns_minus_one() {
        let s =
            string_state("R1 = MATCH(\"XXAB\", \"AB\")\nR2 = MATCH(\"XXAB\", \"Q\")\nR3 = MATCH(\"AB\", \"ABC\")\n");
        assert_eq!(s.symbol_table["R1"], 2.0);
        assert_eq!(s.symbol_table["R2"], -1.0);
        assert_eq!(s.symbol_table["R3"], -1.0);
    }

    /// MINDEX takes a list of characters and returns the position of the
    /// first character of the string that is in the list; the values are the
    /// manual's own example (4.1.4.6).
    #[test]
    fn mindex_returns_the_first_character_from_the_list() {
        let s = string_state(
            "DEF STRING[30] INP = \"/_N_MPF_DIR/_N_EXECUTE_MPF\"\nR1 = MINDEX(INP, \"M,N,O,P\")\nR2 = MINDEX(INP, \"QWZ\")\n",
        );
        assert_eq!(s.symbol_table["R1"], 2.0);
        assert_eq!(s.symbol_table["R2"], -1.0);
    }

    /// `<<` with no left operand is the implicit conversion to STRING (manual
    /// 4.1.4.1); it and full concatenations are accepted in argument position
    /// (#64).
    #[test]
    fn concat_prefix_form_is_accepted_in_function_arguments() {
        let s = string_state(
            "DEF STRING[8] EXP = \"AB\"\nDEF STRING[8] STR\nR1 = MATCH(\"XXAB\", <<EXP)\nR2 = STRLEN(\"A\" << \"BC\")\nSTR = <<5\n",
        );
        assert_eq!(s.symbol_table["R1"], 2.0);
        assert_eq!(s.symbol_table["R2"], 3.0);
        assert_eq!(s.string_table["STR"], "5");
    }

    /// Regression (#78): every function argument is parsed once. Trying a
    /// `<<` chain before a plain expression, and the argument list re-parsing
    /// its last element, made nested calls cost 4^n; this 24-level call would
    /// not finish. It must evaluate instantly.
    #[test]
    fn deeply_nested_function_calls_parse_in_linear_time() {
        let program = format!("R1 = {}0{}\n", "SIN(".repeat(24), ")".repeat(24));
        let s = string_state(&program);
        assert_eq!(s.symbol_table["R1"], 0.0);
    }

    /// There is no machine-data model: reading an unknown `$`-variable in a
    /// string argument errors with the variable name and the line instead of
    /// silently becoming an empty string.
    #[test]
    fn unknown_system_variable_in_string_argument_names_variable_and_line() {
        let err = string_err("DEF STRING[8] EXP = \"AB\"\nR1 = MATCH($MN_AXCONF_MACHAX_NAME_TAB[0], <<EXP)\n");
        assert!(err.contains("$MN_AXCONF_MACHAX_NAME_TAB[0]"), "got: {err}");
        assert!(err.contains("line 2"), "got: {err}");
    }

    /// A string argument to a numeric function is a type error, not a
    /// silently dropped operand.
    #[test]
    fn string_argument_to_numeric_function_is_a_type_error() {
        let err = string_err("R1 = SIN(\"abc\")\n");
        assert!(err.contains("expected a number"), "got: {err}");
    }

    /// Two statements glued on one line (#58) are rejected with the column
    /// where the second one starts and its text, on both the line and the
    /// whole-file parse paths.
    #[test]
    fn glued_statements_report_where_the_second_one_starts() {
        let line = "DEF REAL POSE[6] = SET(0,-20,-110,0,0,0)DEF INT COUNT = 8";
        let expected_column = line.find(")DEF").expect("fixture") + 2;
        for program in [
            format!("G1 X1\n{line}\nG1 X2\n"),
            format!("G1 X1\n{line}\nIF COUNT == 8\nG1 X2\nENDIF\n"),
        ] {
            let err = nc_to_table(&program, None, None, None, 10000, false, None, false, None).unwrap_err();
            let ParsingError::ParsingContext {
                line_no,
                column,
                message,
                ..
            } = &err
            else {
                panic!("expected a parse error, got {err}");
            };
            assert_eq!((*line_no, *column), (2, Some(expected_column)));
            assert!(
                message.contains("unexpected text 'DEF INT COUNT = 8'"),
                "got: {message}"
            );
            assert!(message.contains("own line"), "got: {message}");
        }
    }

    #[test]
    fn number_on_non_numeric_string_errors_loudly() {
        let err = string_err("R1 = NUMBER(\"abc\")\n");
        assert!(err.contains("not a valid number"), "got: {err}");
    }

    #[test]
    fn sprint_rejects_an_unsupported_conversion() {
        let err = string_err("DEF STRING[8] STRV\nSTRV = SPRINT(\"%g\", 1.5)\n");
        assert!(err.contains("not supported"), "got: {err}");
    }

    #[test]
    fn sprint_rejects_too_few_arguments() {
        let err = string_err("DEF STRING[8] STRV\nSTRV = SPRINT(\"%d%d\", 1)\n");
        assert!(err.contains("more conversions than arguments"), "got: {err}");
    }

    #[test]
    fn string_returning_function_rejected_in_numeric_context() {
        let err = string_err("R1 = 1 + SUBSTR(\"abc\", 0)\n");
        assert!(err.contains("returns a string"), "got: {err}");
    }

    /// User-variable identifiers are case-insensitive (manual 3.3.2: "No
    /// distinction is made between uppercase and lowercase characters"):
    /// a real program declares `lAYER_HEIGHT` (typo) but assigns
    /// `LAYER_HEIGHT` - on the control that is ONE variable, and treating
    /// them as two silently zeroed every layer increment.
    #[test]
    fn variable_identifiers_are_case_insensitive() {
        let (_, state) = nc_to_table(
            "DEF REAL lAYER_HEIGHT\nLAYER_HEIGHT = 4\nR1 = layer_height * 2\nZ_STEP = Layer_Height\nG1 Z=Z_step F100\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            None,
        )
        .expect("program should interpret");
        assert_eq!(state.symbol_table["LAYER_HEIGHT"], 4.0);
        assert_eq!(state.symbol_table["R1"], 8.0);
        assert!(!state.symbol_table.contains_key("lAYER_HEIGHT"));
        assert_eq!(state.axes["Z"], 4.0);
        // $-prefixed system variables normalize the same way.
        let (_, state) = nc_to_table(
            "$AC_MARKER = 7\nR2 = $ac_marker + 1\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            None,
        )
        .expect("program should interpret");
        assert_eq!(state.symbol_table["$AC_MARKER"], 7.0);
        assert_eq!(state.symbol_table["R2"], 8.0);
        assert!(!state.symbol_table.contains_key("$ac_marker"));
    }

    /// Strings must stay out of the numeric pipeline - loudly. Using a
    /// STRING variable in a numeric expression, initializing a STRING with a
    /// number, or a numeric variable with a string are all hard errors, never
    /// a silent 0.0.
    #[test]
    fn string_numeric_boundaries_error_loudly() {
        let run = |src: &str| nc_to_table(src, None, None, None, 10000, false, None, false, None);
        let err = run("DEF STRING[8] NAME = \"abc\"\nX = NAME + 1\n").unwrap_err();
        assert!(format!("{err}").contains("STRING variable"), "got: {err}");
        let err = run("DEF STRING[8] NAME = 5\n").unwrap_err();
        assert!(format!("{err}").contains("initialized with a number"), "got: {err}");
        let err = run("DEF REAL R1 = \"abc\"\n").unwrap_err();
        assert!(format!("{err}").contains("initialized with a string"), "got: {err}");
        let err = run("DEF STRING[8] NAME\nG1 X=\"abc\"\n").unwrap_err();
        assert!(format!("{err}").contains("cannot assign a string"), "got: {err}");
        // Every name has exactly one type: no numeric->string or
        // string->numeric flips after definition.
        let err = run("DEF REAL R_VAL = 1\nR_VAL = \"abc\"\n").unwrap_err();
        assert!(format!("{err}").contains("numeric variable"), "got: {err}");
        let err = run("DEF STRING[8] NAME = \"abc\"\nNAME = 5\n").unwrap_err();
        assert!(format!("{err}").contains("STRING variable"), "got: {err}");
        // A negative declared length must not parse.
        assert!(run("DEF STRING[-1] NAME\n").is_err());
    }

    /// The interpolation parameters I/J/K (arc-centre offsets) and the CR
    /// radius form must be emitted on the arc block that programs them and be
    /// absent (null) on ordinary linear blocks - never silently dropped and
    /// never forward-filled.
    #[test]
    fn arc_centre_offsets_are_emitted_per_block() {
        // Rows: 0 G1, 1 G2(I/J), 2 G1, 3 G3(I/J), 4 G2(helical I/J/K), 5 G1.
        let table = interpret(
            "G1 X0 Y0 Z0 F1000\n\
             G2 X100 Y0 I50 J0\n\
             G1 X100 Y50\n\
             G3 X0 Y50 I-50 J0\n\
             G2 X0 Y0 Z10 I0 J-25 K5\n\
             G1 X60 Y60\n",
        );

        assert_eq!(
            floats(&table, "I"),
            &[None, Some(50.0), None, Some(-50.0), Some(0.0), None]
        );
        assert_eq!(
            floats(&table, "J"),
            &[None, Some(0.0), None, Some(0.0), Some(-25.0), None]
        );
        assert_eq!(floats(&table, "K"), &[None, None, None, None, Some(5.0), None]);

        // Axes are still forward-filled; the arc offsets are not.
        assert_eq!(floats(&table, "X").last().unwrap(), &Some(60.0));
    }

    /// F on a G4 block is the dwell time in seconds, not a feed change: it
    /// must land in the per-block `dwell` column and leave the modal F
    /// column untouched (no forward-fill pollution).
    #[test]
    fn g4_dwell_does_not_pollute_feed() {
        let table = interpret(
            "G1 X0 Y0 F1000\n\
             G4 F0.01\n\
             G1 X10 Y0\n",
        );
        assert_eq!(floats(&table, "F"), &[Some(1000.0), Some(1000.0), Some(1000.0)]);
        assert_eq!(floats(&table, "dwell"), &[None, Some(0.01), None]);
    }

    /// The NC language is case-insensitive: lowercase axis words are axis
    /// words (not silently-swallowed subprogram calls), and G/M values are
    /// normalized to uppercase in the output - a lowercase g18 must never
    /// reach the flattener as a distinct plane string.
    #[test]
    fn lowercase_program_is_normalized() {
        let table = interpret("g17 g1 x0 y0 f100 m8\ng2 x10 y0 i5 j0\n");
        assert_eq!(floats(&table, "X"), &[Some(0.0), Some(10.0)]);
        assert_eq!(floats(&table, "I"), &[None, Some(5.0)]);
        assert!(
            !column_names(&table).contains(&"non_returning_function_call"),
            "lowercase axis word was treated as a subprogram call: {:?}",
            column_names(&table)
        );
        let strs = |name: &str| -> Vec<Option<String>> {
            match &table.columns.iter().find(|(n, _)| n == name).unwrap().1 {
                Column::Str(v) => v.clone(),
                Column::Dict(v) => v.iter().map(|cell| cell.map(str::to_string)).collect(),
                other => panic!("column {name} is not a str column: {other:?}"),
            }
        };
        assert_eq!(strs("gg01_motion"), &[Some("G1".to_string()), Some("G2".to_string())]);
        assert_eq!(
            strs("gg06_plane_select"),
            &[Some("G17".to_string()), Some("G17".to_string())]
        );
        match &table.columns.iter().find(|(n, _)| n == "M").unwrap().1 {
            Column::StrList(v) => assert_eq!(v[0], Some(vec!["M8".to_string()])),
            other => panic!("M is not a str-list column: {other:?}"),
        }
    }

    /// A G4 block that programs BOTH F and S must consume both: the dwell
    /// value is F, and neither may forward-fill into the modal F/S columns.
    #[test]
    fn g4_consumes_both_f_and_s() {
        let (table, _state) = nc_to_table(
            "G1 X0 Y0 F1000 S200\n\
             G4 F0.5 S2\n\
             G1 X10 Y0\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            None,
        )
        .expect("program should interpret");
        assert_eq!(floats(&table, "F"), &[Some(1000.0), Some(1000.0), Some(1000.0)]);
        assert_eq!(floats(&table, "S"), &[Some(200.0), Some(200.0), Some(200.0)]);
        assert_eq!(floats(&table, "dwell"), &[None, Some(0.5), None]);
    }

    /// A start position from `start` must seed the flattener: the first arc
    /// of the main program flattens from the correct start point instead of
    /// warning that the position is unknown.
    #[test]
    fn start_position_seeds_flattener() {
        let inputs = crate::start::StartInputs {
            start: Some(crate::start::StartState {
                axes: vec![("X".into(), 0.0), ("Y".into(), 0.0), ("Z".into(), 0.0)],
                feed: Some(100.0),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (table, _state) = nc_to_table(
            "G2 X100 Y0 I50 J0 F1000\n",
            Some(&inputs),
            None,
            None,
            10000,
            false,
            None,
            false,
            Some(0.1),
        )
        .expect("program should interpret");
        let x = floats(&table, "X");
        // A half circle of radius 50 at 0.1 mm tolerance needs ~25 samples;
        // an unseeded flattener would pass the single G2 row through instead.
        assert!(x.len() > 10, "arc was not flattened: {} row(s)", x.len());
        assert_eq!(x.last().unwrap(), &Some(100.0));
        // The intermediate samples sit on the r=50 circle around (50, 0).
        let y = floats(&table, "Y");
        for (xv, yv) in x.iter().zip(y).filter_map(|(a, b)| a.zip(*b)) {
            let r = ((xv - 50.0).powi(2) + yv.powi(2)).sqrt();
            assert!((r - 50.0).abs() < 1e-6, "sample ({xv}, {yv}) off the circle: r={r}");
        }
    }

    /// A pathologically tight tolerance must not materialize a gigabyte-scale
    /// row burst: the per-arc sample count is clamped (loudly) at 100k.
    #[test]
    fn arc_segment_count_is_clamped() {
        let (table, _state) = nc_to_table(
            "G1 X0 Y0 F1000\n\
             G2 X0 Y0 I1000 J0\n",
            None,
            None,
            None,
            10000,
            false,
            None,
            false,
            Some(1e-9),
        )
        .expect("program should interpret");
        // Full circle of radius 1000 at 1e-9 tolerance wants ~2.2M segments.
        assert_eq!(floats(&table, "X").len(), 1 + 100_000);
    }

    /// The CR= radius form is likewise a per-block interpolation parameter and
    /// is accepted both bare (I50) and with `=` (CR=20).
    #[test]
    fn arc_radius_form_is_emitted_per_block() {
        // Rows: 0 G1, 1 G2(CR), 2 G1.
        let table = interpret(
            "G1 X0 Y0 F1000\n\
             G2 X40 Y0 CR=20\n\
             G1 X50 Y0\n",
        );

        assert_eq!(floats(&table, "CR"), &[None, Some(20.0), None]);
    }

    #[test]
    fn grammar_keeps_structure_keywords_alone_in_their_block() {
        // The structure scan reports these first; the grammar must reject
        // them on its own too, so every entry rule agrees (#84).
        for program in [
            "WHILE R1<3 X1\nENDWHILE",
            "LOOP X1\nENDLOOP",
            "REPEAT X1\nUNTIL R1>0",
            "FOR R2=1 TO 3 X=R2\nENDFOR",
            "IF R1==1\nX1\nELSE X2\nENDIF",
            "IF R1==1\nX1 ELSE X2\nENDIF",
            "IF R1==1\nX1 ENDIF",
            "LB: WHILE R1<3\nENDWHILE",
            "WHILE R1<3\nX1\nLB: ENDWHILE",
            "IF R1==1\nX1\nN10 LB: ELSE\nX2\nENDIF",
            "LB: IF R1==1\nX1\nENDIF",
        ] {
            assert!(
                NCParser::parse(Rule::file, program).is_err(),
                "{program:?} must not parse"
            );
        }
        for program in [
            "WHILE R1<3 ; head\nX1\nN20 ENDWHILE",
            "IF R1==1 ; c\nX1\nELSE ; c\nX2\nENDIF",
            "LB: IF R1>0 GOTOB LB",
            "WHILE R1<3\nLB:\nENDWHILE",
            "LB: X1\nIF R1==1\nX2\nENDIF",
        ] {
            assert!(NCParser::parse(Rule::file, program).is_ok(), "{program:?} must parse");
        }
    }
}
