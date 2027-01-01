//! Subprogram execution and externally supplied variables (#48).
//!
//! The interpreter knows no machine. Two caller-supplied extensions let it run
//! programs that depend on one:
//!
//! * subprogram texts by name: a call whose name resolves is executed with its
//!   own local scope, any other call stays an opaque output cell;
//! * an [`ExternalVariables`] provider that answers reads and receives writes
//!   of the variable names it serves (I/O, PLC data, actual positions, ...).

use crate::errors::ParsingError;
use crate::interpret_rules::{Acceptances, Scope};
use crate::interpreter::SourceText;
use crate::output::BatchStreamSink;
use crate::types::{Pair, Rule};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

/// Deepest call nesting before the run fails (a recursive cycle never ends).
pub const MAX_CALL_DEPTH: usize = 16;

/// One index of an external variable access: `$A_IN[5]` or `$AA_IW[X]`.
#[derive(Debug, Clone, PartialEq)]
pub enum ExternalIndex {
    Int(i64),
    /// An axis identifier used as index, uppercased.
    Name(String),
}

/// Why a provider call did not return a value.
#[derive(Debug, Clone, PartialEq)]
pub enum ExternalError {
    /// The consumer stopped listening; the run ends quietly.
    Closed,
    /// The provider rejected the access; reported with line context.
    Failed(String),
}

/// What a served variable holds.
#[derive(Debug, Clone, PartialEq)]
pub enum ExternalValue {
    Number(f64),
    Text(String),
}

/// Answers reads and receives writes of the variables the interpreter does
/// not own. Called in program order, after the rows that precede the access
/// were handed to the consumer.
pub trait ExternalVariables: Send {
    fn read(&mut self, name: &str, indices: &[ExternalIndex]) -> Result<f64, ExternalError>;
    fn write(&mut self, name: &str, indices: &[ExternalIndex], value: f64) -> Result<(), ExternalError>;
    /// The text of a served STRING variable, asked for where the program
    /// compares it with a string.
    fn read_text(&mut self, name: &str, _indices: &[ExternalIndex]) -> Result<String, ExternalError> {
        Err(ExternalError::Failed(format!("{name} is not served as a string")))
    }
    /// The value of a served variable where the program takes a number or a
    /// string, such as the argument of a string function.
    fn read_value(&mut self, name: &str, indices: &[ExternalIndex]) -> Result<ExternalValue, ExternalError> {
        self.read(name, indices).map(ExternalValue::Number)
    }
    /// A frame value assigned to a served variable: `CTRANS(X, 10) : CROT(Z, 90)`.
    fn write_frame(
        &mut self,
        name: &str,
        _indices: &[ExternalIndex],
        _frame: &[FrameTerm],
    ) -> Result<(), ExternalError> {
        Err(ExternalError::Failed(format!("{name} does not accept a frame")))
    }
}

/// One function of a frame chain, with its arguments as written.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameTerm {
    /// CTRANS, CROT, CROTS, CSCALE, CMIRROR or CFINE.
    pub function: String,
    pub arguments: Vec<FrameArgument>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FrameArgument {
    /// An axis identifier, uppercased.
    Axis(String),
    Number(f64),
}

/// Caller-supplied extensions of one run.
#[derive(Default)]
pub struct Extensions {
    /// Subprogram name (case-insensitive, no extension) to its source text.
    pub subprograms: HashMap<String, String>,
    /// Variable base names the provider serves, and the provider.
    pub external: Option<(Vec<String>, Box<dyn ExternalVariables>)>,
    /// M function number to the subprogram that replaces it: the subprogram
    /// runs at the end of every block that programs the M function, as the
    /// control does for a tool-change cycle on M6.
    pub m_functions: HashMap<u32, String>,
    /// Names that must be among `subprograms` when the program calls them; a
    /// call of any other unknown name stays an opaque output cell.
    pub required_subprograms: Vec<String>,
    /// Fail the run at a SETAL call, reporting the alarm and the call path.
    pub stop_on_setal: bool,
    /// Keep finished rows batched across provider calls instead of sending
    /// them first; for a consumer that reads no row before the run ends.
    pub defer_rows: bool,
    /// Settable frames relative to G500, as X/Y/Z and frame rotations about X/Y/Z in degrees.
    pub work_offsets: Option<HashMap<String, [f64; 6]>>,
    /// Put the programmable frame on the rows (`frame_*` columns).
    pub include_frame: bool,
    /// Record every frame change as a sparse event (batch output only).
    pub include_frame_events: bool,
    /// List the names the main program and its subprograms assign without declaring them.
    pub include_undeclared_names: bool,
    /// End the run with an error when it listed such a name (alarm 12550).
    pub reject_undeclared_assignments: bool,
    /// A line holding only a comment gives no row, as a blank line does.
    pub omit_comment_rows: bool,
    /// Put the source-map `block_id` of each row's line on the rows (#163).
    pub include_block_ids: bool,
}

/// A subprogram text with its line-start table, shared across calls.
#[derive(Clone)]
pub(crate) struct Subprogram {
    pub source: SourceText,
    pub line_offsets: Arc<[usize]>,
    /// The `block_id` of line 1, when the run numbers its blocks (#163).
    pub first_block: Option<u32>,
}

/// The parse tree of a subprogram, and what every run of it shares.
pub(crate) struct Body<'a> {
    blocks: Pair<'a, Rule>,
    scope: Scope<'a>,
    /// The acceptances outside and inside a replacement of an M function:
    /// there no M function is replaced, which the block check looks at.
    accepted: [Acceptances; 2],
}

self_cell::self_cell!(
    /// A subprogram body parsed once per run: later calls reuse the parse tree.
    pub(crate) struct ParsedBody {
        owner: SourceText,
        #[covariant]
        dependent: Body,
    }
);

impl ParsedBody {
    /// Check and parse `source`; the error is the message for the calling line.
    fn parse(source: SourceText) -> Result<Self, String> {
        use pest::Parser;
        ParsedBody::try_new(source, |source| {
            let text = source.as_str();
            crate::structure_scan::check_structures(text).map_err(|e| e.to_string())?;
            crate::types::NCParser::parse(Rule::file, text)
                .map_err(|e| {
                    let line = crate::interpreter::error_position(&e).0;
                    let written = crate::block_ids::lines(text)
                        .nth(line - 1)
                        .map(|range| &text[range.start..range.end]);
                    format!(
                        "line {line} of the subprogram does not parse: {}",
                        crate::interpreter::syntax_message(&e, written)
                    )
                })?
                .next()
                .and_then(|file| file.into_inner().next())
                .map(|blocks| {
                    let blocks = Pair::from(blocks);
                    let scope = Scope::new(&blocks);
                    Body {
                        accepted: [scope.no_acceptances(), scope.no_acceptances()],
                        scope,
                        blocks,
                    }
                })
                .ok_or_else(|| "the subprogram text is empty".to_string())
        })
    }

    pub fn blocks(&self) -> Pair<'_, Rule> {
        self.borrow_dependent().blocks.clone()
    }

    pub fn scope(&self) -> &Scope<'_> {
        &self.borrow_dependent().scope
    }

    /// What the block check accepted in earlier runs of the body.
    pub fn accepted(&self, in_m_function_replacement: bool) -> &Acceptances {
        &self.borrow_dependent().accepted[usize::from(in_m_function_replacement)]
    }
}

/// The variables of one active program level.
#[derive(Default, Clone, Debug)]
pub(crate) struct Frame {
    pub name: String,
    /// Opened by the replacement of an M function, not by a call of its name.
    pub replaces_m_function: bool,
    /// Base names declared at this level (DEF and parameters).
    pub locals: HashSet<String>,
    /// Same-named outer variables a declaration displaced; restored on return.
    pub shadowed_numbers: Vec<(String, f64)>,
    pub shadowed_strings: Vec<(String, String)>,
    /// This level's locals while a callee runs; restored when it returns.
    pub hidden_numbers: Vec<(String, f64)>,
    pub hidden_strings: Vec<(String, String)>,
    /// The declared types of the names above, set aside with them.
    pub shadowed_types: Vec<(String, crate::state::VarType)>,
    pub hidden_types: Vec<(String, crate::state::VarType)>,
}

/// The base name of a symbol key: `POS[2,1]` is an element of `POS`.
pub(crate) fn base_name(key: &str) -> &str {
    key.split('[').next().unwrap_or(key)
}

type SharedProvider = Arc<Mutex<Box<dyn ExternalVariables>>>;

/// Extension state carried by [`crate::state::State`].
#[derive(Clone, Default)]
pub(crate) struct ExtState {
    pub subprograms: Arc<HashMap<String, Subprogram>>,
    pub m_functions: Arc<HashMap<u32, String>>,
    pub required: Arc<HashSet<String>>,
    pub stop_on_setal: bool,
    pub include_frame: bool,
    pub include_frame_events: bool,
    pub omit_comment_rows: bool,
    /// Stamp each row with the `block_id` of its line (#163).
    pub number_blocks: bool,
    pub work_offsets: Option<Arc<HashMap<String, [f64; 6]>>>,
    external_names: Arc<HashSet<String>>,
    provider: Option<SharedProvider>,
    /// The batch sink to flush before a provider call, when rows are streamed.
    pub flush: Option<Arc<Mutex<BatchStreamSink>>>,
    /// Program levels, main program first. Empty until the main program starts,
    /// so `definitions`, `variables` and `start` stay global.
    pub frames: Vec<Frame>,
    /// Active modal G function per G group, as far as the program set them;
    /// a PROC with the SAVE attribute restores these on return.
    pub modal_g: HashMap<&'static str, String>,
    /// Bodies parsed so far in this run, by subprogram name.
    parsed: HashMap<String, Rc<ParsedBody>>,
}

impl std::fmt::Debug for ExtState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtState")
            .field("subprograms", &self.subprograms.keys().collect::<Vec<_>>())
            .field("external_names", &self.external_names)
            .field("frames", &self.frames)
            .finish()
    }
}

/// Extensions whose names are checked. A run takes its extensions only in
/// this form, so no entry point can skip the check.
pub struct CheckedExtensions(Extensions);

impl std::ops::Deref for CheckedExtensions {
    type Target = Extensions;

    fn deref(&self) -> &Extensions {
        &self.0
    }
}

impl Extensions {
    /// Check the inputs that name subprograms and served variables. A caller
    /// that starts a worker thread does this first, so a bad name is refused
    /// before the run starts and before the provider is called.
    pub fn checked(self) -> Result<CheckedExtensions, ParsingError> {
        self.check()?;
        Ok(CheckedExtensions(self))
    }

    fn check(&self) -> Result<(), ParsingError> {
        let external = self.external.iter().flat_map(|(names, _)| names);
        match names_error(
            self.subprograms.keys(),
            &self.required_subprograms,
            self.m_functions.values(),
            external,
        ) {
            Some((field, message)) => Err(ParsingError::InvalidInput {
                field: field.to_string(),
                message,
            }),
            None => Ok(()),
        }
    }
}

/// Why the names given to a run or a map cannot be used: the input and the
/// reason. The run and the map refuse by this one rule.
pub fn names_error<'a>(
    subprograms: impl IntoIterator<Item = &'a String> + Clone,
    required: impl IntoIterator<Item = &'a String>,
    m_functions: impl IntoIterator<Item = &'a String>,
    external: impl IntoIterator<Item = &'a String>,
) -> Option<(&'static str, String)> {
    if let Some(reason) = subprogram_names_error(subprograms.clone()) {
        return Some(("subprograms", reason));
    }
    let named = subprograms
        .into_iter()
        .map(|name| ("subprograms", name))
        .chain(required.into_iter().map(|name| ("required_subprograms", name)))
        .chain(m_functions.into_iter().map(|name| ("m_function_subprograms", name)));
    for (field, name) in named {
        // The grammar reads such a word as the start of a synchronized action: no call could reach it.
        let keywords = crate::interpret_rules::SYNCHRONIZED_ACTION_KEYWORDS;
        if keywords.iter().any(|keyword| keyword.eq_ignore_ascii_case(name)) {
            return Some((
                field,
                format!(
                    "{} is a keyword of synchronized actions (manual 4.18) and cannot name a subprogram",
                    name.to_uppercase()
                ),
            ));
        }
    }
    // A served name is a variable name, so the reservation of `variables` and `start` holds for it.
    for name in external {
        if let Some(reserved) = crate::axis_settings::reserved_name(base_name(name)) {
            return Some(("external_variables", format!("{name} {reserved}")));
        }
    }
    None
}

/// Why `names` cannot be the subprograms of a run or a map, or `None`. Names
/// are case-insensitive, so two that differ only in case would shadow each
/// other, and no call can name an empty one.
fn subprogram_names_error<'a>(names: impl IntoIterator<Item = &'a String>) -> Option<String> {
    let mut seen = HashSet::new();
    for name in names {
        if name.trim().is_empty() {
            return Some("an entry with an empty name".to_string());
        }
        let upper = name.to_uppercase();
        if !seen.insert(upper.clone()) {
            return Some(format!(
                "more than one entry for {upper} (names are not case-sensitive)"
            ));
        }
    }
    None
}

impl ExtState {
    /// The extension state of a run of the main program `main`.
    pub fn new(extensions: CheckedExtensions, main: &str) -> Result<Self, crate::errors::ParsingError> {
        let extensions = extensions.0;
        let texts: Vec<(String, String)> = extensions.subprograms.into_iter().collect();
        // Resolved once here, so a call only reads the id of its subprogram's line 1.
        let mut first_blocks: Vec<Option<u32>> = vec![None; texts.len()];
        if extensions.include_block_ids {
            let counts: Vec<(&str, usize)> = texts
                .iter()
                .map(|(name, text)| (name.as_str(), crate::block_ids::line_count(text)))
                .collect();
            let numbered =
                crate::block_ids::first_block_ids(crate::block_ids::line_count(main), &counts).ok_or_else(|| {
                    crate::errors::ParsingError::InvalidInput {
                        field: "include_block_ids".to_string(),
                        message: "the program and its subprograms have more lines than a block id can number"
                            .to_string(),
                    }
                })?;
            for (index, first) in numbered {
                first_blocks[index] = Some(first);
            }
        }
        let subprograms = texts
            .into_iter()
            .zip(first_blocks)
            .map(|((name, text), first_block)| {
                let source = SourceText::from(text);
                let line_offsets: Arc<[usize]> = source
                    .as_str()
                    .match_indices('\n')
                    .map(|(i, _)| i)
                    .collect::<Vec<_>>()
                    .into();
                let subprogram = Subprogram {
                    source,
                    line_offsets,
                    first_block,
                };
                (name.to_uppercase(), subprogram)
            })
            .collect();
        let (names, provider) = match extensions.external {
            Some((names, provider)) => (
                names.iter().map(|n| n.to_uppercase()).collect(),
                Some(Arc::new(Mutex::new(provider))),
            ),
            None => (HashSet::new(), None),
        };
        let m_functions = extensions
            .m_functions
            .into_iter()
            .map(|(number, name)| (number, name.to_uppercase()))
            .collect();
        let mut modal_g = HashMap::new();
        if extensions.work_offsets.is_some() {
            modal_g.insert("gg08_work_offset", "G500".to_string());
        }
        Ok(ExtState {
            number_blocks: extensions.include_block_ids,
            required: Arc::new(
                extensions
                    .required_subprograms
                    .iter()
                    .map(|n| n.to_uppercase())
                    .collect(),
            ),
            stop_on_setal: extensions.stop_on_setal,
            include_frame: extensions.include_frame,
            include_frame_events: extensions.include_frame_events,
            omit_comment_rows: extensions.omit_comment_rows,
            work_offsets: extensions.work_offsets.map(Arc::new),
            m_functions: Arc::new(m_functions),
            subprograms: Arc::new(subprograms),
            external_names: Arc::new(names),
            provider,
            flush: None,
            frames: Vec::new(),
            modal_g,
            parsed: HashMap::new(),
        })
    }

    /// The parsed body of the supplied subprogram `name`, parsed on its first call.
    pub fn parsed_body(&mut self, name: &str) -> Result<Rc<ParsedBody>, String> {
        if let Some(body) = self.parsed.get(name) {
            return Ok(body.clone());
        }
        let source = self
            .subprograms
            .get(name)
            .expect("caller checked the name")
            .source
            .clone();
        let body = Rc::new(ParsedBody::parse(source)?);
        self.parsed.insert(name.to_string(), body.clone());
        Ok(body)
    }

    /// Whether a level of the call stack was opened by the replacement of an M function.
    pub fn in_m_function_replacement(&self) -> bool {
        self.frames.iter().any(|frame| frame.replaces_m_function)
    }

    /// Whether any extension is in use; the line fast path is bypassed then.
    pub fn active(&self) -> bool {
        !self.subprograms.is_empty()
            || self.provider.is_some()
            || !self.m_functions.is_empty()
            || !self.required.is_empty()
            || self.stop_on_setal
    }

    pub fn has_external(&self) -> bool {
        !self.external_names.is_empty()
    }

    pub fn is_external(&self, base: &str) -> bool {
        self.external_names.contains(base)
    }

    /// Hand the consumer every finished row before it is asked a question.
    fn flush_rows(&self) -> Result<(), ExternalError> {
        if let Some(sink) = &self.flush {
            sink.lock()
                .expect("batch sink mutex poisoned")
                .emit()
                .map_err(|_| ExternalError::Closed)?;
        }
        Ok(())
    }

    pub fn read(&self, name: &str, indices: &[ExternalIndex]) -> Result<f64, ExternalError> {
        let provider = self.provider.as_ref().expect("external name without provider");
        self.flush_rows()?;
        provider.lock().expect("provider mutex poisoned").read(name, indices)
    }

    pub fn write(&self, name: &str, indices: &[ExternalIndex], value: f64) -> Result<(), ExternalError> {
        let provider = self.provider.as_ref().expect("external name without provider");
        self.flush_rows()?;
        provider
            .lock()
            .expect("provider mutex poisoned")
            .write(name, indices, value)
    }

    pub fn read_text(&self, name: &str, indices: &[ExternalIndex]) -> Result<String, ExternalError> {
        let provider = self.provider.as_ref().expect("external name without provider");
        self.flush_rows()?;
        provider
            .lock()
            .expect("provider mutex poisoned")
            .read_text(name, indices)
    }

    pub fn read_value(&self, name: &str, indices: &[ExternalIndex]) -> Result<ExternalValue, ExternalError> {
        let provider = self.provider.as_ref().expect("external name without provider");
        self.flush_rows()?;
        provider
            .lock()
            .expect("provider mutex poisoned")
            .read_value(name, indices)
    }

    pub fn write_frame(&self, name: &str, indices: &[ExternalIndex], frame: &[FrameTerm]) -> Result<(), ExternalError> {
        let provider = self.provider.as_ref().expect("external name without provider");
        self.flush_rows()?;
        provider
            .lock()
            .expect("provider mutex poisoned")
            .write_frame(name, indices, frame)
    }

    /// Start tracking locals: everything defined from here on belongs to the
    /// main program and is invisible to the subprograms it calls.
    pub fn begin_main(&mut self) {
        if self.active() && self.frames.is_empty() {
            self.frames.push(Frame::default());
        }
    }
}

/// Remove every entry whose base name is in `bases`, returning the entries.
fn take_matching<V>(table: &mut HashMap<String, V>, bases: &HashSet<String>) -> Vec<(String, V)> {
    let keys: Vec<String> = table
        .keys()
        .filter(|key| bases.contains(base_name(key)))
        .cloned()
        .collect();
    keys.into_iter()
        .filter_map(|key| table.remove(&key).map(|value| (key, value)))
        .collect()
}

impl crate::state::State {
    /// Declare `base` a local of the current program level. A same-named outer
    /// variable is set aside until the level returns. Called before the
    /// declaration stores its value.
    pub(crate) fn declare_local(&mut self, base: &str) {
        let Some(frame) = self.ext.frames.last_mut() else {
            return;
        };
        if !frame.locals.insert(base.to_string()) {
            return;
        }
        let mut one = HashSet::new();
        one.insert(base.to_string());
        frame
            .shadowed_numbers
            .extend(take_matching(&mut self.symbol_table, &one));
        frame
            .shadowed_strings
            .extend(take_matching(&mut self.string_table, &one));
        frame.shadowed_types.extend(self.var_types.remove_entry(base));
    }

    /// Open a program level for a call: the caller's locals become invisible.
    pub(crate) fn enter_call(&mut self, name: &str, replaces_m_function: bool) {
        if let Some(caller) = self.ext.frames.last_mut() {
            caller.hidden_numbers = take_matching(&mut self.symbol_table, &caller.locals);
            caller.hidden_strings = take_matching(&mut self.string_table, &caller.locals);
            caller.hidden_types = take_matching(&mut self.var_types, &caller.locals);
        }
        self.ext.frames.push(Frame {
            name: name.to_string(),
            replaces_m_function,
            ..Frame::default()
        });
    }

    /// Close the innermost program level: drop its locals, put back what they
    /// displaced, and make the caller's locals visible again.
    pub(crate) fn leave_call(&mut self) {
        let Some(frame) = self.ext.frames.pop() else {
            return;
        };
        take_matching(&mut self.symbol_table, &frame.locals);
        take_matching(&mut self.string_table, &frame.locals);
        self.symbol_table.extend(frame.shadowed_numbers);
        self.string_table.extend(frame.shadowed_strings);
        take_matching(&mut self.var_types, &frame.locals);
        self.var_types.extend(frame.shadowed_types);
        if let Some(caller) = self.ext.frames.last_mut() {
            self.var_types.extend(std::mem::take(&mut caller.hidden_types));
            self.symbol_table.extend(std::mem::take(&mut caller.hidden_numbers));
            self.string_table.extend(std::mem::take(&mut caller.hidden_strings));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpreter::nc_to_table_with;
    use crate::output::{Column, Table};

    fn run(program: &str, subprograms: &[(&str, &str)]) -> Result<(Table, crate::state::State), String> {
        run_with(program, subprograms, None)
    }

    fn run_with(
        program: &str,
        subprograms: &[(&str, &str)],
        external: Option<(Vec<String>, Box<dyn ExternalVariables>)>,
    ) -> Result<(Table, crate::state::State), String> {
        let extensions = Extensions {
            subprograms: subprograms
                .iter()
                .map(|(n, t)| (n.to_string(), t.to_string()))
                .collect(),
            external,
            // M6 runs the tool-change cycle in the tests that supply one.
            m_functions: subprograms
                .iter()
                .filter(|(name, _)| *name == "TOOLCHANGE")
                .map(|(name, _)| (6, name.to_string()))
                .collect(),
            ..Default::default()
        };
        nc_to_table_with(program, None, None, None, 1000, true, None, false, None, extensions)
            .map_err(|e| e.to_string())
    }

    fn floats(table: &Table, name: &str) -> Vec<Option<f64>> {
        match &table.columns.iter().find(|(n, _)| n == name).expect(name).1 {
            Column::Float(v) => v.clone(),
            other => panic!("{name} is not a float column: {other:?}"),
        }
    }

    fn texts(table: &Table, name: &str) -> Vec<Option<String>> {
        match &table.columns.iter().find(|(n, _)| n == name).expect(name).1 {
            Column::Str(v) => v.clone(),
            Column::Dict(d) => d.iter().map(|c| c.map(str::to_string)).collect(),
            other => panic!("{name} is not a string column: {other:?}"),
        }
    }

    #[test]
    fn call_runs_the_body_with_bound_parameters() {
        let sub = "PROC GOTO_X(REAL TARGET, REAL SCALE)\nG1 F100 X=TARGET*SCALE\nM17\nX999\n";
        let (table, _) = run("G1 F100 X0\nGOTO_X(5, 2)\nX1\n", &[("goto_x", sub)]).unwrap();
        // Rows: X0, the call marker, the body's move, its M17, X1.
        assert_eq!(floats(&table, "X"), [Some(0.0), None, Some(10.0), None, Some(1.0)]);
        let inside = Some("GOTO_X".to_string());
        assert_eq!(texts(&table, "subprogram"), [None, None, inside.clone(), inside, None]);
        assert_eq!(
            texts(&table, "non_returning_function_call")[1].as_deref(),
            Some("GOTO_X(5, 2)")
        );
    }

    #[test]
    fn an_int_parameter_converts_like_an_assignment() {
        let sub = "PROC STEP(INT COUNT, VAR INT DONE)\nG1 F100 X=COUNT\nDONE=COUNT+0.4\n";
        let (table, state) = run("DEF INT TOTAL\nSTEP(2.5, TOTAL)\nG1 F100 Y=TOTAL\n", &[("STEP", sub)]).unwrap();
        assert_eq!(floats(&table, "X")[1], Some(3.0));
        assert_eq!(floats(&table, "Y").last(), Some(&Some(3.0)));
        assert_eq!(state.symbol_table["TOTAL"], 3.0);

        let error = run("DEF INT TOTAL\nSTEP(3EX9, TOTAL)\n", &[("STEP", sub)]).unwrap_err();
        assert!(error.contains("on line 2"), "{error}");
        assert!(error.contains("COUNT is 3000000000; an INT variable holds"), "{error}");
        let error = run("DEF INT TOTAL\nSTEP(1/TOTAL, TOTAL)\n", &[("STEP", sub)]).unwrap_err();
        assert!(error.contains("on line 2"), "{error}");
        assert!(error.contains("Division (/) by zero"), "{error}");
        // A fault in the body is an error of the call, with the line of the body.
        let sub = "PROC STEP(INT COUNT, VAR REAL OUT)\nOUT=COUNT/0\n";
        let error = run("R1=0\nSTEP(1, R1)\n", &[("STEP", sub)]).unwrap_err();
        assert!(error.contains("STEP"), "{error}");
        assert!(error.contains("Division (/) by zero"), "{error}");
    }

    #[test]
    fn a_var_parameter_takes_a_variable_of_its_own_type() {
        // Alarm 12330: no conversion for a call by reference, so the caller's value is never rewritten.
        let sub = "PROC SUBA(VAR INT PP)\nG1 F1 X=1\nM17\n";
        let error = run("R1=2.5\nSUBA(R1)\nG1 F1 Y=R1\n", &[("SUBA", sub)]).unwrap_err();
        assert!(error.contains("on line 2"), "{error}");
        assert!(
            error.contains("'R1' passed for VAR parameter PP is of type REAL, and the parameter of type INT"),
            "{error}"
        );
        let array = "PROC SUBB(VAR INT PP[2])\nG1 F1 X=PP[0]\nM17\n";
        let error = run("DEF REAL LIST[2]=SET(1.5, 2)\nSUBB(LIST)\n", &[("SUBB", array)]).unwrap_err();
        assert!(
            error.contains("'LIST' passed for VAR parameter PP is of type REAL"),
            "{error}"
        );
        let error = run(
            "DEF INT COUNT=2\nSUBC(COUNT)\n",
            &[("SUBC", "PROC SUBC(VAR REAL PP)\nM17\n")],
        )
        .unwrap_err();
        assert!(
            error.contains("is of type INT, and the parameter of type REAL"),
            "{error}"
        );
        // The same type on both sides runs, for a scalar and for an array.
        let (table, state) = run("DEF INT LIST[2]=SET(1.5, 2)\nSUBB(LIST)\n", &[("SUBB", array)]).unwrap();
        assert_eq!(floats(&table, "X").iter().flatten().next(), Some(&2.0));
        assert_eq!(state.symbol_table["LIST[0]"], 2.0);
    }

    #[test]
    fn a_var_argument_of_unknown_type_is_not_refused() {
        let int = "PROC SI(VAR INT PP)\nPP=PP+1\nM17\n";
        let real = "PROC SR(VAR REAL PP)\nPP=PP+0.5\nM17\n";
        let idle = "PROC IDLE(VAR INT PP, VAR INT LIST[2])\nG1 F1 X=PP Y=LIST[0]\nM17\n";
        let subs = [("SI", int), ("SR", real), ("IDLE", idle)];
        // A system variable and an undeclared name are known by their value only.
        for name in ["$AC_MARKER[1]", "CNT"] {
            for (call, expected) in [("SI", 3.0), ("SR", 2.5)] {
                let program = format!("{name}=2\n{call}({name})\n");
                let (_, state) = run(&program, &subs).unwrap();
                assert_eq!(state.symbol_table[name], expected, "{program}");
            }
        }
        // The callee converts its copy; a value it does not write stays as the caller has it.
        let (table, state) = run("CNT=2.5\nARR[0]=1.5\nARR[1]=2\nIDLE(CNT, ARR)\n", &subs).unwrap();
        assert_eq!(floats(&table, "X").iter().flatten().last(), Some(&3.0));
        assert_eq!(floats(&table, "Y").iter().flatten().last(), Some(&2.0));
        assert_eq!(state.symbol_table["CNT"], 2.5);
        assert_eq!(state.symbol_table["ARR[0]"], 1.5);
        // A known type is compared: an R parameter is REAL, a DEF says its type.
        for (program, text) in [
            ("R1=1\nSI(R1)\n", "'R1' passed for VAR parameter PP is of type REAL"),
            (
                "DEF INT NN=1\nSR(NN)\n",
                "'NN' passed for VAR parameter PP is of type INT",
            ),
            (
                "DEF REAL QQ=1\nSI(QQ)\n",
                "'QQ' passed for VAR parameter PP is of type REAL",
            ),
        ] {
            let error = run(program, &subs).unwrap_err();
            assert!(error.contains(text), "{program}: {error}");
        }
        for program in ["R1=1\nSR(R1)\n", "DEF INT NN=1\nSI(NN)\n", "DEF REAL QQ=1\nSR(QQ)\n"] {
            run(program, &subs).unwrap_or_else(|error| panic!("{program}: {error}"));
        }
    }

    #[test]
    fn a_declared_type_is_local_to_its_program_level() {
        // The INT of the callee does not round the REAL of the caller, and the reverse.
        let sub = "PROC TYPED(REAL VAL)\nDEF INT SIZE=1.6\nDEF REAL WIDTH=1.6\nG1 F100 X=SIZE Y=WIDTH Z=VAL\n";
        let program = "DEF REAL SIZE=0.5\nDEF INT WIDTH=7, VAL=9\nTYPED(2.5)\nSIZE=SIZE+2.25\nWIDTH=WIDTH+0.6\nG1 F100 X=SIZE Y=WIDTH\n";
        let (table, state) = run(program, &[("TYPED", sub)]).unwrap();
        assert_eq!(floats(&table, "X"), [None, Some(2.0), Some(2.75)]);
        assert_eq!(floats(&table, "Y")[1..], [Some(1.6), Some(8.0)]);
        assert_eq!(floats(&table, "Z")[1], Some(2.5));
        assert_eq!(state.var_types["SIZE"], crate::state::VarType::Real);
        assert_eq!(state.var_types["WIDTH"], crate::state::VarType::Int);
    }

    #[test]
    fn a_body_is_parsed_once_per_run() {
        let sub = "PROC TWICE(REAL TARGET)\nG1 F100 X=TARGET\n";
        let (table, mut state) = run("TWICE(1)\nTWICE(2)\n", &[("TWICE", sub)]).unwrap();
        assert_eq!(floats(&table, "X"), [None, Some(1.0), None, Some(2.0)]);
        let first = state.ext.parsed_body("TWICE").unwrap();
        assert!(Rc::ptr_eq(&first, &state.ext.parsed_body("TWICE").unwrap()));
        assert_eq!(state.ext.parsed.len(), 1);
        let error = run("BROKEN\n", &[("BROKEN", "G1 F100 X=(\n")]).unwrap_err();
        assert!(error.contains("line 1 of the subprogram does not parse"), "{error}");
    }

    #[test]
    fn unresolved_call_stays_an_opaque_cell() {
        let (table, _) = run("G1 F100 X0\nOTHER(1)\n", &[("KNOWN", "G1 F100 X5\n")]).unwrap();
        assert_eq!(
            texts(&table, "non_returning_function_call")[1].as_deref(),
            Some("OTHER(1)")
        );
        assert_eq!(floats(&table, "X"), [Some(0.0), None]);
    }

    #[test]
    fn locals_are_scoped_and_var_parameters_copy_back() {
        let sub =
            "PROC ADD(REAL INC, VAR REAL SUM, VAR REAL LIST[3])\nDEF REAL TMP=100\nSUM=SUM+INC\nLIST[1]=INC\nRET\n";
        let program =
            "DEF REAL TMP=1, TOTAL=10\nDEF REAL VALUES[3]\nADD(5, TOTAL, VALUES)\nG1 F100 X=TMP Y=TOTAL Z=VALUES[1]\n";
        let (table, state) = run(program, &[("ADD", sub)]).unwrap();
        assert_eq!(floats(&table, "X").last(), Some(&Some(1.0)));
        assert_eq!(floats(&table, "Y").last(), Some(&Some(15.0)));
        assert_eq!(floats(&table, "Z").last(), Some(&Some(5.0)));
        assert!(
            !state.symbol_table.contains_key("INC"),
            "parameter leaked into the caller"
        );
    }

    #[test]
    fn caller_locals_are_invisible_in_the_callee() {
        let error = run("DEF REAL SECRET=1\nPEEK\n", &[("PEEK", "G1 F100 X=SECRET\n")]).unwrap_err();
        assert!(error.contains("SECRET"), "{error}");
        assert!(error.contains("PEEK"), "{error}");
    }

    #[test]
    fn nested_calls_and_recursion_limit() {
        let outer = "PROC OUTER(REAL VAL)\nINNER(VAL+1)\nG1 F100 Y=VAL\n";
        let inner = "PROC INNER(REAL VAL)\nG1 F100 X=VAL\n";
        let (table, _) = run("OUTER(1)\n", &[("OUTER", outer), ("INNER", inner)]).unwrap();
        assert_eq!(
            texts(&table, "subprogram"),
            [
                None,
                Some("OUTER".to_string()),
                Some("OUTER/INNER".to_string()),
                Some("OUTER".to_string())
            ]
        );
        let lines = match &table.columns.iter().find(|(n, _)| n == "subprogram_line").unwrap().1 {
            Column::Int(v) => v.clone(),
            other => panic!("subprogram_line is not an int column: {other:?}"),
        };
        assert_eq!(lines, [None, Some(2), Some(2), Some(3)]);
        let error = run("LOOPING\n", &[("LOOPING", "LOOPING\n")]).unwrap_err();
        assert!(error.contains("nested more than"), "{error}");
    }

    #[test]
    fn repetition_count_runs_the_body_and_is_recorded() {
        let sub = "PROC STEP(VAR REAL AT)\nAT = AT + 1\nG1 F100 X=AT\n";
        let (table, _) = run("DEF REAL POS = 0\nSTEP(POS) P=3\nL6 P2\n", &[("STEP", sub)]).unwrap();
        let moves: Vec<_> = floats(&table, "X").into_iter().flatten().collect();
        assert_eq!(moves, [1.0, 2.0, 3.0]);
        let calls: Vec<_> = texts(&table, "non_returning_function_call")
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(calls, ["STEP(POS)", "L6"]);
        let counts = match &table.columns.iter().find(|(n, _)| n == "call_repetitions").unwrap().1 {
            Column::Int(v) => v.iter().flatten().copied().collect::<Vec<_>>(),
            other => panic!("call_repetitions is not an int column: {other:?}"),
        };
        assert_eq!(counts, [3, 2]);
    }

    #[test]
    fn second_call_in_a_block_is_an_error() {
        let error = run("FOO BAR\n", &[("FOO", "G1 X1\n")]).unwrap_err();
        assert!(error.contains("BAR follows the call FOO in the same block"), "{error}");
    }

    #[test]
    fn header_and_return_are_not_calls() {
        let (table, _) = run("PROC MAIN SAVE\nEXTERN FOO(INT)\nG1 F100 X1\nRET\nX2\n", &[]).unwrap();
        assert_eq!(floats(&table, "X"), [Some(1.0)]);
        assert!(table.columns.iter().all(|(n, _)| n != "non_returning_function_call"));
        let error = run("PROC MAIN(INT A)\nG1 F100 X1\n", &[]).unwrap_err();
        assert!(error.contains("only run as a subprogram"), "{error}");
    }

    #[test]
    fn m_function_runs_its_subprogram_after_the_block() {
        // The cycle reads the selected tool, and its own M6 does not recurse.
        let cycle = "PROC TOOLCHANGE\nG1 F100 Z100\nM6\nG1 F100 Z=T\n";
        let nested = "PROC ATTACH(STRING[10] KIND)\nT0 M6\nMSG(KIND)\n";
        let subprograms = [("TOOLCHANGE", cycle), ("ATTACH", nested)];
        let (table, _) = run("G1 F100 X0 Z0\nT2 M6\nATTACH(\"SPINDLE\")\n", &subprograms).unwrap();
        assert_eq!(
            floats(&table, "Z"),
            [
                Some(0.0),
                None,
                Some(100.0),
                None,
                Some(2.0),
                None,
                None,
                Some(100.0),
                None,
                Some(0.0),
                None
            ]
        );
        let paths = texts(&table, "subprogram");
        assert_eq!(paths[2].as_deref(), Some("TOOLCHANGE"));
        assert_eq!(paths[7].as_deref(), Some("ATTACH/TOOLCHANGE"));
        assert_eq!(
            texts(&table, "non_returning_function_call").last().unwrap().as_deref(),
            Some("MSG(KIND)")
        );
        let error = run("G1 F100 X0\nM6\n", &[("OTHER", "G1 F100 X1\n")]);
        assert!(error.is_ok(), "an unmapped M6 stays a plain M code");
    }

    /// A scope keeps the acceptance of the block check for the later passes
    /// over a block. Checking the block on every pass must give the same
    /// rows and the same error, at every call level.
    #[test]
    fn a_kept_acceptance_is_what_the_check_answers_on_every_pass() {
        let cycle = "PROC TOOLCHANGE\nR80=0\nWHILE R80<2\nM6\nG1 F100 Z=R80\nR80=R80+1\nENDWHILE\n";
        let fixed = [
            "FOR R90=1 TO 3\nR1=R1+SIN(R90)*2 X=R1\nG1 F100 Y=R90\nSTR=\"a\"<<R90\nENDFOR\n",
            "FOR R90=1 TO 3\nT1 M6\nFOO(R90)\nM6\nENDFOR\n",
            "R90=0\nWHILE R90<3\nR91=0\nREPEAT\nR91=R91+1 X=R91\nIF R91>1\nBAR\nELSE\nM6\nENDIF\nUNTIL R91>2\nR90=R90+1\nENDWHILE\n",
            "R90=0\nAGAIN: R90=R90+1 X=SIN(R90)\nM6\nIF R90<3 GOTOB AGAIN\nLOOP\nR90=R90+1\nIF R90>6 GOTOF DONE\nENDLOOP\nDONE: M30\n",
            // The second pass reaches a block that the first pass skipped.
            "FOR R90=1 TO 3\nIF R90<2 GOTOF SKIP\nR1=NOFUNCTION(1)\nSKIP: X=R90\nENDFOR\n",
            "FOR R90=1 TO 3\nIF R90>1\nACC=5\nENDIF\nX=R90\nENDFOR\n",
            "FOR R90=1 TO 2\nFOR R91=1 TO 2\nX=R91 M6\nENDFOR ID=1 DO M8\nENDFOR\n",
        ];
        let soup = crate::source_map::tests::soup_lines(4_000, 0xD6E8_FEB8_6659_FD93);
        let lines = crate::source_map::tests::fixture_lines();
        let looped = lines
            .iter()
            .copied()
            .chain(soup.iter().map(String::as_str))
            .map(|line| format!("FOR R90=1 TO 3\nG1 F100 X=R90\n{line}\nENDFOR\n"));
        let (mut passed, mut refused) = (0, 0);
        for body in fixed.iter().map(|program| program.to_string()).chain(looped) {
            // The body runs as the main program and one level down, where no M function is replaced.
            let foo = format!("PROC FOO(REAL P)\n{body}");
            let bar = format!("PROC BAR\nM6\n{body}");
            let subprograms = [("TOOLCHANGE", cycle), ("FOO", foo.as_str()), ("BAR", bar.as_str())];
            for program in [body.as_str(), "FOO(1)\nFOO(2)\n", "FOR R95=1 TO 2\nBAR\nM6\nENDFOR\n"] {
                let run_once = |every_pass: bool| {
                    crate::block_check::CHECK_EVERY_PASS.with(|flag| flag.set(every_pass));
                    let result = run(program, &subprograms).map(|(table, _)| format!("{:?}", table.columns));
                    crate::block_check::CHECK_EVERY_PASS.with(|flag| flag.set(false));
                    result
                };
                let kept = run_once(false);
                assert_eq!(kept, run_once(true), "{program:?} with {body:?}");
                match kept {
                    Ok(_) => passed += 1,
                    Err(_) => refused += 1,
                }
            }
        }
        // Both outcomes are common, so the comparison covers rows and errors.
        assert!(passed > 500 && refused > 500, "{passed} passed, {refused} refused");
    }

    #[test]
    fn an_acceptance_inside_an_m_function_replacement_does_not_hold_outside_it() {
        // Inside the replacement M6 is a plain M code, which may stand beside M17.
        let subprograms = [("TOOLCHANGE", "SHARED\n"), ("SHARED", "G1 F100 X1\nM6 M17\n")];
        run("M6\nM6\n", &subprograms).unwrap();
        let refused = run("SHARED\n", &subprograms).unwrap_err();
        assert_eq!(
            run("M6\nSHARED\n", &subprograms).unwrap_err(),
            refused.replace("line 1", "line 2")
        );
    }

    struct Recorder {
        log: Arc<Mutex<Vec<String>>>,
        input: f64,
    }

    impl ExternalVariables for Recorder {
        fn read(&mut self, name: &str, indices: &[ExternalIndex]) -> Result<f64, ExternalError> {
            self.log.lock().unwrap().push(format!("read {name}{indices:?}"));
            if name == "$FAIL" {
                return Err(ExternalError::Failed("no such signal".to_string()));
            }
            self.input += 1.0;
            Ok(self.input)
        }

        fn write(&mut self, name: &str, indices: &[ExternalIndex], value: f64) -> Result<(), ExternalError> {
            self.log
                .lock()
                .unwrap()
                .push(format!("write {name}{indices:?}={value}"));
            Ok(())
        }
    }

    #[test]
    fn external_variables_go_to_the_provider() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let provider = Recorder {
            log: log.clone(),
            input: 0.0,
        };
        let names = vec![
            "$A_IN".to_string(),
            "$A_OUT".to_string(),
            "$AA_IW".to_string(),
            "$FAIL".to_string(),
        ];
        let program = "$A_OUT[3]=1\nWHILE $A_IN[5]<3\nG4 F0.1\nENDWHILE\nG1 F100 X=$AA_IW[X]\n";
        let (table, state) = run_with(program, &[], Some((names.clone(), Box::new(provider)))).unwrap();
        assert_eq!(
            *log.lock().unwrap(),
            [
                "write $A_OUT[Int(3)]=1",
                "read $A_IN[Int(5)]",
                "read $A_IN[Int(5)]",
                "read $A_IN[Int(5)]",
                "read $AA_IW[Name(\"X\")]",
            ]
        );
        assert_eq!(floats(&table, "X").last(), Some(&Some(4.0)));
        assert!(
            !state.symbol_table.contains_key("$A_OUT[3]"),
            "an external write was stored"
        );

        let provider = Recorder { log, input: 0.0 };
        let error = run_with("G1 F100 X=$FAIL\n", &[], Some((names, Box::new(provider)))).unwrap_err();
        assert!(error.contains("no such signal"), "{error}");
    }
}
