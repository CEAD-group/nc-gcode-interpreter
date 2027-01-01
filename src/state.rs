use crate::axis_settings::AxisSettingStore;
use crate::errors::{Cause, ParsingError, RunError};
use crate::frame::{self, FrameKind, Matrix3, Plane};
use crate::interpreter::SourceText;
use crate::output::CellMap;
use crate::types::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A `HashMap` using the non-cryptographic FxHash instead of the default
/// SipHash. Reserved for hot maps with a *closed, trusted* key vocabulary:
/// `axes`, `translation`, `output_keys` — axis/block names fixed at
/// construction, hit millions of times a run. Profiling the 1.1 GB file showed
/// SipHash of these keys (esp. in `update_axis`) as a top cost, and with a
/// closed key set there is nothing to hash-flood.
///
/// NOTE: deliberately *not* used for `symbol_table`, whose keys are
/// user-controlled, unbounded-length variable names parsed from the input.
/// That map stays on SipHash to preserve hash-flooding (DoS) resistance on
/// crafted programs; it is also cold on the CAM-flood workloads that motivated
/// this change, so the default hasher costs nothing there.
pub(crate) type FxMap<K, V> = HashMap<K, V, rustc_hash::FxBuildHasher>;

#[cfg(test)]
thread_local! {
    /// The warnings of the current thread while a test collects them.
    static CAPTURED_WARNINGS: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

/// Emit an interpreter warning to stderr. Callers pass `format_args!(...)` so
/// the message is only formatted at the point of emission.
pub fn emit_warning(args: std::fmt::Arguments) {
    #[cfg(test)]
    {
        let captured = CAPTURED_WARNINGS.with(|warnings| {
            let mut warnings = warnings.borrow_mut();
            warnings.as_mut().map(|list| list.push(args.to_string())).is_some()
        });
        if captured {
            return;
        }
    }
    eprintln!("{}", args);
}

/// Run `run` and return its result with the warnings it emitted on this thread.
#[cfg(test)]
pub fn capture_warnings<T>(run: impl FnOnce() -> T) -> (T, Vec<String>) {
    CAPTURED_WARNINGS.with(|warnings| *warnings.borrow_mut() = Some(Vec::new()));
    let result = run();
    let warnings = CAPTURED_WARNINGS.with(|warnings| warnings.borrow_mut().take());
    (result, warnings.unwrap_or_default())
}

/// Block addresses: per-block values that are emitted to the output like axes,
/// but are not axes (no translation applies) and not user variables. They are
/// non-modal: each value belongs to the block that programs it and is never
/// forward-filled onto later blocks.
///
/// Three families share these semantics:
/// * the circular/helical interpolation parameters `I`, `J`, `K` (arc-centre
///   offsets relative to the start point), `CR` (the arc-radius form) and
///   `TURN` (additional full helix turns), programmed on G2/G3 (and CIP/CT)
///   blocks;
/// * the spline programming addresses `PW` (point weight), `SD` (spline
///   degree) and `PL` (parameter interval length).
///
/// Before these were listed here the arc-centre offsets were silently dropped
/// from the output (they fell through to the user-variable branch), so arcs
/// came out as bare straight-line endpoints.
pub const BLOCK_ADDRESSES: &[&str] = &["I", "J", "K", "CR", "TURN", "PW", "SD", "PL"];

/// NC addresses the interpreter recognizes but does not implement: an
/// assignment to one of these parses as a plain user variable, so the
/// construct it belongs to is NOT interpreted and the resulting motion is
/// wrong. Each gets a loud once-per-run warning - an out-of-scope construct
/// must never be butchered silently.
const UNSUPPORTED_ADDRESSES: &[(&str, &str)] = &[
    ("AR", "arc opening angle (G2/G3 ... AR=)"),
    ("AP", "polar angle (G0..G3 AP= RP=)"),
    ("RP", "polar radius (G0..G3 AP= RP=)"),
    ("I1", "CIP intermediate point (I1= J1= K1=)"),
    ("J1", "CIP intermediate point (I1= J1= K1=)"),
    ("K1", "CIP intermediate point (I1= J1= K1=)"),
];

/// Addresses in the configured axis list that are not channel axes (FGROUP, the per-axis settings).
pub const NON_AXIS_ADDRESSES: &[&str] = &["N", "F", "S", "D", "T"];

/// Which kind of output column an assignment key resolves to. Variables (which
/// never appear as output cells) are represented by the absence of a resolution
/// (see [`State::resolve_output_key`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColKind {
    Axis,
    Block,
    /// Modal value such as FZ: forward-filled.
    Modal,
}

/// Declared type of a user variable (DEF), used to check the values passed in
/// through `variables` and `start` before the main program runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarType {
    Int,
    Real,
    Bool,
    Char,
    /// STRING[n] with its maximum length.
    Str(usize),
}

impl VarType {
    /// The name of the type in the NC language.
    pub fn name(self) -> &'static str {
        match self {
            VarType::Int => "INT",
            VarType::Real => "REAL",
            VarType::Bool => "BOOL",
            VarType::Char => "CHAR",
            VarType::Str(_) => "STRING",
        }
    }

    /// The type of a grammar `data_type` such as `INT` or `STRING[13]`.
    pub fn from_data_type(text: &str) -> Self {
        let upper = text.to_uppercase();
        if let Some(rest) = upper.strip_prefix("STRING") {
            let digits: String = rest.chars().filter(char::is_ascii_digit).collect();
            return VarType::Str(digits.parse().unwrap_or(usize::MAX));
        }
        match upper.as_str() {
            "INT" => VarType::Int,
            "BOOL" => VarType::Bool,
            "CHAR" => VarType::Char,
            _ => VarType::Real,
        }
    }
}

#[derive(Debug, Clone)]
pub struct State {
    /// Local (workpiece) coordinate of every axis a block has positioned. A
    /// frame instruction re-derives these from the machine position it holds
    /// fixed (see [`State::change_frame`]), so they are the WCS values of the
    /// point the machine is at, not the last programmed words.
    pub axes: FxMap<String, f64>,
    /// Numeric variables. Keys are user-controlled variable names parsed from
    /// the input, so this map stays on the default SipHash hasher for
    /// hash-flooding resistance (see [`FxMap`]).
    pub symbol_table: HashMap<String, f64>,
    /// String variables (DEF STRING[n]); kept apart from the numeric
    /// symbol_table - using one in a numeric expression is a loud error.
    pub string_table: HashMap<String, String>,
    pub translation: FxMap<String, f64>,
    /// Fine (additive) part of the programmable translation per axis, in the
    /// coordinates of the frame's parent; `translation` holds the total.
    pub fine: FxMap<String, f64>,
    /// Linear part of the programmable frame over the geometry axes X, Y, Z
    /// (row-major, rotation * scale * mirror): machine XYZ = rotation * local
    /// XYZ + translation. Every other axis gets `axis_scale` and its
    /// translation, so programmed A/B/C orientations are never rotated.
    pub rotation: Matrix3,
    /// Currently selected parent of the programmable frame.
    settable: [f64; 6],
    /// SCALE/ASCALE factor of each non-geometry axis (manual 3.12.2.6 scales
    /// all path, synchronized and positioning axes): machine = factor * local
    /// + translation. An absent axis has factor 1.
    pub axis_scale: FxMap<String, f64>,
    /// Inverse of `rotation`, kept so a frame change can recover the locals.
    inverse: Matrix3,
    /// `rotation` is not the identity. The hot path checks this flag only, so
    /// programs without ROT/SCALE/MIRROR pay nothing for the frame model.
    pub rotated: bool,
    /// Active working plane (G17 default): the RPL rotation axis and the plane
    /// an arc must keep under a rotated frame.
    pub plane: Plane,
    pub axis_identifiers: Vec<String>,
    pub iteration_limit: usize,
    pub axis_index_map: Option<HashMap<String, usize>>,
    pub allow_undefined_variables: bool,
    /// Stack of jump-target sets (labels and block numbers), one per active
    /// `blocks` scope, innermost last. Used by GOTOC to decide whether its
    /// destination exists anywhere on the scope chain before jumping.
    pub jump_scopes: Vec<HashSet<String>>,
    /// Every jump target seen anywhere during the run (never popped), used
    /// for "did you mean" suggestions when a jump destination is not found.
    pub seen_jump_targets: HashSet<String>,
    /// Unsupported NC addresses already warned about (once per run).
    warned_addresses: HashSet<String>,
    /// The synchronized actions skipped so far, for the warning at the end of the run.
    pub(crate) skipped_actions: crate::synchronized_action::SkippedActions,
    /// Axis starts assumed by IC() before any position (axis, machine value), handed to the flattener at block end.
    pub assumed_starts: Vec<(String, f64)>,
    /// The frame the `frame_*` columns and frame events last reported.
    emitted_frame: Option<[f64; 12]>,
    /// The statement behind the next reported frame change.
    pub frame_cause: Option<FrameKind>,
    /// The frame events of the run, set when the output is finished.
    pub frame_events: Option<crate::output::FrameEvents>,
    /// Interned output keys of the geometry axes X, Y, Z (`None` when the axis
    /// is not configured) and of the arc centre offsets I, J, K.
    geometry_keys: [Option<&'static str>; 3],
    arc_offset_keys: [&'static str; 3],
    /// Geometry axes already warned about for being moved by a rotation
    /// before any block positioned them (once per run per axis).
    warned_unpositioned: [bool; 3],
    /// Store line offsets for efficient error reporting. Shared (`Arc`) to
    /// avoid re-copying the offset table when the state is cloned.
    line_offsets: Arc<[usize]>,
    /// The program text, for error messages. Shared with the driver that runs
    /// it, so neither cloning the state nor storing it copies the program.
    input: SourceText,
    /// Registry resolving an assignment key (axis or block address) to its
    /// interned `&'static str` output-column name, so output rows carry `Copy`
    /// keys with no per-row allocation. Keyed by the uppercased name; the
    /// lookup falls back to uppercasing only when a direct (already-uppercase)
    /// hit misses. Built once at construction from the axis identifiers and the
    /// fixed block addresses.
    output_keys: FxMap<String, (ColKind, &'static str)>,
    /// `output_keys` for one-letter keys in either case, indexed by the ASCII
    /// byte: most axis words (X, Y, Z, E, F, ...) resolve without hashing.
    one_letter_keys: [Option<(ColKind, &'static str)>; 128],
    /// Subprogram texts, the external-variable provider and the call stack (#48).
    pub(crate) ext: crate::subprogram::ExtState,
    /// Declared type per variable base name (uppercase), recorded by DEF.
    pub var_types: HashMap<String, VarType>,
    /// Names that exist only because `allow_undefined_variables` gave an
    /// undefined read the value 0. Such a name is defined, not declared.
    implicit_zeros: std::collections::HashSet<String>,
    /// Names assigned without a declaration, when the run collects them.
    pub undeclared: Option<crate::undeclared::UndeclaredNames>,
    /// Set while a DEF initializer is assigned: that assignment is the declaration.
    pub declaring: bool,
    /// Modal G group values (group column, code) at the end of the run, as the
    /// output rows carried them. Filled when the run finishes.
    pub g_groups: Vec<(String, String)>,
    /// The F column value at the end of the run. Filled when the run finishes.
    pub feed: Option<f64>,
    /// The T and transformation column values at the end of the run.
    pub tool: Option<String>,
    pub transformation: Option<String>,
    /// The FGROUP value at the end of the run.
    pub fgroup: Option<String>,
    /// The per-axis settings (axis, value) at the end of the run.
    pub axis_settings: AxisSettingStore,
}

pub(crate) struct SuppressedFrame {
    rotation: Matrix3,
    translation: FxMap<String, f64>,
    fine: FxMap<String, f64>,
    axis_scale: FxMap<String, f64>,
    settable: [f64; 6],
}

/// The text of a line for an error message, with the one fallback for a line that is not there.
pub(crate) fn line_preview(line: Option<&str>) -> String {
    line.unwrap_or("(could not retrieve line)").to_string()
}

/// The name an axis is known by. Axis names are not case-sensitive and the
/// grammar reads only ASCII names, so it is the ASCII upper case.
pub(crate) fn canonical_axis_name(name: &str) -> String {
    name.to_ascii_uppercase()
}

impl State {
    /// The state of a run. It takes only resolved options, so a state with
    /// an unchecked axis name, map key or loop limit cannot be built.
    pub fn new(options: crate::interpreter::RunOptions) -> Self {
        let crate::interpreter::ResolvedOptions {
            axis_identifiers,
            iteration_limit,
            axis_index_map,
            allow_undefined_variables,
        } = options.into_parts();
        debug_assert!(axis_identifiers.iter().all(|axis| *axis == canonical_axis_name(axis)));
        let mut symbols: HashMap<String, f64> = HashMap::new();
        symbols.insert("TRUE".to_string(), 1.0);
        symbols.insert("FALSE".to_string(), 0.0);

        let mut translation = FxMap::default();
        for axis in &axis_identifiers {
            translation.insert(axis.clone(), 0.0);
        }

        // Pre-resolve every output-column key to its interned &'static str
        // once, up front. Axis identifiers are case-insensitive on lookup, so
        // the registry is keyed by the canonical name the identifiers have.
        let mut output_keys: FxMap<String, (ColKind, &'static str)> = FxMap::default();
        for axis in &axis_identifiers {
            let interned = crate::output::intern_column(axis);
            output_keys.insert(axis.clone(), (ColKind::Axis, interned));
        }
        for &block in BLOCK_ADDRESSES {
            // Block addresses are constants; a direct static lookup is enough,
            // but interning keeps a single source of &'static str keys.
            output_keys
                .entry(block.to_string())
                .or_insert((ColKind::Block, crate::output::intern_column(block)));
        }

        // Feed per tooth (modal) and non-modal feed (Axes and spindles 7.2.1, 7.4.10).
        for (name, kind) in [("FZ", ColKind::Modal), ("FB", ColKind::Block)] {
            output_keys
                .entry(name.to_string())
                .or_insert((kind, crate::output::intern_column(name)));
        }

        let mut one_letter_keys = [None; 128];
        for (name, entry) in &output_keys {
            if let [byte] = name.as_bytes() {
                one_letter_keys[byte.to_ascii_uppercase() as usize] = Some(*entry);
                one_letter_keys[byte.to_ascii_lowercase() as usize] = Some(*entry);
            }
        }

        let geometry_keys = frame::AXIS_NAMES.map(|name| output_keys.get(name).map(|(_, key)| *key));
        let arc_offset_keys = ["I", "J", "K"].map(crate::output::intern_column);

        State {
            axes: FxMap::default(),
            symbol_table: symbols,
            string_table: HashMap::new(),
            translation,
            fine: FxMap::default(),
            rotation: frame::IDENTITY,
            settable: [0.0; 6],
            inverse: frame::IDENTITY,
            rotated: false,
            axis_scale: FxMap::default(),
            plane: Plane::G17,
            axis_identifiers,
            iteration_limit,
            axis_index_map,
            allow_undefined_variables,
            jump_scopes: Vec::new(),
            seen_jump_targets: HashSet::new(),
            warned_addresses: HashSet::new(),
            skipped_actions: Default::default(),
            assumed_starts: Vec::new(),
            emitted_frame: None,
            frame_cause: None,
            frame_events: None,
            geometry_keys,
            arc_offset_keys,
            warned_unpositioned: [false; 3],
            line_offsets: Arc::from(Vec::new()),
            input: SourceText::from(""),
            output_keys,
            one_letter_keys,
            ext: crate::subprogram::ExtState::default(),
            var_types: HashMap::new(),
            implicit_zeros: std::collections::HashSet::new(),
            undeclared: None,
            declaring: false,
            g_groups: Vec::new(),
            feed: None,
            tool: None,
            transformation: None,
            fgroup: None,
            axis_settings: AxisSettingStore::default(),
        }
    }

    /// Resolve an assignment key to its output column: `Some((kind, interned
    /// name))` for an axis or block address, or `None` for a user variable
    /// (which is never emitted as an output cell). The common case - a key
    /// already in canonical (uppercase) form - hits without allocating; only a
    /// mixed/lowercase key pays a single `to_uppercase`.
    pub fn resolve_output_key(&self, key: &str) -> Option<(ColKind, &'static str)> {
        if let [byte] = key.as_bytes() {
            return self.one_letter_keys[*byte as usize];
        }
        if let Some(entry) = self.output_keys.get(key) {
            return Some(*entry);
        }
        self.output_keys.get(&key.to_uppercase()).copied()
    }

    /// Warn (once per run per address) when an assignment targets a known
    /// but unsupported NC address: the value lands in the symbol table as a
    /// user variable and the construct it programs is not interpreted.
    /// Cheap on the hot variable path: unsupported addresses are all two
    /// characters, so longer keys return before any lookup.
    pub fn warn_unsupported_address(&mut self, key: &str, line_no: usize) {
        if key.len() != 2 {
            return;
        }
        let upper = key.to_uppercase();
        if let Some((name, what)) = UNSUPPORTED_ADDRESSES.iter().find(|(n, _)| *n == upper) {
            if self.warned_addresses.insert(upper) {
                emit_warning(format_args!(
                    "Warning [line {}]: address '{}' - {} - is not interpreted and is treated as a user variable; the motion it programs will be wrong",
                    line_no, name, what
                ));
            }
        }
    }

    /// Before an assignment stores `key`: list its name when nothing declares
    /// it, or count the use when it is listed. `column` is the 1-based column
    /// of the name when the caller knows it.
    /// An undeclared name that starts with a DIN word is refused (#140):
    /// `M30B=-2` would store a variable M30B and drop both words. `written`
    /// is the target as the program spells it.
    pub fn note_assignment(
        &mut self,
        key: &str,
        written: &str,
        line_no: usize,
        column: Option<usize>,
    ) -> Result<(), RunError> {
        use crate::undeclared::Use;
        if self.declaring {
            return Ok(());
        }
        let base = crate::subprogram::base_name(key);
        self.check_assignment_name(base, Some(key), written, line_no)?;
        let Some(names) = self.undeclared.as_mut() else {
            return Ok(());
        };
        let kind = if base.len() == key.len() {
            Use::Assignment
        } else {
            Use::IndexedAssignment
        };
        if names.count(base, kind) {
            return Ok(());
        }
        if !self.is_declared(key, base) {
            self.list_undeclared(base, kind, line_no, column);
        }
        Ok(())
    }

    /// The name rule of an assignment target (#140): a name that starts with
    /// a DIN word is refused unless something declares it. `key` is `None`
    /// for an array element whose index is not resolved yet, so that the
    /// word is refused before its index can fail for another reason
    /// (`M3ACC[X]=50` without an `axis_index_map`).
    pub fn check_assignment_name(
        &self,
        base: &str,
        key: Option<&str>,
        written: &str,
        line_no: usize,
    ) -> Result<(), RunError> {
        if self.declaring || !crate::words::starts_with_a_din_word(base) {
            return Ok(());
        }
        let declared = match key {
            Some(key) => self.is_declared(key, base),
            None => self.is_declared_array(base),
        };
        if declared {
            return Ok(());
        }
        let used_as = crate::words::NameUse::Assignment;
        let preview = self.line_preview(line_no);
        // What declares a name is the run's to know: a DEF that ran, an input, an earlier assignment.
        Err(crate::words::invalid_name_error(base, written, used_as, line_no, preview).at_run(Cause::Declared))
    }

    /// Whether something declares an array named `base`: a declaration, a
    /// name the control defines, or an element that exists.
    fn is_declared_array(&self, base: &str) -> bool {
        let is_element = |key: &String| key.len() != base.len() && crate::subprogram::base_name(key) == base;
        self.var_types.contains_key(base)
            || crate::undeclared::is_predefined(base)
            || self
                .symbol_table
                .keys()
                .any(|key| is_element(key) && !self.is_implicit_zero(key, base))
            || self.string_table.keys().any(is_element)
    }

    /// Give `key`, which nothing defines, the value 0, as
    /// `allow_undefined_variables` asks of an undefined read. The read does
    /// not declare the name, so the name rule of a later assignment still
    /// applies (`R1=M30B` then `M30B=-2`, or `M30B=M30B+1`).
    pub fn initialize_undefined(&mut self, key: &str, line_no: usize) {
        self.note_undefined_read(key, line_no);
        self.symbol_table.insert(key.to_string(), 0.0);
        self.implicit_zeros.insert(key.to_string());
    }

    /// Store `value` in the numeric variable `key` and return what it holds:
    /// an INT rounds the value, and one outside its range is a run error on
    /// `line_no` (manual 4.1.1.16, alarm 14096).
    #[inline]
    pub fn store_number(&mut self, key: String, value: f64, line_no: usize) -> Result<f64, RunError> {
        let value = self.typed_number(&key, value, line_no)?;
        self.symbol_table.insert(key, value);
        Ok(value)
    }

    /// The type of the variable `key` when the run knows it: its declaration,
    /// or REAL for an R parameter (manual 4.1.1.2). A name known only by its
    /// value (an input, a system variable, an undeclared assignment) has none.
    pub fn declared_type(&self, key: &str) -> Option<VarType> {
        self.var_types
            .get(crate::subprogram::base_name(key))
            .copied()
            .or_else(|| crate::start::is_r_parameter(key).then_some(VarType::Real))
    }

    /// The value the numeric variable `key` holds when it is assigned `value`.
    #[inline]
    pub fn typed_number(&self, key: &str, value: f64, line_no: usize) -> Result<f64, RunError> {
        // Only a DEF or a PROC parameter gives a name a type.
        if self.var_types.is_empty() {
            return Ok(value);
        }
        match self.declared_type(key) {
            Some(VarType::Int) => crate::arith::to_int(value).ok_or_else(|| self.int_range_error(key, value, line_no)),
            // A name of another or of no known type keeps the value.
            _ => Ok(value),
        }
    }

    #[cold]
    fn int_range_error(&self, key: &str, value: f64, line_no: usize) -> RunError {
        ParsingError::ValueOutOfRange {
            line_no,
            preview: self.line_preview(line_no),
            name: key.to_string(),
            value,
            expected: crate::arith::INT_RANGE.to_string(),
        }
        .at_run(Cause::Value)
    }

    /// Record that the main program declares `base`, which ends an implicit
    /// initialisation of that name. A program level below it tracks its own
    /// declarations as locals, and the caller's names keep their standing.
    pub fn note_declaration(&mut self, base: &str) {
        if self.ext.frames.is_empty() && !self.implicit_zeros.is_empty() {
            self.implicit_zeros
                .retain(|key| crate::subprogram::base_name(key) != base);
        }
    }

    /// Whether `key` exists only through an undefined read. A local of the
    /// current program level (a DEF or a PROC parameter) is declared, also
    /// when the caller has an implicit name of the same spelling.
    fn is_implicit_zero(&self, key: &str, base: &str) -> bool {
        self.implicit_zeros.contains(key) && !self.ext.frames.last().is_some_and(|frame| frame.locals.contains(base))
    }

    /// Whether something declares the assignment target `key`, whose name
    /// without an index is `base`: a variable that was declared, supplied or
    /// assigned, a declared array, or a name the control defines. A name that
    /// only an undefined read initialised is not declared.
    fn is_declared(&self, key: &str, base: &str) -> bool {
        // Asked first: it needs no table, and an R parameter is the usual target.
        crate::undeclared::is_predefined(base)
            || (self.symbol_table.contains_key(key) && !self.is_implicit_zero(key, base))
            || self.string_table.contains_key(key)
            // An index outside a declared array is no undeclared name.
            || (base.len() != key.len() && self.var_types.contains_key(base))
    }

    /// Count a read of a variable that exists, when its name is listed.
    #[inline]
    pub fn note_read(&mut self, key: &str) {
        if let Some(names) = self.undeclared.as_mut() {
            if !names.is_empty() {
                names.count(crate::subprogram::base_name(key), crate::undeclared::Use::Read);
            }
        }
    }

    /// A read of a name nothing defines, which `allow_undefined_variables` turns into 0.
    pub fn note_undefined_read(&mut self, key: &str, line_no: usize) {
        use crate::undeclared::Use;
        let Some(names) = self.undeclared.as_mut() else {
            return;
        };
        let base = crate::subprogram::base_name(key);
        if !names.count(base, Use::Read) && !crate::undeclared::is_predefined(base) {
            self.list_undeclared(base, Use::Read, line_no, None);
        }
    }

    fn list_undeclared(&mut self, base: &str, kind: crate::undeclared::Use, line_no: usize, column: Option<usize>) {
        let line_text = self.get_line(line_no).unwrap_or("").to_string();
        let entry = crate::undeclared::UndeclaredName {
            name: base.to_string(),
            line_no,
            col_no: column.unwrap_or_else(|| crate::undeclared::column_of(&line_text, base)),
            subprogram: self
                .ext
                .frames
                .last()
                .map(|frame| frame.name.clone())
                .unwrap_or_default(),
            line_text,
            assignments: 0,
            indexed_assignments: 0,
            reads: 0,
        };
        if let Some(names) = self.undeclared.as_mut() {
            names.add(entry, kind);
        }
    }

    /// The error a run that rejects undeclared assignments ends with, if it listed any name.
    pub fn undeclared_error(&self) -> Option<ParsingError> {
        let names = self.undeclared.as_ref()?.names();
        let first = names.first()?;
        Some(ParsingError::UndeclaredNames {
            line_no: first.line_no,
            column: first.col_no,
            preview: first.line_text.clone(),
            name: first.name.clone(),
            place: if first.subprogram.is_empty() {
                String::new()
            } else {
                format!(" of subprogram {}", first.subprogram)
            },
            list: names.iter().map(|n| n.name.as_str()).collect::<Vec<_>>().join(", "),
            names: names.to_vec(),
        })
    }

    /// Warn once per run and pole word that polar coordinates are not interpreted.
    pub fn warn_pole_definition(&mut self, code: &str, line_no: usize) {
        if self.warned_addresses.insert(code.to_string()) {
            emit_warning(format_args!(
                "Warning [line {}]: pole definition '{}' is not interpreted; positions programmed with AP and RP will be wrong",
                line_no, code
            ));
        }
    }

    /// True if a jump target (canonical key) is defined in any scope on the
    /// currently active scope chain.
    pub fn jump_target_visible(&self, key: &str) -> bool {
        self.jump_scopes.iter().any(|scope| scope.contains(key))
    }

    /// Sets the input text (copied once) and pre-calculates line offsets.
    #[cfg(any(test, feature = "bench-experiments"))]
    pub fn set_input(&mut self, input: &str) {
        self.set_source(SourceText::from(input));
    }

    /// Shares the program text with the caller (no copy) and pre-calculates
    /// line offsets for efficient access.
    pub fn set_source(&mut self, source: SourceText) {
        self.line_offsets = source
            .as_str()
            .match_indices('\n')
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
            .into();
        self.input = source;
    }

    /// Switch the program text diagnostics refer to, returning the previous
    /// one. A subprogram call swaps its text in and the caller's back out.
    pub(crate) fn swap_source(&mut self, source: SourceText, line_offsets: Arc<[usize]>) -> (SourceText, Arc<[usize]>) {
        (
            std::mem::replace(&mut self.input, source),
            std::mem::replace(&mut self.line_offsets, line_offsets),
        )
    }

    /// Gets a line from the input by line number (1-based indexing)
    pub fn get_line(&self, line_no: usize) -> Option<&str> {
        if line_no == 0 {
            return None;
        }
        let start = if line_no == 1 {
            0
        } else {
            self.line_offsets.get(line_no - 2).map(|&i| i + 1)?
        };
        let input = self.input.as_str();
        let end = self.line_offsets.get(line_no - 1).copied().unwrap_or(input.len());
        Some(&input[start..end])
    }

    /// The text of line `line_no` for an error message.
    pub(crate) fn line_preview(&self, line_no: usize) -> String {
        line_preview(self.get_line(line_no))
    }

    /// Checks if a given key is a valid axis identifier
    pub fn is_axis(&self, key: &str) -> bool {
        self.canonical_axis(key).is_some()
    }

    /// The canonical name of the configured axis that `name` names, `None`
    /// when it names none. This is the one resolver for an axis name that
    /// comes from outside the program, such as a key of `start`: the name is
    /// taken as written, without regard to ASCII case (#170).
    pub fn canonical_axis(&self, name: &str) -> Option<String> {
        let axis = canonical_axis_name(name);
        self.axis_identifiers.contains(&axis).then_some(axis)
    }

    /// The canonical name of the channel axis that `name` names. The
    /// configured axis list also holds the addresses N, F, S, D and T, which
    /// FGROUP and the per-axis settings reject.
    pub fn canonical_channel_axis(&self, name: &str) -> Option<String> {
        self.canonical_axis(name)
            .filter(|axis| !NON_AXIS_ADDRESSES.contains(&axis.as_str()))
    }

    /// Whether `name`, written in any case, names a channel axis.
    pub fn is_channel_axis(&self, name: &str) -> bool {
        self.canonical_channel_axis(name).is_some()
    }

    /// The output columns of the channel axes.
    pub fn channel_axis_columns(&self) -> Vec<&'static str> {
        self.axis_identifiers
            .iter()
            .filter(|axis| self.is_channel_axis(axis))
            .map(|axis| crate::output::intern_column(axis))
            .collect()
    }

    /// The channel axes, comma-separated, for error messages.
    pub fn channel_axes(&self) -> String {
        let axes: Vec<&str> = self
            .axis_identifiers
            .iter()
            .map(String::as_str)
            .filter(|axis| self.is_channel_axis(axis))
            .collect();
        axes.join(", ")
    }

    /// Checks if a given key is a block address (e.g. spline PW/SD/PL)
    pub fn is_block_address(&self, key: &str) -> bool {
        BLOCK_ADDRESSES.contains(&key.to_uppercase().as_str())
    }

    fn reported_frame(&self) -> [f64; 12] {
        let mut frame = [0.0; 12];
        for row in 0..3 {
            frame[row * 3..row * 3 + 3].copy_from_slice(&self.rotation[row]);
            frame[9 + row] = self.geometry_keys[row].map_or(0.0, |key| self.get_translation(key));
        }
        frame
    }

    /// [`State::change_frame`] that names `kind` as the cause of the change. A
    /// statement that leaves the frame as it was names nothing, so a change
    /// that is still to be reported keeps its own cause.
    pub fn change_frame_as(
        &mut self,
        kind: Option<FrameKind>,
        change: impl FnOnce(&mut Self) -> Result<(), RunError>,
    ) -> Result<(), RunError> {
        let before = self.reported_frame();
        self.change_frame(change)?;
        if kind.is_some() && self.reported_frame() != before {
            self.frame_cause = kind;
        }
        Ok(())
    }

    /// The programmable frame as `[R row-major, t]` with what changed it, when
    /// the frame is reported and it differs from what the last row carried.
    pub fn take_frame_change(&mut self) -> Option<([f64; 12], FrameKind)> {
        if !self.ext.include_frame && !self.ext.include_frame_events {
            return None;
        }
        // Taken even without a change: a frame that went and came back names no later change.
        let cause = self.frame_cause.take();
        let frame = self.reported_frame();
        if self.emitted_frame == Some(frame) {
            return None;
        }
        let kind = cause.unwrap_or(if self.emitted_frame.is_none() {
            FrameKind::Start
        } else {
            FrameKind::Unknown
        });
        self.emitted_frame = Some(frame);
        Some((frame, kind))
    }

    pub fn get_translation(&self, axis: &str) -> f64 {
        *self.translation.get(axis).unwrap_or(&0.0)
    }

    /// Resets all translation values to zero.
    pub fn reset_translations(&mut self) {
        for value in self.translation.values_mut() {
            *value = 0.0;
        }
    }

    /// Delete the whole programmable frame, translation and rotation: what an
    /// absolute frame instruction does before applying its own values
    /// (manual 3.12.2.1, "deletes all previously programmed frames").
    pub fn reset_frame(&mut self) {
        self.reset_translations();
        self.fine.clear();
        let [x, y, z, a, b, c] = self.settable;
        let linear = frame::rpy_rotation(a, b, c);
        self.set_linear(linear).expect("a settable frame is rigid");
        for (axis, value) in frame::AXIS_NAMES.iter().zip([x, y, z]) {
            if value != 0.0 {
                self.translation.insert(axis.to_string(), value);
            }
        }
        self.axis_scale.clear();
    }

    fn programmable_geometry(&self) -> (Matrix3, [f64; 3]) {
        let [x, y, z, a, b, c] = self.settable;
        let r = frame::rpy_rotation(a, b, c);
        let inverse = std::array::from_fn(|i| std::array::from_fn(|j| r[j][i]));
        let origin = [x, y, z];
        let delta = std::array::from_fn(|i| self.get_translation(frame::AXIS_NAMES[i]) - origin[i]);
        (frame::multiply(&inverse, &self.rotation), frame::apply(&inverse, delta))
    }

    /// Keep the programmable frame relative to its new parent. The caller decides whether
    /// the axes describe a restart in workpiece coordinates or a stationary frame switch.
    fn install_settable(&mut self, pose: [f64; 6]) {
        if self.settable == pose {
            return;
        }
        let (linear, translation) = self.programmable_geometry();
        let [x, y, z, a, b, c] = pose;
        let r = frame::rpy_rotation(a, b, c);
        self.set_linear(frame::multiply(&r, &linear))
            .expect("a rigid parent preserves orthogonal columns");
        for ((key, offset), origin) in frame::AXIS_NAMES
            .iter()
            .zip(frame::apply(&r, translation))
            .zip([x, y, z])
        {
            self.translation.insert(key.to_string(), offset + origin);
        }
        self.settable = pose;
    }

    pub fn select_work_offset(&mut self, code: &str, line_no: usize, restart: bool) -> Result<(), RunError> {
        let Some(table) = self.ext.work_offsets.as_ref() else {
            return Ok(());
        };
        let pose = if code == "G500" {
            [0.0; 6]
        } else {
            *table.get(code).ok_or_else(|| {
                ParsingError::with_context(
                    line_no,
                    self.get_line(line_no).unwrap_or("").to_string(),
                    "work offset".to_string(),
                    format!("work offset {code} is not defined in work_offsets"),
                )
                .at_run(Cause::Machine)
            })?
        };
        if self.settable == pose {
            return Ok(());
        }
        if restart {
            self.install_settable(pose);
        } else {
            self.change_frame_as(Some(FrameKind::WorkOffset), |state| {
                state.install_settable(pose);
                Ok(())
            })?;
        }
        self.check_rotation_axes(line_no, self.get_line(line_no).unwrap_or(""))
    }

    pub(crate) fn begin_offset_block<'a>(
        &mut self,
        words: impl Iterator<Item = &'a str>,
        line_no: usize,
    ) -> Result<Option<SuppressedFrame>, RunError> {
        let mut suppress = false;
        for word in words {
            let code = crate::modal_groups::normalize_g_command(word);
            if matches!(
                crate::modal_groups::classify_g_command(&code),
                Some(("gg08_work_offset", _))
            ) {
                self.select_work_offset(&code, line_no, false)?;
            }
            suppress |= matches!(code.as_str(), "G53" | "G153" | "SUPA" | "G74" | "G75");
        }
        if !suppress {
            return Ok(None);
        }
        let saved = SuppressedFrame {
            rotation: self.rotation,
            translation: self.translation.clone(),
            fine: self.fine.clone(),
            axis_scale: self.axis_scale.clone(),
            settable: self.settable,
        };
        self.change_frame_as(Some(FrameKind::Suppress), |state| {
            state.settable = [0.0; 6];
            state.reset_frame();
            Ok(())
        })?;
        Ok(Some(saved))
    }

    pub(crate) fn end_offset_block(&mut self, saved: Option<SuppressedFrame>) -> Result<(), RunError> {
        if let Some(saved) = saved {
            self.change_frame_as(Some(FrameKind::Restore), |state| {
                state.settable = saved.settable;
                state.translation = saved.translation;
                state.fine = saved.fine;
                state.axis_scale = saved.axis_scale;
                state
                    .set_linear(saved.rotation)
                    .expect("restore the validated linear frame");
                Ok(())
            })?;
        }
        Ok(())
    }

    /// SCALE/ASCALE factor of a non-geometry axis.
    #[inline]
    pub fn axis_factor(&self, axis: &str) -> f64 {
        if self.axis_scale.is_empty() {
            return 1.0;
        }
        *self.axis_scale.get(axis).unwrap_or(&1.0)
    }

    /// Machine value of a non-geometry axis: factor * local + translation.
    #[inline]
    pub fn other_machine(&self, axis: &str, local: f64) -> f64 {
        local * self.axis_factor(axis) + self.get_translation(axis)
    }

    /// Local value of a non-geometry axis at a machine value.
    pub fn other_local(&self, axis: &str, machine: f64) -> f64 {
        (machine - self.get_translation(axis)) / self.axis_factor(axis)
    }

    /// ASCALE on a non-geometry axis multiplies its factor; SCALE has reset it first.
    pub fn chain_axis_scale(&mut self, axis: &str, factor: f64) {
        *self.axis_scale.entry(axis.to_string()).or_insert(1.0) *= factor;
    }

    /// Install the linear part of the frame. `Err` holds the reason when it is
    /// not a rotation times per-axis scale and mirror factors.
    pub fn set_linear(&mut self, linear: Matrix3) -> Result<(), &'static str> {
        let inverse = frame::inverse(&linear).ok_or("the frame is singular (a scale factor of 0)")?;
        if !frame::columns_orthogonal(&linear) {
            return Err("the frame shears the axes (a rotation after unequal scale factors)");
        }
        self.rotation = linear;
        self.inverse = inverse;
        self.rotated = !frame::is_identity(&linear);
        Ok(())
    }

    /// Run a frame instruction with the machine position held: a frame change
    /// is not a motion, the control re-derives the workpiece coordinates of the
    /// point it is at (`$AA_IW` changes, `$AA_IM` does not), so the locals are
    /// recomputed from the machine position taken before `change`.
    pub fn change_frame(&mut self, change: impl FnOnce(&mut Self) -> Result<(), RunError>) -> Result<(), RunError> {
        let (machine, positioned) = self.machine_snapshot();
        let others: Vec<(String, f64)> = self
            .axes
            .iter()
            .filter(|(key, _)| frame::geometry_index(key).is_none())
            .map(|(key, local)| (key.clone(), self.other_machine(key, *local)))
            .collect();
        change(self)?;
        self.store_geometry_locals(machine, positioned);
        for (key, machine_value) in others {
            let local = self.other_local(&key, machine_value);
            self.axes.insert(key, local);
        }
        Ok(())
    }

    /// Track the working plane from a G17/G18/G19 command.
    pub fn set_plane(&mut self, code: &str) {
        if let Some(plane) = Plane::from_code(code) {
            self.plane = plane;
        }
    }

    /// Chain a rotation, scale or mirror onto the programmable frame.
    /// `absolute` (ROT, SCALE, MIRROR) first deletes the frame, translation
    /// included; additive (AROT, ...) chains onto the current frame, so the
    /// values refer to the already transformed axes (manual 3.12.2.4 example
    /// 3: AROT Y90 then AROT Z90 turns about the rotated Z).
    pub fn compose_frame(
        &mut self,
        linear: Matrix3,
        absolute: bool,
        line_no: usize,
        preview: &str,
    ) -> Result<(), RunError> {
        if absolute {
            self.reset_frame();
        }
        if let Err(reason) = self.set_linear(frame::multiply(&self.rotation, &linear)) {
            return Err(ParsingError::UnsupportedStatement {
                line_no,
                preview: preview.to_string(),
                statement: "This frame instruction".to_string(),
                hint: format!(
                    "{reason}. A Sinumerik frame holds one rotation with per-axis scale and mirror \
                     factors, and what the control makes of this chain is not modeled."
                ),
            }
            .at_run(Cause::Modal));
        }
        self.check_rotation_axes(line_no, preview)
    }

    fn check_rotation_axes(&self, line_no: usize, preview: &str) -> Result<(), RunError> {
        // A geometry axis that is not configured cannot report the motion a
        // rotation would give it, so the frame must not mix it with another.
        for (index, key) in self.geometry_keys.iter().enumerate() {
            if key.is_none() && frame::couples_axis(&self.rotation, index) {
                return Err(ParsingError::with_context(
                    line_no,
                    preview.to_string(),
                    "frame rotation".to_string(),
                    format!(
                        "the rotation moves geometry axis {}, which is not a configured axis ({})",
                        frame::AXIS_NAMES[index],
                        self.axis_identifiers.join(", ")
                    ),
                )
                .at_run(Cause::Machine));
            }
        }
        Ok(())
    }

    /// ATRANS: add an offset in the current (possibly rotated) workpiece
    /// system, so a geometry-axis delta is rotated into machine components
    /// (manual 3.12.2.1: the additive reference point is the last programmed
    /// frame; 3.12.2.4 example 2 programs ATRANS X5 after AROT Y30).
    pub fn add_translation(&mut self, axis: &str, delta: f64, line_no: usize, preview: &str) -> Result<(), RunError> {
        if !self.is_axis(axis) {
            return Err(ParsingError::UnexpectedAxis {
                axis: axis.to_string(),
                axes: self.axis_identifiers.join(", "),
                line_no,
                preview: preview.to_string(),
            }
            .at_run(Cause::Machine));
        }
        match frame::geometry_index(axis).filter(|_| self.rotated) {
            Some(column) => {
                for row in 0..3 {
                    let Some(key) = self.geometry_keys[row] else { continue };
                    let component = self.rotation[row][column] * delta;
                    *self.translation.entry(key.to_string()).or_insert(0.0) += component;
                }
            }
            None => {
                // An offset after a scale is scaled (manual 3.12.2.6 note).
                let scaled = match frame::geometry_index(axis) {
                    Some(_) => delta,
                    None => delta * self.axis_factor(axis),
                };
                let current = self.get_translation(axis);
                self.translation.insert(axis.to_string(), current + scaled);
            }
        }
        Ok(())
    }

    /// ATRANS: [`State::add_translation`], counted as fine offset (manual
    /// 3.12.2.3: ATRANS adds to the fine component).
    pub fn add_fine_translation(
        &mut self,
        axis: &str,
        delta: f64,
        line_no: usize,
        preview: &str,
    ) -> Result<(), RunError> {
        // The frame's own linear part gives the offset in parent coordinates.
        let (linear, _) = self.programmable_geometry();
        self.add_translation(axis, delta, line_no, preview)?;
        match frame::geometry_index(axis) {
            Some(column) => {
                for (row, name) in frame::AXIS_NAMES.iter().enumerate() {
                    let component = linear[row][column] * delta;
                    if component != 0.0 {
                        *self.fine.entry(name.to_string()).or_insert(0.0) += component;
                    }
                }
            }
            None => {
                let scaled = delta * self.axis_factor(axis);
                *self.fine.entry(axis.to_string()).or_insert(0.0) += scaled;
            }
        }
        Ok(())
    }

    /// G58 (`fine` false) or G59 (`fine` true): replace the coarse or the fine
    /// translation of one axis and keep the other part (manual 3.12.2.3).
    pub fn set_translation_part(&mut self, axis: &str, value: f64, fine: bool) {
        let old_fine = self.fine.get(axis).copied().unwrap_or(0.0);
        let index = frame::geometry_index(axis);
        let total = match index {
            Some(index) => self.programmable_geometry().1[index],
            None => self.get_translation(axis),
        };
        let delta = if fine {
            value - old_fine
        } else {
            value + old_fine - total
        };
        if fine {
            self.fine.insert(axis.to_string(), value);
        }
        match index {
            Some(column) => {
                // The parent (settable frame) turns the axis into machine components.
                let [_, _, _, a, b, c] = self.settable;
                let parent = frame::rpy_rotation(a, b, c);
                for row in 0..3 {
                    let Some(key) = self.geometry_keys[row] else { continue };
                    let component = parent[row][column] * delta;
                    *self.translation.entry(key.to_string()).or_insert(0.0) += component;
                }
            }
            None => {
                self.translation.insert(axis.to_string(), total + delta);
            }
        }
    }

    /// Local X, Y, Z plus a flag per axis saying whether it has a position.
    /// An unpositioned axis counts as local 0, which reaches no machine value
    /// that is read: the rotation never couples it to a positioned axis (see
    /// [`State::pull_in_coupled`]).
    fn local_geometry(&self) -> ([f64; 3], [bool; 3]) {
        let mut local = [0.0; 3];
        let mut positioned = [false; 3];
        for (index, name) in frame::AXIS_NAMES.iter().enumerate() {
            if let Some(value) = self.axes.get(*name) {
                local[index] = *value;
                positioned[index] = true;
            }
        }
        (local, positioned)
    }

    /// Machine X, Y, Z under the active frame: rotation * local + translation.
    pub fn machine_geometry(&self) -> [f64; 3] {
        let (local, _) = self.local_geometry();
        let mut machine = frame::apply(&self.rotation, local);
        for (index, name) in frame::AXIS_NAMES.iter().enumerate() {
            machine[index] += self.get_translation(name);
        }
        machine
    }

    /// Machine X, Y, Z with every unpositioned axis at machine 0, the value a
    /// frame change or a coupling rotation has to assume for it.
    fn machine_snapshot(&self) -> ([f64; 3], [bool; 3]) {
        let (_, positioned) = self.local_geometry();
        let mut machine = self.machine_geometry();
        for (value, positioned) in machine.iter_mut().zip(positioned) {
            if !positioned {
                *value = 0.0;
            }
        }
        (machine, positioned)
    }

    /// Mark every unpositioned geometry axis the rotation couples to a
    /// positioned one (either direction, closed transitively) as positioned,
    /// warning once per axis that it is taken at machine 0. The invariant
    /// this keeps: the rotation never mixes positioned and unpositioned axes.
    fn pull_in_coupled(&mut self, positioned: &mut [bool; 3]) {
        loop {
            let mut changed = false;
            for row in 0..3 {
                let Some(key) = self.geometry_keys[row] else { continue };
                if positioned[row] {
                    continue;
                }
                let coupled = (0..3).any(|other| {
                    other != row
                        && positioned[other]
                        && (self.rotation[row][other].abs() > frame::EPS
                            || self.rotation[other][row].abs() > frame::EPS)
                });
                if !coupled {
                    continue;
                }
                positioned[row] = true;
                changed = true;
                if !self.warned_unpositioned[row] {
                    self.warned_unpositioned[row] = true;
                    emit_warning(format_args!(
                        "Warning: the frame rotation couples axis {} to a positioned axis before any block positioned it; assuming it is at machine position 0 (a real control would use the actual axis position).",
                        key
                    ));
                }
            }
            if !changed {
                return;
            }
        }
    }

    /// Local X, Y, Z of a machine point under the active frame: L^-1 (machine - t).
    fn local_of_machine(&self, machine: [f64; 3]) -> [f64; 3] {
        let mut shifted = machine;
        for (index, name) in frame::AXIS_NAMES.iter().enumerate() {
            shifted[index] -= self.get_translation(name);
        }
        frame::apply(&self.inverse, shifted)
    }

    /// Store the local coordinates of `machine` for every positioned geometry
    /// axis, after pulling in the axes the rotation couples to them.
    fn store_geometry_locals(&mut self, machine: [f64; 3], mut positioned: [bool; 3]) {
        self.pull_in_coupled(&mut positioned);
        let local = self.local_of_machine(machine);
        for (index, name) in frame::AXIS_NAMES.iter().enumerate() {
            if positioned[index] {
                self.axes.insert(name.to_string(), local[index]);
            }
        }
    }

    /// First position of a geometry axis under a rotation: the axes the
    /// rotation couples to it get the local coordinates of machine 0, so the
    /// block's machine target is defined once the caller stores this axis.
    fn couple_first_position(&mut self, index: usize) {
        let (machine, mut positioned) = self.machine_snapshot();
        let before = positioned;
        positioned[index] = true;
        self.pull_in_coupled(&mut positioned);
        let local = self.local_of_machine(machine);
        for (axis, name) in frame::AXIS_NAMES.iter().enumerate() {
            if positioned[axis] && !before[axis] && axis != index {
                self.axes.insert(name.to_string(), local[axis]);
            }
        }
    }

    /// Write the machine coordinate of a just-updated axis into the output row.
    /// Under a rotation a geometry axis cannot be emitted alone: the machine
    /// X, Y and Z all depend on the local X, Y and Z, so the whole triple is
    /// (re)written. Without a rotation this is the plain local + translation.
    #[inline]
    pub fn insert_machine_axis(&mut self, skey: &'static str, local_value: f64, last: &mut CellMap) {
        if self.rotated && frame::geometry_index(skey).is_some() {
            self.insert_rotated_geometry(last);
            return;
        }
        last.insert(skey, Value::Float(self.other_machine(skey, local_value)));
    }

    /// Emit every positioned geometry axis: under a rotation any of them can
    /// move when one is programmed. An axis the rotation couples to a
    /// positioned one was pulled in when the coupling arose, so it is
    /// positioned here too; an uncoupled unpositioned axis stays absent.
    fn insert_rotated_geometry(&mut self, last: &mut CellMap) {
        let (_, positioned) = self.local_geometry();
        let machine = self.machine_geometry();
        for row in 0..3 {
            let Some(key) = self.geometry_keys[row] else { continue };
            if positioned[row] {
                last.insert(key, Value::Float(machine[row]));
            }
        }
    }

    /// End-of-block frame work for the arc parameters I/J/K and CR: the centre
    /// offset vector is transformed with the frame and CR scaled, so the row
    /// stays consistent with its machine X/Y/Z. That only models arcs that
    /// stay circles in the machine plane with the programmed sense of
    /// rotation; any other frame under an arc block is an error.
    pub fn finish_block_frame(
        &mut self,
        last: &mut CellMap,
        line_no: usize,
        flattening: bool,
    ) -> Result<Option<Matrix3>, RunError> {
        if !self.rotated {
            return Ok(None);
        }
        let mut offsets = [0.0; 3];
        let mut programmed = [false; 3];
        for (index, key) in self.arc_offset_keys.iter().enumerate() {
            if let Some(Value::Float(value)) = last.get(key) {
                offsets[index] = *value;
                programmed[index] = true;
            }
        }
        let radius = match last.get("CR") {
            Some(Value::Float(value)) => Some(*value),
            _ => None,
        };
        if !programmed.iter().any(|p| *p) && radius.is_none() {
            return Ok(None);
        }
        let normal = self.plane.normal_axis();
        let Some(scale) = frame::plane_similarity(&self.rotation, normal) else {
            if flattening
                && self.ext.work_offsets.is_some()
                && (0..3).all(|c| ((0..3).map(|r| self.rotation[r][c].powi(2)).sum::<f64>() - 1.0).abs() < frame::EPS)
            {
                // Leave I/J/K in the programmed plane. The flattener rotates its samples to G500.
                return Ok(Some(self.rotation));
            }
            return Err(ParsingError::UnsupportedStatement {
                line_no,
                preview: self.get_line(line_no).unwrap_or("").to_string(),
                statement: format!(
                    "A circular arc under a frame that tilts, mirrors or unevenly scales the {} plane",
                    self.plane.code()
                ),
                hint: "Arcs are modeled only while the programmable frame rotates about the \
                       normal of the active plane (RPL, or ROT/AROT about that axis) and scales \
                       both plane axes by one factor. A tilted arc plane and a circle scaled into \
                       an ellipse are not flattened, and a mirrored arc would need its G2/G3 \
                       direction reversed."
                    .to_string(),
            }
            .at_run(Cause::Modal));
        };
        let transformed = frame::apply(&self.rotation, offsets);
        for (index, key) in self.arc_offset_keys.iter().enumerate() {
            if programmed[index] || transformed[index].abs() > frame::EPS {
                last.insert(key, Value::Float(transformed[index]));
            }
        }
        if let Some(radius) = radius {
            last.insert("CR", Value::Float(radius * scale));
        }
        Ok(None)
    }

    /// Updates an axis value in local coordinates (without translation). The
    /// machine coordinate for the output row is derived separately by
    /// [`State::insert_machine_axis`].
    pub fn update_axis(&mut self, key: &str, local_value: f64) -> Result<(), RunError> {
        // Store the local coordinate. Get-mut first: after the first block that
        // moves an axis, the key already exists, so the common path overwrites
        // in place and allocates no String (HashMap::insert would take the key
        // by value and allocate `key.to_string()` on every row).
        match self.axes.get_mut(key) {
            Some(slot) => *slot = local_value,
            None => {
                if self.rotated {
                    if let Some(index) = frame::geometry_index(key) {
                        self.couple_first_position(index);
                    }
                }
                self.axes.insert(key.to_string(), local_value);
            }
        }
        Ok(())
    }

    /// Gets the current local coordinate for an axis
    pub fn get_axis_local(&self, key: &str) -> Option<f64> {
        self.axes.get(key).copied()
    }

    /// Gets the current machine coordinate for an axis: rotation * local +
    /// translation for a geometry axis, local + translation for any other.
    pub fn get_axis_machine(&self, key: &str) -> Option<f64> {
        let local = *self.axes.get(key)?;
        if self.rotated {
            if let Some(index) = frame::geometry_index(key) {
                return Some(self.machine_geometry()[index]);
            }
        }
        Some(self.other_machine(key, local))
    }

    /// The array index `axis_index_map` gives an axis, written in any case.
    pub fn get_axis_index(&self, axis: &str, line_no: usize, preview: &str) -> Result<usize, RunError> {
        // The map is keyed by canonical name (`canonical_axis_index_map`).
        self.axis_index_map
            .as_ref()
            .and_then(|map| map.get(&canonical_axis_name(axis)).copied())
            .ok_or_else(|| {
                ParsingError::MissingAxisMapping {
                    line_no,
                    preview: preview.to_string(),
                    axis: axis.to_string(),
                }
                .at_run(Cause::Machine)
            })
    }

    /// Snapshot the end-of-run state for the Python-facing `.state` dict. The
    /// numeric maps (`axes`, `symbol_table`, `translation`) and the string
    /// variables (`string_table`, from `DEF STRING`) are carried apart because
    /// they have different value types; the Python binding renders them as one
    /// dict `{axes, symbol_table, translation, rotation, string_table,
    /// g_groups, feed}`, the shape `start` accepts.
    #[allow(dead_code)]
    pub fn final_state(&self) -> FinalState {
        let mut translation = self.translation.clone();
        let rotation = if self.settable != [0.0; 6] {
            let (linear, offset) = self.programmable_geometry();
            for (key, value) in frame::AXIS_NAMES.iter().zip(offset) {
                translation.insert(key.to_string(), value);
            }
            linear
        } else {
            self.rotation
        };
        // A settable frame has XYZ even when the caller configured fewer axes.
        // Restart input accepts translations only for the configured axes.
        if self.ext.work_offsets.is_some() {
            for (key, configured) in frame::AXIS_NAMES.iter().zip(self.geometry_keys) {
                if configured.is_none() {
                    translation.remove(*key);
                }
            }
        }
        FinalState {
            axes: self.axes.clone(),
            symbol_table: self.symbol_table.clone(),
            translation,
            fine_translation: self
                .fine
                .iter()
                .filter(|(_, value)| **value != 0.0)
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
            axis_scale: self.axis_scale.clone(),
            rotation,
            string_table: self.string_table.clone(),
            frame_events: self.frame_events.clone(),
            undeclared_names: self.undeclared.clone(),
            g_groups: self.g_groups.clone(),
            feed: self.feed,
            tool: self.tool.clone(),
            transformation: self.transformation.clone(),
            fgroup: self.fgroup.clone(),
            axis_settings: self.axis_settings.clone(),
        }
    }
}

/// End-of-run interpreter state handed to Python as the `.state` dict. The
/// numeric sub-tables keep their `f64` values; `string_table` carries the
/// `DEF STRING` variables (a numeric sub-dict cannot hold them). The Python
/// binding turns this into `{axes, symbol_table, translation, rotation,
/// string_table, g_groups, feed, tool, transformation, fgroup}` plus one
/// key per `AxisSetting`.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)] // fields read only by the python-feature bindings, not the bin
pub struct FinalState {
    pub axes: FxMap<String, f64>,
    pub symbol_table: HashMap<String, f64>,
    pub translation: FxMap<String, f64>,
    /// Fine (ATRANS, G59) part of `translation` per axis; absent means 0.
    pub fine_translation: FxMap<String, f64>,
    /// SCALE/ASCALE factor of each scaled non-geometry axis.
    pub axis_scale: FxMap<String, f64>,
    /// Linear part of the programmable frame (row-major; machine = rotation *
    /// local + translation for X, Y, Z), with scale and mirror folded in. The
    /// identity when no rotation, scale or mirror is active.
    pub rotation: Matrix3,
    pub string_table: HashMap<String, String>,
    /// Frame changes with their output row, when `include_frame_events` was set on a batch run.
    pub frame_events: Option<crate::output::FrameEvents>,
    /// Names assigned without a declaration, when the run collected them.
    pub undeclared_names: Option<crate::undeclared::UndeclaredNames>,
    /// Modal G group values at the end of the run, sorted by group.
    pub g_groups: Vec<(String, String)>,
    /// The F column value at the end of the run.
    pub feed: Option<f64>,
    pub tool: Option<String>,
    pub transformation: Option<String>,
    pub fgroup: Option<String>,
    /// The per-axis settings, each sorted by axis.
    pub axis_settings: AxisSettingStore,
}

/// The one rule of `iteration_limit`: it bounds the body passes of one loop
/// entry (WHILE, FOR, LOOP, REPEAT) and the backward jumps of one scope pass.
#[derive(Clone, Debug, Default)]
pub(crate) struct PassCounter(usize);

impl PassCounter {
    /// Count one pass; the pass that reaches the limit fails at `line_no`.
    pub(crate) fn count(&mut self, state: &State, line_no: usize) -> Result<(), RunError> {
        self.0 += 1;
        if self.0 >= state.iteration_limit {
            return Err(ParsingError::LoopLimit {
                limit: state.iteration_limit.to_string(),
                line_no,
                preview: state.line_preview(line_no),
            }
            .at_run(Cause::Flow));
        }
        Ok(())
    }
}
