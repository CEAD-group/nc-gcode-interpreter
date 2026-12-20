//! Static block check: every refusal that the words of a block and the names
//! given to the run decide, without program state.
//!
//! The interpreter runs it when it executes a block, so a refused block that
//! is never reached raises nothing. The source map (#163) runs it on every
//! block and reports the same error as the block's diagnostic. The fast line
//! decoder claims no line this check can refuse.
//!
//! The names are the [`Registry`]: the supplied and the required subprograms,
//! the subprograms that replace M functions, the variables the external
//! provider serves, and whether the source is the main program.
//!
//! Not covered, because the run decides them (each such error names its
//! [`crate::errors::Cause`] where it is made): values, whether an operand is
//! a number or a string, the axes and work offsets of the machine, what the
//! provider answers, the text of a called subprogram, jump destinations and
//! the modal state.

use crate::errors::ParsingError;
use crate::interpret_rules::{call_parts, unwrap_lone_operand, CallParts, FRAME_KEYWORDS, ORIENTATION_FRAME_COMMANDS};
use crate::types::{Pair, Rule};

/// The names given to a run, uppercased.
pub(crate) struct Registry<'a> {
    /// Whether the name is among the supplied subprograms.
    pub is_subprogram: &'a dyn Fn(&str) -> bool,
    /// Whether the name must be supplied when a block calls it.
    pub is_required: &'a dyn Fn(&str) -> bool,
    /// The subprogram that replaces the M function of this number, when it
    /// is not among the supplied subprograms.
    pub missing_m_function: &'a dyn Fn(u32) -> Option<String>,
    /// Whether the external provider serves the variable of this name.
    pub is_external: &'a dyn Fn(&str) -> bool,
    /// The block is in the main program, which no call binds parameters for.
    pub main_program: bool,
}

/// The line number and line text an error at `pair` shows.
pub(crate) type Locate<'a> = &'a dyn Fn(&Pair<Rule>) -> (usize, String);

/// Proof that [`check_block`] accepted the block being interpreted. The
/// functions that rely on a rule of the check take one, so a path that
/// skips the check does not compile.
#[derive(Clone, Copy)]
pub(crate) struct Checked(());

/// The most M functions one block holds: the row has five M cells.
pub(crate) const MAX_M_CODES: usize = 5;

/// Refuse `block` when its words cannot run as written.
pub(crate) fn check_block(block: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<Checked, ParsingError> {
    let items = block.clone().into_inner();
    if let Some(marker) = items.clone().next().filter(|item| item.as_rule() == Rule::skip_marker) {
        return Err(skip_marker_error(&marker, locate));
    }
    let mut m_codes = 0;
    let mut calls = false;
    let words = items
        .clone()
        .try_for_each(|item| check_item(&item, registry, locate, &mut m_codes, &mut calls));
    // The rules about a whole block come first and need a call, so a block
    // without one is read once. On an error the calls after it are not counted yet.
    if calls || words.is_err() {
        mixed_preset(items.clone(), locate)?;
        call_order(items, locate)?;
    }
    words.map(|()| Checked(()))
}

/// Refuse the head or closer on a `structure_line` of the map when its
/// operands cannot be evaluated. The run checks the same head with the block
/// that holds its statement.
#[cfg_attr(not(test), allow(dead_code))] // The CLI binary has no map.
pub(crate) fn check_structure_line(line: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    line.clone()
        .into_inner()
        .try_for_each(|part| head_words(&part, registry, locate))
}

/// The rules about the head of a control structure.
fn head_words(head: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    if head.as_rule() == Rule::for_head {
        if let Some(counter) = head
            .clone()
            .into_inner()
            .find(|part| part.as_rule() == Rule::assignment)
        {
            if let Some(name) = counter
                .clone()
                .into_inner()
                .next()
                .and_then(|target| served_name(&target, registry))
            {
                return Err(context_error(
                    &counter,
                    "FOR statement",
                    format!(
                        "FOR counter '{name}' is an external variable; a counter must be a variable of the program"
                    ),
                    locate,
                ));
            }
            assignment_word(&counter, registry, locate)?;
        }
    }
    check_operands(head, registry, locate)
}

/// The assignments among the words of a definition or a frame instruction.
fn assignment_words(item: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    item.clone()
        .into_inner()
        .filter(|word| word.as_rule() == Rule::assignment)
        .try_for_each(|word| assignment_word(&word, registry, locate))
}

/// The name of the assignment target or operand `pair` (a `variable` or
/// `variable_array`), uppercased, when the external provider serves it.
pub(crate) fn served_name(pair: &Pair<Rule>, registry: &Registry) -> Option<String> {
    let name_pair;
    let name = match pair.as_rule() {
        Rule::variable => pair.as_str().trim(),
        Rule::variable_array => {
            name_pair = pair.clone().into_inner().next()?;
            name_pair.as_str()
        }
        _ => return None,
    };
    // Most names are written in capitals, and every assignment of a block comes here.
    let upper = if name.bytes().any(|byte| !byte.is_ascii() || byte.is_ascii_lowercase()) {
        std::borrow::Cow::Owned(name.to_uppercase())
    } else {
        std::borrow::Cow::Borrowed(name)
    };
    (registry.is_external)(&upper).then(|| upper.into_owned())
}

/// The actual-position system variable an array reference names (`$AA_IW[X]`).
pub(crate) fn actual_position_name(pair: &Pair<Rule>) -> Option<String> {
    let name_pair = pair.clone().into_inner().next()?;
    if pair.as_rule() != Rule::variable_array || name_pair.as_rule() != Rule::nc_variable {
        return None;
    }
    let name = name_pair.as_str().to_uppercase();
    (name == "$AA_IW" || name == "$AA_IM").then_some(name)
}

/// What an assignment may put where, as far as the names decide: a frame
/// value goes to a served variable only, a served variable takes no
/// incremental value, and an actual position that the provider does not
/// serve cannot be written.
fn assignment_word(assignment: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    // A frame value and an incremental value have a bracket, an actual position a dollar; most assignments have neither.
    if !assignment.as_str().bytes().any(|byte| byte == b'(' || byte == b'$') {
        return Ok(());
    }
    let mut parts = assignment.clone().into_inner();
    let (Some(target), Some(value)) = (parts.next(), parts.next()) else {
        return Ok(());
    };
    let assigned = unwrap_lone_operand(value).as_rule();
    let served = served_name(&target, registry);
    match (served, assigned) {
        (None, Rule::frame_chain) => Err(context_error(
            assignment,
            "frame assignment",
            format!(
                "a frame value can only be assigned to a variable served by `external_variables`; '{}' is not",
                target.as_str().trim()
            ),
            locate,
        )),
        (Some(name), Rule::axis_increment) => Err(context_error(
            assignment,
            "external variable",
            format!("'{name}' is an external variable; only a plain expression can be assigned to it"),
            locate,
        )),
        (None, _) => match actual_position_name(&target) {
            Some(name) => Err(context_error(
                &target,
                "actual-position system variable",
                format!("{name} is a read-only actual position; it cannot be assigned"),
                locate,
            )),
            None => Ok(()),
        },
        (Some(_), _) => Ok(()),
    }
}

/// The rules about one item of a block.
fn check_item(
    item: &Pair<Rule>,
    registry: &Registry,
    locate: Locate,
    m_codes: &mut usize,
    calls: &mut bool,
) -> Result<(), ParsingError> {
    match item.as_rule() {
        Rule::statement => {
            let Some(word) = item.clone().into_inner().next() else {
                return Ok(());
            };
            match word.as_rule() {
                Rule::non_returning_function_call => {
                    *calls = true;
                    call_word(&word, registry, locate)?;
                }
                Rule::g_command => g_word(&word, locate)?,
                Rule::g_command_numbered => {
                    if let Some(inner) = word.clone().into_inner().next() {
                        g_word(&inner, locate)?;
                    }
                }
                Rule::m_command => {
                    *m_codes += 1;
                    m_word(&word, *m_codes, registry, locate)?;
                }
                Rule::assignment => assignment_word(&word, registry, locate)?,
                _ => {}
            }
            check_operands(&word, registry, locate)
        }
        Rule::control => item.clone().into_inner().try_for_each(|part| match part.as_rule() {
            // The body blocks are checked when they run.
            Rule::if_statement
            | Rule::while_statement
            | Rule::for_statement
            | Rule::loop_statement
            | Rule::repeat_until_statement => part
                .into_inner()
                .filter(|child| {
                    matches!(
                        child.as_rule(),
                        Rule::if_head | Rule::while_head | Rule::for_head | Rule::until_line
                    )
                })
                .try_for_each(|head| head_words(&head, registry, locate)),
            _ => {
                return_arguments(&part, locate)?;
                check_operands(&part, registry, locate)
            }
        }),
        Rule::frame_op => {
            frame_words(item, locate)?;
            assignment_words(item, registry, locate)?;
            check_operands(item, registry, locate)
        }
        Rule::definition => {
            assignment_words(item, registry, locate)?;
            check_operands(item, registry, locate)
        }
        Rule::proc_header => {
            unbound_parameters(item, registry, locate)?;
            // A call binds the defaults and checks them again, for its own line.
            check_operands(item, registry, locate)
        }
        _ => Ok(()),
    }
}

fn context_error(pair: &Pair<Rule>, context: &str, message: String, locate: Locate) -> ParsingError {
    let (line_no, preview) = locate(pair);
    ParsingError::with_context(line_no, preview, context.to_string(), message)
}

/// Whether a skipped block runs depends on the skip levels the operator
/// activates, which the program text does not say.
fn skip_marker_error(marker: &Pair<Rule>, locate: Locate) -> ParsingError {
    let (line_no, preview) = locate(marker);
    ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("The block skip marker '{}'", marker.as_str()),
        hint: "Whether a skipped block runs depends on the skip levels the operator activates \
               (manual 3.2.2.5), which the program does not say. Remove the marker to run the block, \
               or remove the block."
            .to_string(),
    }
}

/// The error for a skip marker in front of a control-structure keyword, which
/// the structure scan raises before the run: skipping the line would change
/// the nesting of every block after it.
pub(crate) fn skipped_structure_error(line_no: usize, line: &str, keyword: &str) -> ParsingError {
    ParsingError::UnsupportedStatement {
        line_no,
        preview: line.to_string(),
        statement: format!("A block skip marker on the {keyword} line"),
        hint: "Whether a skipped block runs depends on the skip levels the operator activates \
               (manual 3.2.2.5), which the program does not say. Remove the marker."
            .to_string(),
    }
}

/// `PRESETON` and `PRESETONS` stand alone in their block (manual 4.8.5): next
/// to motion words the row could not tell the preset values from the movement.
fn mixed_preset<'i>(items: impl Iterator<Item = Pair<'i, Rule>>, locate: Locate) -> Result<(), ParsingError> {
    let mut preset: Option<Pair<Rule>> = None;
    let mut others = 0;
    for item in items {
        match item.as_rule() {
            Rule::block_number | Rule::label_def | Rule::comment => {}
            Rule::statement => {
                let call = item
                    .clone()
                    .into_inner()
                    .next()
                    .filter(|inner| inner.as_rule() == Rule::non_returning_function_call)
                    .filter(|inner| crate::output::is_preset_call(inner.as_str()));
                match call {
                    Some(call) if preset.is_none() => preset = Some(call),
                    _ => others += 1,
                }
            }
            _ => others += 1,
        }
    }
    match preset {
        Some(call) if others > 0 => {
            let name = call_parts(&call).name;
            Err(context_error(
                &call,
                &name,
                format!("{name} must be alone in the block (manual 4.8.5)"),
                locate,
            ))
        }
        _ => Ok(()),
    }
}

/// A block holds one subprogram call: the output row has one call cell, and
/// a second call would silently replace the first. A repeat count before the
/// name would otherwise run the call once or set a variable P.
fn call_order<'i>(items: impl Iterator<Item = Pair<'i, Rule>>, locate: Locate) -> Result<(), ParsingError> {
    let mut first: Option<Pair<Rule>> = None;
    let mut count_before: Option<Pair<Rule>> = None;
    for statement in items.filter(|p| p.as_rule() == Rule::statement) {
        let Some(item) = statement.clone().into_inner().next() else {
            continue;
        };
        if item.as_rule() == Rule::assignment
            && item
                .as_str()
                .split('=')
                .next()
                .is_some_and(|lhs| lhs.trim().eq_ignore_ascii_case("P"))
        {
            count_before.get_or_insert(item);
            continue;
        }
        if item.as_rule() != Rule::non_returning_function_call {
            continue;
        }
        let call = item;
        let parts = call_parts(&call);
        // `P3` ahead of a call parses as a call named P3.
        let count_shaped = parts.name.len() > 1
            && parts.name.starts_with('P')
            && parts.name[1..].bytes().all(|b| b.is_ascii_digit())
            && !parts.text.contains('(');
        if count_shaped && first.is_none() && count_before.is_none() {
            count_before = Some(call);
            continue;
        }
        let is_g_keyword = !parts.text.contains('(')
            && !parts.pcall
            && parts.repetitions.is_none()
            && crate::modal_groups::classify_g_command(&parts.name).is_some();
        if is_g_keyword {
            continue;
        }
        if let Some(count) = count_before.as_ref().filter(|_| first.is_none()) {
            return Err(context_error(
                count,
                "subprogram call",
                format!(
                    "{} before the call {}: a repeat count follows the subprogram name (manual 4.2.3.3)",
                    count.as_str().trim(),
                    call.as_str().trim()
                ),
                locate,
            ));
        }
        if let Some(first) = &first {
            return Err(context_error(
                &call,
                "subprogram call",
                format!(
                    "{} follows the call {} in the same block; program one call per block",
                    call.as_str().trim(),
                    first.as_str().trim()
                ),
                locate,
            ));
        }
        first = Some(call);
    }
    Ok(())
}

/// Whether the call is the predefined procedure `FGROUP(...)`.
pub(crate) fn is_fgroup(parts: &CallParts) -> bool {
    parts.name == "FGROUP" && parts.text.contains('(')
}

/// Whether the call is `PRESETON(...)` or `PRESETONS(...)`.
pub(crate) fn is_preset(parts: &CallParts) -> bool {
    (parts.name == "PRESETON" || parts.name == "PRESETONS") && parts.text.contains('(')
}

/// The run count of a literal `P<n>`, `None` for `P=<expression>`.
pub(crate) fn literal_repetitions(repetitions: &Pair<Rule>) -> Option<f64> {
    let literal = repetitions.clone().into_inner().next()?;
    (literal.as_rule() == Rule::call_repetitions_literal)
        .then(|| literal.as_str()[1..].parse::<f64>().unwrap_or(f64::NAN))
}

/// The run count as the control takes it (manual 4.2.3.3): an INT from 1 to 9999.
pub(crate) fn repetition_count(value: f64) -> Result<u32, String> {
    if value.fract() != 0.0 || !(1.0..=9999.0).contains(&value) {
        return Err(format!(
            "the number of program repetitions must be an integer from 1 to 9999, got {value}"
        ));
    }
    Ok(value as u32)
}

fn call_word(call: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    let parts = call_parts(call);
    let name = parts.name.as_str();
    let decorated = parts.pcall || parts.repetitions.is_some();
    if is_fgroup(&parts) {
        if decorated {
            return Err(context_error(
                call,
                "FGROUP",
                "FGROUP is a predefined procedure; PCALL and a repeat count do not apply".to_string(),
                locate,
            ));
        }
        return Ok(());
    }
    if is_preset(&parts) {
        return preset_arguments(call, &parts, locate);
    }
    if let Some(repetitions) = &parts.repetitions {
        if let Some(Err(message)) = literal_repetitions(repetitions).map(repetition_count) {
            return Err(context_error(repetitions, "subprogram call", message, locate));
        }
    }
    if (registry.is_subprogram)(name) {
        // An omitted argument leaves no trace in the parse tree, so the
        // arguments after it would bind to the wrong parameters.
        if omits_argument(&parts) {
            return Err(context_error(
                call,
                &format!("call of subprogram {name}"),
                "omitted arguments are not supported".to_string(),
                locate,
            ));
        }
        return Ok(());
    }
    if (registry.is_required)(name) {
        return Err(context_error(
            call,
            "subprogram call",
            format!("{name} is a required subprogram and is not among the supplied subprograms"),
            locate,
        ));
    }
    if parts.text.contains('(') {
        return Ok(());
    }
    // A frame instruction is read as one only at the start of a block
    // (manual 3.12.2.1); here it follows another statement, and `G1 MIRROR X0`
    // would move X to 0. The G table does not hold every frame keyword (CROTS).
    if FRAME_KEYWORDS.iter().any(|kw| kw.eq_ignore_ascii_case(name)) {
        let (line_no, preview) = locate(call);
        return Err(ParsingError::UnsupportedStatement {
            line_no,
            preview,
            statement: format!("The frame instruction {} after another statement", name),
            hint: "Frame instructions must be programmed in a separate NC block \
                   (manual 3.12.2.1)."
                .to_string(),
        });
    }
    // Read as a plain modal word, every following block would be in the wrong frame.
    if ORIENTATION_FRAME_COMMANDS
        .iter()
        .any(|kw| kw.eq_ignore_ascii_case(name))
    {
        let (line_no, preview) = locate(call);
        return Err(ParsingError::UnsupportedStatement {
            line_no,
            preview,
            statement: format!("The frame rotation {}", name.to_uppercase()),
            hint: "TOFRAME, TOROT and PAROT rotate the frame to the tool or workpiece \
                   orientation, which depends on machine kinematics the interpreter does \
                   not model. Program the rotation with ROT/AROT instead."
                .to_string(),
        });
    }
    if crate::modal_groups::classify_g_command(name).is_some() {
        if decorated {
            return Err(context_error(
                call,
                "subprogram call",
                format!("{name} is a G command, not a subprogram: PCALL and P do not apply"),
                locate,
            ));
        }
        return Ok(());
    }
    // Y2O, X10Y20 or N10G55 cannot be a call by name; calling it would lose the move (#140).
    if looks_like_axis_word_typo(name) {
        let (line_no, preview) = locate(call);
        return Err(unseparated_words_error(parts.text.trim(), line_no, preview));
    }
    Ok(())
}

/// Whether the call leaves an argument out (`F(,1)`, `F(1,,2)`).
fn omits_argument(parts: &CallParts) -> bool {
    parts.arguments.as_ref().is_some_and(|arguments| {
        // Commas inside a string literal separate nothing.
        let mut quoted = false;
        let text: String = arguments
            .as_str()
            .chars()
            .filter(|&c| {
                quoted ^= c == '"';
                !quoted && c != '"' && !c.is_whitespace()
            })
            .collect();
        text.starts_with(',') || text.contains(",,")
    })
}

/// The argument list of PRESETON and PRESETONS, as far as its text decides.
fn preset_arguments(call: &Pair<Rule>, parts: &CallParts, locate: Locate) -> Result<(), ParsingError> {
    let name = parts.name.as_str();
    if parts.pcall || parts.repetitions.is_some() {
        return Err(context_error(
            call,
            name,
            format!("{name} is a predefined procedure; PCALL and a repeat count do not apply"),
            locate,
        ));
    }
    // The grammar skips an omitted argument, which would shift the pairs after it.
    let omitted = omits_argument(parts);
    if omitted {
        return Err(context_error(
            call,
            name,
            format!("{name} does not take omitted arguments"),
            locate,
        ));
    }
    let count = parts
        .arguments
        .as_ref()
        .map_or(0, |arguments| arguments.clone().into_inner().count());
    if count == 0 || count % 2 == 1 || count > 16 {
        return Err(context_error(
            call,
            name,
            format!("{name} takes one to eight pairs of an axis and its new actual value"),
            locate,
        ));
    }
    Ok(())
}

/// An M function: a block holds at most [`MAX_M_CODES`], and one that a
/// subprogram replaces needs that subprogram.
fn m_word(word: &Pair<Rule>, count: usize, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    if count > MAX_M_CODES {
        let (line_no, preview) = locate(word);
        return Err(ParsingError::TooManyMCommands {
            line_no,
            preview,
            message: "Too many M commands in a single block".to_string(),
        });
    }
    let Some(number) = m_function_number(word.as_str()) else {
        return Ok(());
    };
    match (registry.missing_m_function)(number) {
        Some(name) => Err(context_error(
            word,
            "M function replacement",
            format!("M{number} is mapped to subprogram {name}, which is not among the supplied subprograms"),
            locate,
        )),
        None => Ok(()),
    }
}

/// The number of an M word as written (`M6`, `m06`).
pub(crate) fn m_function_number(word: &str) -> Option<u32> {
    word.trim().trim_start_matches(['M', 'm']).parse().ok()
}

/// A function an expression may call.
struct Function {
    name: &'static str,
    /// The fewest and the most arguments it takes.
    arguments: (usize, usize),
}

const fn function(name: &'static str, least: usize, most: usize) -> Function {
    Function {
        name,
        arguments: (least, most),
    }
}

/// The functions of the expression evaluator (manual 4.1.3 and 4.1.4).
const FUNCTIONS: &[Function] = &[
    function("SIN", 1, 1),
    function("COS", 1, 1),
    function("TAN", 1, 1),
    function("ASIN", 1, 1),
    function("ACOS", 1, 1),
    function("ATAN2", 2, 2),
    function("SQRT", 1, 1),
    function("ABS", 1, 1),
    function("POT", 1, 1),
    function("TRUNC", 1, 1),
    function("ROUND", 1, 1),
    function("ROUNDUP", 1, 1),
    function("MINVAL", 2, 2),
    function("MAXVAL", 2, 2),
    function("BOUND", 3, 3),
    function("LN", 1, 1),
    function("EXP", 1, 1),
    function("INDEX", 2, 2),
    function("RINDEX", 2, 2),
    function("MINDEX", 2, 2),
    function("MATCH", 2, 2),
    function("NUMBER", 1, 1),
    function("STRLEN", 1, 1),
    function("ISNUMBER", 1, 1),
    function("SUBSTR", 2, 3),
    function("SPRINT", 1, usize::MAX),
];

/// Each function with the fewest and the most arguments it takes.
#[cfg(test)]
pub(crate) fn function_table() -> impl Iterator<Item = (&'static str, usize, usize)> {
    FUNCTIONS
        .iter()
        .map(|function| (function.name, function.arguments.0, function.arguments.1))
}

/// Why the function `name` (uppercase) cannot be called with `actual` arguments.
pub(crate) enum FunctionError {
    Unknown,
    /// The fewest arguments the function takes.
    Arity(usize),
}

/// Whether the evaluator has the function `name` (uppercase) for `actual` arguments.
pub(crate) fn function_call(name: &str, actual: usize) -> Result<(), FunctionError> {
    let function = FUNCTIONS
        .iter()
        .find(|function| function.name == name)
        .ok_or(FunctionError::Unknown)?;
    let (least, most) = function.arguments;
    if (least..=most).contains(&actual) {
        Ok(())
    } else {
        Err(FunctionError::Arity(least))
    }
}

/// The most indices a variable of the program has (manual 4.1.1.1).
pub(crate) const MAX_INDICES: usize = 3;

/// Refuse the operands under `pair` that no run can evaluate: a function the
/// evaluator does not have or with the wrong number of arguments, a read of
/// FGREF, and an array reference with more than `MAX_INDICES` indices. Also run on the defaults of a PROC header when a call binds them.
pub(crate) fn check_operands(pair: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    // Both need a bracket; most words have none.
    if !pair.as_str().bytes().any(|byte| byte == b'(' || byte == b'[') {
        return Ok(());
    }
    for operand in pair.clone().descendants() {
        match operand.as_rule() {
            Rule::arith_fun => function_word(&operand, locate)?,
            Rule::variable_array => {
                let indices = operand
                    .clone()
                    .into_inner()
                    .nth(1)
                    .map_or(0, |indices| indices.into_inner().count());
                if indices > MAX_INDICES && served_name(&operand, registry).is_none() {
                    // Without a location, as before the check held this rule.
                    return Err(ParsingError::ParseError {
                        message: "Invalid number of indices for variable array".to_string(),
                    });
                }
            }
            Rule::primary => {
                let read = operand.clone().into_inner().next();
                if let Some(array) = read.filter(|read| reads_fgref(read, registry)) {
                    let (line_no, preview) = locate(&array);
                    // The value lives only in the output rows, and the control default before the first write is not known.
                    return Err(ParsingError::UnsupportedStatement {
                        line_no,
                        preview,
                        statement: format!("Reading {}", array.as_str().trim()),
                        hint: "FGREF can be set but not read back.".to_string(),
                    });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn function_word(call: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    let mut parts = call.clone().into_inner();
    let Some(name) = parts.next() else {
        return Ok(());
    };
    let actual = parts.next().map_or(0, |arguments| arguments.into_inner().count());
    let upper = name.as_str().to_uppercase();
    match function_call(&upper, actual) {
        Ok(()) => Ok(()),
        Err(FunctionError::Unknown) => Err(context_error(
            call,
            "expression",
            format!("'{upper}' is not a known arithmetic function"),
            locate,
        )),
        Err(FunctionError::Arity(expected)) => {
            let (line_no, preview) = locate(call);
            Err(ParsingError::InvalidFunctionArity {
                line_no,
                preview,
                name: name.as_str().to_string(),
                expected,
                actual,
            })
        }
    }
}

/// Whether `read` is an element of FGREF that the provider does not serve.
fn reads_fgref(read: &Pair<Rule>, registry: &Registry) -> bool {
    read.as_rule() == Rule::variable_array && is_fgref(read) && !(registry.is_external)("FGREF")
}

/// Whether an array reference names FGREF.
pub(crate) fn is_fgref(pair: &Pair<Rule>) -> bool {
    pair.clone()
        .into_inner()
        .next()
        .is_some_and(|name| name.as_rule() == Rule::identifier && name.as_str().eq_ignore_ascii_case("FGREF"))
}

/// A PROC header with parameters in the main program: no call binds them.
fn unbound_parameters(header: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    let has_parameters = header.clone().into_inner().any(|p| p.as_rule() == Rule::proc_params);
    if has_parameters && registry.main_program {
        return Err(context_error(
            header,
            "subprogram header",
            "this program declares parameters, so it can only run as a subprogram: call it from a main program \
             and pass its text in `subprograms`"
                .to_string(),
            locate,
        ));
    }
    Ok(())
}

/// What the words of a ROT, SCALE or MIRROR block may name.
pub(crate) struct GeometryFamily {
    /// The family in error messages.
    pub what: &'static str,
    /// `RPL=` is a word of the block.
    pub rpl: bool,
    /// Axes other than X, Y and Z are words of the block.
    pub others: bool,
    /// The values are solid angles.
    solid: bool,
}

/// The family of the frame instruction `op` (uppercase), `None` for TRANS,
/// the G codes and the other instructions whose words are axis values.
pub(crate) fn geometry_family(op: &str) -> Option<GeometryFamily> {
    let family = |what, rpl, others, solid| GeometryFamily {
        what,
        rpl,
        others,
        solid,
    };
    match op {
        "ROT" | "AROT" => Some(family("rotation", true, false, false)),
        "ROTS" | "AROTS" | "CROTS" => Some(family("rotation", false, false, true)),
        "SCALE" | "ASCALE" => Some(family("scaling", false, true, false)),
        "MIRROR" | "AMIRROR" => Some(family("mirroring", false, false, false)),
        _ => None,
    }
}

/// What a G25, G26 or pole block takes besides axis values, and the words of
/// its refusal.
pub(crate) fn limit_words(op: &str) -> Option<(&'static [&'static str], &'static str)> {
    match op {
        "G25" | "G26" => Some((&["S"], "G25 and G26 take axis values and spindle speeds")),
        "G110" | "G111" | "G112" => Some((&["AP", "RP"], "A pole definition takes axis values, AP and RP")),
        _ => None,
    }
}

/// The words of a frame instruction, as far as their text decides: what each
/// may name, that its value is a number, and which words go together.
fn frame_words(frame_op: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    let mut parts = frame_op.clone().into_inner();
    let Some(keyword) = parts.next() else {
        return Ok(());
    };
    let op = crate::modal_groups::normalize_g_command(keyword.as_str());
    if let Some((_, takes)) = limit_words(&op) {
        for word in parts {
            let mut inner = word.clone().into_inner();
            let (Some(target), Some(value)) = (inner.next(), inner.next()) else {
                continue;
            };
            let numeric = matches!(
                unwrap_lone_operand(value).as_rule(),
                Rule::value | Rule::expression | Rule::axis_increment
            );
            if !numeric {
                let key = target.as_str().to_uppercase();
                return Err(context_error(
                    &word,
                    "frame instruction",
                    format!("{takes}, not '{key}'"),
                    locate,
                ));
            }
        }
        return Ok(());
    }
    let Some(family) = geometry_family(&op) else {
        return Ok(());
    };
    let context = format!("frame {}", family.what);
    let mut angles = [false; 3];
    let mut rpl = false;
    let mut words = 0;
    for word in parts {
        words += 1;
        let mut inner = word.clone().into_inner();
        let (Some(target), Some(value)) = (inner.next(), inner.next()) else {
            continue;
        };
        let name = target.as_str().trim().to_uppercase();
        if !matches!(unwrap_lone_operand(value).as_rule(), Rule::value | Rule::expression) {
            let noun = if family.what == "rotation" {
                "angle in degrees"
            } else {
                "value"
            };
            return Err(context_error(
                &word,
                &context,
                format!("{name}= expects a numeric {noun}"),
                locate,
            ));
        }
        if family.rpl && name == "RPL" {
            rpl = true;
            continue;
        }
        match crate::frame::geometry_index(&name) {
            Some(index) if angles[index] => {
                return Err(context_error(
                    &word,
                    &context,
                    format!("axis {name} is programmed twice"),
                    locate,
                ));
            }
            Some(index) => angles[index] = true,
            // Whether the name is an axis of the machine is the run's to say.
            None if family.others => {}
            None => {
                return Err(context_error(
                    &word,
                    &context,
                    format!(
                        "a frame {} is modeled for the geometry axes X, Y, Z only; '{name}' is not one of them",
                        family.what
                    ),
                    locate,
                ));
            }
        }
    }
    let programmed = angles.iter().filter(|angle| **angle).count();
    if rpl && programmed > 0 {
        return Err(context_error(
            frame_op,
            "frame rotation",
            "RPL= cannot be combined with X/Y/Z angles in one block (manual 3.12.2.4 lists them as \
             alternative syntaxes)"
                .to_string(),
            locate,
        ));
    }
    // A bare instruction has no angle and resets or keeps the frame.
    if !family.solid || words == 0 || programmed == 1 {
        return Ok(());
    }
    if programmed == 2 {
        let (line_no, preview) = locate(frame_op);
        return Err(ParsingError::UnsupportedStatement {
            line_no,
            preview,
            statement: format!("{op} with two solid angles"),
            hint: "The Sinumerik manuals describe the two-angle form in two ways that give \
                   different rotations (which axis each angle tilts), so it is not interpreted \
                   until it is checked against a control. One solid angle, or ROT/AROT, is supported."
                .to_string(),
        });
    }
    Err(context_error(
        frame_op,
        "frame rotation",
        format!("{op} takes at most two solid angles; a third would over-define the plane (manual 3.12.2.5)"),
        locate,
    ))
}

/// G group 3 words take the axis values of their block, which are no target
/// position; an unknown G number is alarm 12470 on a control.
fn g_word(word: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    let written = word.as_str().trim();
    let code = crate::modal_groups::normalize_g_command(written);
    if matches!(code.as_str(), "G58" | "G59" | "G25" | "G26" | "G110" | "G111" | "G112") {
        let (line_no, preview) = locate(word);
        return Err(ParsingError::UnsupportedStatement {
            line_no,
            preview,
            statement: format!("{code} after another statement"),
            hint: format!("{code} takes the axis values of its block and must start a separate NC block."),
        });
    }
    if crate::modal_groups::classify_g_command(&code).is_none() {
        let (line_no, preview) = locate(word);
        return Err(ParsingError::UnknownGCommand {
            line_no,
            preview,
            code: written.to_uppercase(),
        });
    }
    Ok(())
}

/// `RET(<target>, ...)` continues at a block of the caller.
fn return_arguments(part: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    if part.as_rule() == Rule::return_statement
        && part
            .clone()
            .into_inner()
            .any(|inner| inner.as_rule() == Rule::function_arguments)
    {
        return Err(context_error(
            part,
            "RET",
            "RET with arguments (a return target) is not supported".to_string(),
            locate,
        ));
    }
    Ok(())
}

/// True for words that look like an axis word with a typo or a missing
/// space: a letter directly followed by a digit, with more letters later
/// (Y2O, X10Y20, N10G55). A subprogram called by its name starts with two
/// letters or an underscore and a letter (manual 4.2.1.2), so such a word is
/// never a call; `L10` (an L subprogram number) has no later letter.
pub(crate) fn looks_like_axis_word_typo(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.next().is_some_and(|c| c.is_ascii_digit())
        && chars.any(|c| c.is_ascii_alphabetic())
}

/// The error for a parenless word of the [`looks_like_axis_word_typo`] shape
/// (#140): reading it as a call would silently drop the words it holds.
fn unseparated_words_error(name: &str, line_no: usize, preview: String) -> ParsingError {
    ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("The word '{name}'"),
        hint: "It is not a subprogram name, which starts with two letters or an underscore and a letter \
               (manual 4.2.1.2). Separate the words with spaces (N10 G55 instead of N10G55), or correct \
               the axis word (Y20 instead of Y2O)."
            .to_string(),
    }
}
