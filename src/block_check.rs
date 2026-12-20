//! Static block check: every refusal that a block's words and the supplied
//! subprogram names decide, without program state.
//!
//! The interpreter runs it when it executes a block, so a refused block that
//! is never reached raises nothing. The source map (#163) runs it on every
//! block and reports the same error as the block's diagnostic. The fast line
//! decoder claims no line this check can refuse.
//!
//! Not covered, because they need the run: values and expressions (undefined
//! variables, types, function arguments), jump destinations, axis names
//! (the configured axes and the declared variables decide), a call the
//! registry resolves (binding, nesting depth) and an M function replacement.

use crate::errors::ParsingError;
use crate::interpret_rules::{call_parts, CallParts, FRAME_KEYWORDS, ORIENTATION_FRAME_COMMANDS};
use crate::types::{Pair, Rule};

/// The subprogram names of a run, uppercased.
pub(crate) struct Registry<'a> {
    /// Whether the name is among the supplied subprograms.
    pub is_subprogram: &'a dyn Fn(&str) -> bool,
    /// Whether the name must be supplied when a block calls it.
    pub is_required: &'a dyn Fn(&str) -> bool,
}

/// The line number and line text an error at `pair` shows.
type Locate<'a> = &'a dyn Fn(&Pair<Rule>) -> (usize, String);

/// The most M functions one block holds: the row has five M cells.
const MAX_M_CODES: usize = 5;

/// Refuse `block` when its words cannot run as written.
pub(crate) fn check_block(block: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    let items: Vec<Pair<Rule>> = block.clone().into_inner().collect();
    if let Some(marker) = items.iter().find(|item| item.as_rule() == Rule::skip_marker) {
        return Err(skip_marker_error(marker, locate));
    }
    mixed_preset(&items, locate)?;
    call_order(&items, locate)?;
    let mut m_codes = 0;
    for item in &items {
        match item.as_rule() {
            Rule::statement => {
                let Some(word) = item.clone().into_inner().next() else {
                    continue;
                };
                match word.as_rule() {
                    Rule::non_returning_function_call => call_word(&word, registry, locate)?,
                    Rule::g_command => g_word(&word, locate)?,
                    Rule::g_command_numbered => {
                        if let Some(inner) = word.into_inner().next() {
                            g_word(&inner, locate)?;
                        }
                    }
                    Rule::m_command => {
                        m_codes += 1;
                        if m_codes > MAX_M_CODES {
                            let (line_no, preview) = locate(&word);
                            return Err(ParsingError::TooManyMCommands {
                                line_no,
                                preview,
                                message: "Too many M commands in a single block".to_string(),
                            });
                        }
                    }
                    _ => {}
                }
            }
            Rule::control => {
                for part in item.clone().into_inner() {
                    return_arguments(&part, locate)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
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
fn mixed_preset(items: &[Pair<Rule>], locate: Locate) -> Result<(), ParsingError> {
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
fn call_order(items: &[Pair<Rule>], locate: Locate) -> Result<(), ParsingError> {
    let mut first: Option<Pair<Rule>> = None;
    let mut count_before: Option<Pair<Rule>> = None;
    for statement in items.iter().filter(|p| p.as_rule() == Rule::statement) {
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
    let omitted = parts.arguments.as_ref().is_some_and(|arguments| {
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
    });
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
