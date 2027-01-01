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
//! provider answers, the text of a called subprogram, jump destinations, the
//! modal state and the names the run has declared.

use crate::axis_settings::AxisSetting;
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
    /// Whether a subprogram replaces the M function of this number in the
    /// block. It does not inside the replacement itself.
    pub replaces_m_function: &'a dyn Fn(u32) -> bool,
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

/// A call word of a checked block, taken apart and classified once.
pub(crate) struct ClassifiedCall<'i> {
    pub(crate) parts: CallParts<'i>,
    pub(crate) target: CallTarget,
    /// The call word, which identifies the call by its place in the source text.
    word: Pair<'i, Rule>,
}

/// What [`check_block`] hands the executor: the proof, and the calls of the
/// block as the check classified them, so the executor cannot read a call
/// differently.
pub(crate) struct CheckedBlock<'i> {
    witness: Checked,
    calls: std::vec::IntoIter<ClassifiedCall<'i>>,
    /// A synchronized action on the closer line of the block's control
    /// structure, which the run refuses when the structure ends there.
    closer_action: Option<Pair<'i, Rule>>,
}

/// The address of the first byte of `pair` in its source text.
fn source_start(pair: &Pair<Rule>) -> usize {
    pair.as_str().as_ptr() as usize
}

/// Proof that [`check_block`] accepted a block and found nothing to hand the
/// executor: no call and no action on a closer line. The check reads the
/// block and the registry only, so the answer holds for every later pass
/// over the block while the registry is the same.
#[derive(Clone, Copy)]
pub(crate) struct Accepted(());

impl<'i> CheckedBlock<'i> {
    pub(crate) fn witness(&self) -> Checked {
        self.witness
    }

    /// The acceptance a scope may keep for its later passes over the block.
    pub(crate) fn accepted(&self) -> Option<Accepted> {
        (self.calls.as_slice().is_empty() && self.closer_action.is_none()).then_some(Accepted(()))
    }

    /// What the check answers again for a block with a kept acceptance.
    pub(crate) fn again(_: Accepted) -> Self {
        Self {
            witness: Checked(()),
            calls: Vec::new().into_iter(),
            closer_action: None,
        }
    }

    /// The classification of `call`, which must be the next call word of the
    /// block this token was made for; `None` for any other pair.
    pub(crate) fn take_call(&mut self, call: &Pair<'i, Rule>) -> Option<ClassifiedCall<'i>> {
        let next = self.calls.as_slice().first()?;
        if source_start(&next.word) != source_start(call) {
            return None;
        }
        self.calls.next()
    }

    /// The synchronized action after the closer of the block's control structure.
    pub(crate) fn take_closer_action(&mut self) -> Option<Pair<'i, Rule>> {
        self.closer_action.take()
    }
}

/// Whether a rule may leave a text unread because `cannot_apply` says that
/// nothing in it can be refused. A test reads every text and compares.
fn may_skip(cannot_apply: bool) -> bool {
    #[cfg(test)]
    if READ_EVERYTHING.with(|flag| flag.get()) {
        return false;
    }
    cannot_apply
}

#[cfg(test)]
thread_local! {
    /// Set by a test to make [`may_skip`] skip nothing on this thread.
    pub(crate) static READ_EVERYTHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The acceptance a scope kept for a block, which stands for the check. A test checks every pass and compares.
pub(crate) fn kept(accepted: Option<Accepted>) -> Option<Accepted> {
    #[cfg(test)]
    if CHECK_EVERY_PASS.with(|flag| flag.get()) {
        return None;
    }
    accepted
}

#[cfg(test)]
thread_local! {
    /// Set by a test to make [`kept`] keep nothing on this thread.
    pub(crate) static CHECK_EVERY_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The most M functions one block holds: the row has five M cells.
pub(crate) const MAX_M_CODES: usize = 5;

/// Refuse `block` when its words cannot run as written.
pub(crate) fn check_block<'i>(
    block: &Pair<'i, Rule>,
    registry: &Registry,
    locate: Locate,
) -> Result<CheckedBlock<'i>, ParsingError> {
    let mut items = block.clone().into_inner().peekable();
    if let Some(marker) = items.peek().filter(|item| item.as_rule() == Rule::skip_marker) {
        return Err(skip_marker_error(marker, locate));
    }
    let mut m_codes = 0;
    let mut calls: Vec<ClassifiedCall> = Vec::new();
    let mut words = Ok(());
    let mut preset = PresetAlone::default();
    let mut order = CallOrder::default();
    let mut action = None;
    let mut structure = false;
    // Whether the block holds nothing but a number, a label, a synchronized action and a comment.
    let mut alone = true;
    for item in items {
        alone &= matches!(
            item.as_rule(),
            Rule::block_number | Rule::label_def | Rule::synchronized_action | Rule::comment
        );
        structure |= item.as_rule() == Rule::control && item.clone().into_inner().next().is_some_and(is_structure);
        let word = match item.as_rule() {
            Rule::statement => item.clone().into_inner().next(),
            _ => None,
        };
        let call = word
            .as_ref()
            .filter(|word| word.as_rule() == Rule::non_returning_function_call);
        preset.item(&item, call, calls.len());
        match (call, &word) {
            (Some(call), _) => {
                let parts = call_parts(call);
                let target = call_target(&parts, registry);
                order.call(call, &parts, target, locate);
                // After an error the words are not read, but the rules about the whole block still count the calls.
                if words.is_ok() {
                    words = call_word(call, &parts, target, registry, locate);
                }
                calls.push(ClassifiedCall {
                    parts,
                    target,
                    word: call.clone(),
                });
            }
            (None, Some(word)) => {
                order.word(word, registry, locate);
                if words.is_ok() {
                    words = statement_word(word, registry, locate, &mut m_codes);
                }
            }
            (None, None) if item.as_rule() == Rule::synchronized_action => action = Some(item),
            (None, None) => {
                if words.is_ok() {
                    words = check_item(&item, registry, locate);
                }
            }
        }
    }
    // The rules about a whole block come before the rules about its words.
    // An action after a control structure stands on its closer line, which the run reaches later.
    if let Some(action) = action.as_ref().filter(|_| !structure) {
        if !alone {
            return Err(synchronized_action_error(action, locate));
        }
        synchronized_action_form(action, locate)?;
    }
    preset.verdict(&calls, locate)?;
    order.verdict()?;
    words?;
    Ok(CheckedBlock {
        witness: Checked(()),
        calls: calls.into_iter(),
        closer_action: action.filter(|_| structure),
    })
}

/// Whether the control statement spans lines, with a head and a closer.
fn is_structure(statement: Pair<Rule>) -> bool {
    matches!(
        statement.as_rule(),
        Rule::if_statement
            | Rule::while_statement
            | Rule::for_statement
            | Rule::loop_statement
            | Rule::repeat_until_statement
    )
}

/// Refuse the `until_line` of a REPEAT when its operands cannot be evaluated.
/// The run checks it when it reaches the line, after the body.
pub(crate) fn check_closer(closer: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    head_words(closer, registry, locate)
}

/// Refuse the head or closer on a `structure_line` of the map when its
/// operands cannot be evaluated. The run checks the same head with the block
/// that holds its statement.
#[cfg_attr(not(test), allow(dead_code))] // The CLI binary has no map.
pub(crate) fn check_structure_line(line: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    line.clone()
        .into_inner()
        .try_for_each(|part| head_words(&part, registry, locate))?;
    // The run refuses the action when the structure ends at this line, after the operands of the closer.
    match line
        .clone()
        .into_inner()
        .find(|part| part.as_rule() == Rule::synchronized_action)
    {
        Some(action) => Err(synchronized_action_error(&action, locate)),
        None => Ok(()),
    }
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
            if let Some((target, value)) = assignment_parts(&counter) {
                if let (Some(name), Some(Written::Text)) = (plain_variable(&target), written(&value)) {
                    return Err(for_counter_string_error(&counter, &name, locate));
                }
                if setting_command(&target).is_some() {
                    return Err(for_counter_error(&counter, "a per-axis setting", locate));
                }
                // The addresses are those of the language, not of a machine.
                if plain_variable(&target).is_some_and(|name| crate::state::BLOCK_ADDRESSES.contains(&name.as_str())) {
                    return Err(for_counter_error(&counter, "a block address", locate));
                }
            }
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
    let upper = uppercase(name);
    (registry.is_external)(&upper).then(|| upper.into_owned())
}

/// `name` in capitals. Most names are written so, and the check reads many.
fn uppercase(name: &str) -> std::borrow::Cow<'_, str> {
    if name.bytes().any(|byte| !byte.is_ascii() || byte.is_ascii_lowercase()) {
        std::borrow::Cow::Owned(name.to_uppercase())
    } else {
        std::borrow::Cow::Borrowed(name)
    }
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

/// The per-axis setting whose command names the array `array`
/// (`ACC[X]`), `None` for any other array and for a coupling variant.
pub(crate) fn setting_command(array: &Pair<Rule>) -> Option<AxisSetting> {
    let name = array.clone().into_inner().next()?;
    (name.as_rule() == Rule::identifier)
        .then(|| AxisSetting::from_command(name.as_str()))
        .flatten()
}

/// The setting the array `array` names, by its command or by its coupling
/// variant (`ACCLIMA[X]`), which is refused for reads and writes alike.
fn array_setting(array: &Pair<Rule>, locate: Locate) -> Result<Option<AxisSetting>, ParsingError> {
    let Some(name) = array.clone().into_inner().next() else {
        return Ok(None);
    };
    if name.as_rule() != Rule::identifier {
        return Ok(None);
    }
    if let Some(setting) = AxisSetting::from_coupling_command(name.as_str()) {
        let (line_no, preview) = locate(array);
        return Err(ParsingError::UnsupportedStatement {
            line_no,
            preview,
            statement: name.as_str().to_uppercase(),
            hint: format!(
                "It limits a following axis of an axis coupling, and couplings are not modelled. Only {}[<axis>] is interpreted.",
                setting.spec().command
            ),
        });
    }
    Ok(AxisSetting::from_command(name.as_str()))
}

/// The index of a per-axis setting as the run names its axis: uppercase, empty unless there is exactly one.
pub(crate) fn setting_index(array: &Pair<Rule>) -> String {
    let mut indices = array.clone().into_inner().nth(1).into_iter().flat_map(Pair::into_inner);
    match (indices.next(), indices.next()) {
        (Some(single), None) => single.as_str().trim().to_uppercase(),
        _ => String::new(),
    }
}

/// How an index of a per-axis setting names a spindle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpindleIndex {
    /// `S` or `SPI(<n>)`, which no axis can be named.
    Always,
    /// `S<n>`, unless the machine has an axis of that name.
    UnlessAxis,
}

/// Whether the index `index` (uppercase) of a per-axis setting names a spindle.
pub(crate) fn spindle_index(index: &str) -> Option<SpindleIndex> {
    let converted = |rest: &str| rest.trim_start().starts_with('(');
    if index == "S" || index.strip_prefix("SPI").is_some_and(converted) {
        return Some(SpindleIndex::Always);
    }
    let number = index.strip_prefix('S')?;
    number
        .bytes()
        .all(|byte| byte.is_ascii_digit())
        .then_some(SpindleIndex::UnlessAxis)
}

/// A per-axis setting programmed for a spindle, which is not modelled.
pub(crate) fn spindle_setting_error(setting: AxisSetting, array: &Pair<Rule>, locate: Locate) -> ParsingError {
    let spec = setting.spec();
    let command = spec.command;
    let hint = if spec.spindle_form {
        format!("Spindles are not modelled. Only {command}[<axis>] for a channel axis is interpreted.")
    } else {
        format!(
            "{command} has no spindle form, and spindles are not modelled. It takes a channel axis: {command}[<axis>]."
        )
    };
    let (line_no, preview) = locate(array);
    ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("{} for a spindle", array.as_str().trim()),
        hint,
    }
}

/// The refusal of the variable `variable` when a per-axis setting, or its
/// coupling variant, reserves its name: without an axis index it would be
/// stored or read as a variable.
fn bare_setting(variable: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    let name = variable.as_str().trim();
    let Some(setting) = AxisSetting::reserving(name) else {
        return Ok(());
    };
    let (line_no, preview) = locate(variable);
    let command = setting.spec().command;
    let name = name.to_uppercase();
    Err(ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("{name} without an axis index"),
        hint: format!(
            "{name} is a reserved NC command, not a variable; the per-axis setting is written {command}[<axis>]=<value>."
        ),
    })
}

/// Whether `text`, which starts at a name, may start at the name of a per-axis setting.
fn may_name_setting(text: &str) -> bool {
    // Every command and coupling variant starts with one of these letters.
    if !matches!(
        text.as_bytes().first(),
        Some(b'A' | b'a' | b'F' | b'f' | b'J' | b'j' | b'V' | b'v')
    ) {
        return false;
    }
    let length = text
        .bytes()
        .take_while(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
        .count();
    AxisSetting::reserving(&text[..length]).is_some()
}

/// The target of an assignment whose value is `value`, as far as the
/// per-axis settings decide it: a setting takes an axis index, its coupling
/// variant is not modelled, and neither is a spindle.
fn setting_target(target: &Pair<Rule>, value: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    match target.as_rule() {
        Rule::variable => bare_setting(target, locate),
        // Text written to an element is a character of a STRING variable, which the run refuses by its own rule.
        Rule::variable_array if value.as_rule() == Rule::expression => {
            let Some(setting) = array_setting(target, locate)? else {
                return Ok(());
            };
            match spindle_index(&setting_index(target)) {
                Some(SpindleIndex::Always) => Err(spindle_setting_error(setting, target, locate)),
                // Whether the index is an axis of the machine is the run's to say.
                Some(SpindleIndex::UnlessAxis) | None => Ok(()),
            }
        }
        _ => Ok(()),
    }
}

/// `SET` and `REP` fill an array. A per-axis setting and a constant are none: the values would be stored as variables.
fn array_write_word(word: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    if may_skip(!may_name_setting(word.as_str()) && !starts_with_constant(word.as_str())) {
        return Ok(());
    }
    let Some(target) = word.clone().into_inner().next() else {
        return Ok(());
    };
    constant_target(&target, locate)?;
    let Some(setting) = array_setting(&target, locate)? else {
        return Ok(());
    };
    let command = setting.spec().command;
    let (line_no, preview) = locate(word);
    Err(ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("SET or REP on {command}"),
        hint: format!("{command} takes one value per axis: {command}[<axis>]=<value>."),
    })
}

/// The constant (`$PI`, `TRUE`) that the assignment target or operand `pair` names, uppercased, and its value.
fn constant_name(pair: &Pair<Rule>) -> Option<(String, f64)> {
    let name_pair = pair.clone().into_inner().next()?;
    let name = uppercase(name_pair.as_str());
    let value = crate::constants::value(&name)?;
    Some((name.into_owned(), value))
}

/// Whether `text` starts with the name of a constant.
fn starts_with_constant(text: &str) -> bool {
    if !matches!(text.as_bytes().first(), Some(b'$' | b'T' | b't' | b'F' | b'f')) {
        return false;
    }
    let length = text
        .bytes()
        .take_while(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$'))
        .count();
    crate::constants::value(&text[..length]).is_some()
}

/// Refuse the assignment target `target` when it is a constant.
fn constant_target(target: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    match constant_name(target) {
        Some((name, value)) => Err(context_error(
            target,
            "constant",
            format!("{name} is a constant ({value}); it cannot be assigned"),
            locate,
        )),
        None => Ok(()),
    }
}

/// What an assignment may put where, as far as the names decide: a frame
/// value goes to a served variable only, a served variable takes neither an
/// incremental value nor text, a system variable that the provider does not
/// serve takes no character and no actual position, and a per-axis setting
/// is written `<command>[<axis>]`.
fn assignment_word(assignment: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    // A frame value and an increment have a parenthesis, a system variable a dollar, text a quote,
    // a `<<` or the parenthesis of a function; most assignments have none.
    let marked = assignment
        .as_str()
        .bytes()
        .any(|byte| matches!(byte, b'(' | b'$' | b'"' | b'<'));
    let setting = !may_skip(!may_name_setting(assignment.as_str()));
    let constant = !may_skip(!starts_with_constant(assignment.as_str()));
    if may_skip(!marked) && !setting && !constant {
        return Ok(());
    }
    let mut parts = assignment.clone().into_inner();
    let (Some(target), Some(value)) = (parts.next(), parts.next()) else {
        return Ok(());
    };
    let served = served_name(&target, registry);
    // Every rule below is about a served variable, a system variable, a constant, a frame value or a per-axis setting.
    let named = served.is_some()
        || target.as_str().starts_with('$')
        || value.as_rule() == Rule::frame_chain
        || setting
        || constant;
    if may_skip(!named) {
        return Ok(());
    }
    let value = unwrap_lone_operand(value);
    let text = written(&value) == Some(Written::Text);
    match (served, value.as_rule()) {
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
        (Some(name), _) if text => Err(string_to_served_error(assignment, &name, locate)),
        (Some(_), _) => Ok(()),
        (None, _) => {
            if setting {
                setting_target(&target, &value, locate)?;
            }
            constant_target(&target, locate)?;
            let system_variable = (target.as_rule() == Rule::variable_array)
                .then(|| target.clone().into_inner().next())
                .flatten()
                .filter(|name| name.as_rule() == Rule::nc_variable);
            match (system_variable, actual_position_name(&target)) {
                (Some(name), _) if text => Err(system_variable_character_error(&name, locate)),
                (_, Some(name)) => Err(context_error(
                    &target,
                    "actual-position system variable",
                    format!("{name} is a read-only actual position; it cannot be assigned"),
                    locate,
                )),
                _ => Ok(()),
            }
        }
    }
}

/// The rules about one statement word that is no call.
fn statement_word(
    word: &Pair<Rule>,
    registry: &Registry,
    locate: Locate,
    m_codes: &mut usize,
) -> Result<(), ParsingError> {
    match word.as_rule() {
        Rule::g_command => g_word(word, locate)?,
        Rule::g_command_numbered => {
            if let Some(inner) = word.clone().into_inner().next() {
                g_word(&inner, locate)?;
            }
        }
        Rule::m_command => {
            *m_codes += 1;
            m_word(word, *m_codes, registry, locate)?;
        }
        Rule::assignment => assignment_word(word, registry, locate)?,
        Rule::assignment_multi => array_write_word(word, locate)?,
        Rule::unseparated_words => return Err(unseparated_words_error(word, locate)),
        _ => {}
    }
    check_operands(word, registry, locate)
}

/// The rules about one item of a block that is no statement.
fn check_item(item: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    match item.as_rule() {
        Rule::control => item.clone().into_inner().try_for_each(|part| match part.as_rule() {
            // The body blocks are checked when they run.
            Rule::if_statement
            | Rule::while_statement
            | Rule::for_statement
            | Rule::loop_statement
            | Rule::repeat_until_statement => part
                .into_inner()
                // The closer of a REPEAT is checked when the run reaches it.
                .filter(|child| matches!(child.as_rule(), Rule::if_head | Rule::while_head | Rule::for_head))
                .try_for_each(|head| head_words(&head, registry, locate)),
            _ => {
                return_arguments(&part, locate)?;
                check_operands(&part, registry, locate)
            }
        }),
        Rule::frame_op => {
            if let Some(words) = item
                .clone()
                .into_inner()
                .find(|word| word.as_rule() == Rule::unseparated_words)
            {
                return Err(unseparated_words_error(&words, locate));
            }
            frame_words(item, locate)?;
            assignment_words(item, registry, locate)?;
            check_operands(item, registry, locate)
        }
        Rule::definition => {
            definition_items(item, registry, locate)?;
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

/// A synchronized action with other words in its block, which the control does not allow either.
pub(crate) fn synchronized_action_error(action: &Pair<Rule>, locate: Locate) -> ParsingError {
    let (line_no, preview) = locate(action);
    ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: "A synchronized action in a block with other words".to_string(),
        hint: "It must be alone in its block (NC programming manual 4.18.1): write it on a line of its own."
            .to_string(),
    }
}

/// The keyword of a synchronized action and the text after it.
fn synchronized_action_parts<'i>(action: &Pair<'i, Rule>) -> (&'i str, &'i str) {
    let keyword = action
        .clone()
        .into_inner()
        .find(|part| part.as_rule() == Rule::sync_action_kw)
        .expect("a synchronized action has a keyword");
    let text = action.as_str();
    (
        keyword.as_str(),
        &text[keyword.as_span().end() - action.as_span().start()..],
    )
}

/// The actions of a synchronized action the check accepted.
pub(crate) fn synchronized_actions<'i>(action: &Pair<'i, Rule>) -> &'i str {
    let (keyword, rest) = synchronized_action_parts(action);
    crate::synchronized_action::actions_of(keyword, rest).unwrap_or_default()
}

/// Refuse a synchronized action without a condition, `DO` or an action.
fn synchronized_action_form(action: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    let (keyword, rest) = synchronized_action_parts(action);
    crate::synchronized_action::actions_of(keyword, rest)
        .map(|_| ())
        .map_err(|missing| {
            let (line_no, preview) = locate(action);
            ParsingError::UnsupportedStatement {
                line_no,
                preview,
                statement: format!("A synchronized action {missing}"),
                hint: "Its form is [ID=<n> | IDS=<n>] [WHEN | WHENEVER | FROM | EVERY <condition>] DO <actions> \
                       (NC programming manual 4.18.1)."
                    .to_string(),
            }
        })
}

/// The words of a block are separated by blanks (#140); the grammar spans words written together as one pair.
fn unseparated_words_error(words: &Pair<Rule>, locate: Locate) -> ParsingError {
    let (line_no, preview) = locate(words);
    crate::words::unseparated_words_error(words.as_str(), line_no, preview)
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
#[derive(Default)]
struct PresetAlone {
    /// The place of the first preset call among the calls of the block.
    preset: Option<usize>,
    others: usize,
}

impl PresetAlone {
    /// Count `item`; `call` is its call word and `index` the place of that call.
    fn item(&mut self, item: &Pair<Rule>, call: Option<&Pair<Rule>>, index: usize) {
        match item.as_rule() {
            Rule::block_number | Rule::label_def | Rule::comment => {}
            Rule::statement => match call.filter(|call| crate::output::is_preset_call(call.as_str())) {
                Some(_) if self.preset.is_none() => self.preset = Some(index),
                _ => self.others += 1,
            },
            _ => self.others += 1,
        }
    }

    fn verdict(&self, calls: &[ClassifiedCall], locate: Locate) -> Result<(), ParsingError> {
        let Some(call) = self.preset.filter(|_| self.others > 0).map(|index| &calls[index]) else {
            return Ok(());
        };
        let name = &call.parts.name;
        Err(context_error(
            &call.word,
            name,
            format!("{name} must be alone in the block (manual 4.8.5)"),
            locate,
        ))
    }
}

/// A block holds one subprogram call: the output row has one call cell, and
/// a second call would silently replace the first. A repeat count before the
/// name would otherwise run the call once or set a variable P.
///
/// A block with an M function that a subprogram replaces holds no second
/// replacement, no subprogram call, no return and no program end (Basic
/// Functions 3.17.2.1, MD10716, alarm 14016). A call that only reaches the
/// output (`MSG(...)`) is no subprogram call.
#[derive(Default)]
struct CallOrder<'i> {
    first: Option<Pair<'i, Rule>>,
    count_before: Option<Pair<'i, Rule>>,
    /// The replaced M function of the block.
    replaced: Option<Pair<'i, Rule>>,
    /// The first word that a replaced M function cannot share its block with.
    excluded: Option<(Pair<'i, Rule>, &'static str)>,
    error: Option<ParsingError>,
}

impl<'i> CallOrder<'i> {
    /// Read a statement word that is no call word.
    fn word(&mut self, word: &Pair<'i, Rule>, registry: &Registry, locate: Locate) {
        if self.error.is_some() {
            return;
        }
        if word.as_rule() == Rule::m_command {
            if m_function_number(word.as_str()).is_some_and(|number| (registry.replaces_m_function)(number)) {
                self.replaced_m_function(word, locate);
            } else if crate::interpret_rules::is_end_of_program_m_code(word.as_str().trim()) {
                self.excludes_replacement(word, "the return or program end", locate);
            }
            return;
        }
        if word.as_rule() == Rule::assignment
            && word
                .as_str()
                .split('=')
                .next()
                .is_some_and(|lhs| lhs.trim().eq_ignore_ascii_case("P"))
        {
            self.count_before.get_or_insert_with(|| word.clone());
        }
    }

    fn call(&mut self, call: &Pair<'i, Rule>, parts: &CallParts, target: CallTarget, locate: Locate) {
        if self.error.is_some() {
            return;
        }
        // `P3` ahead of a call parses as a call named P3.
        let count_shaped = parts.name.len() > 1
            && parts.name.starts_with('P')
            && parts.name[1..].bytes().all(|b| b.is_ascii_digit())
            && !parts.text.contains('(');
        if count_shaped && self.first.is_none() && self.count_before.is_none() {
            self.count_before = Some(call.clone());
            return;
        }
        let is_g_keyword = !parts.text.contains('(')
            && !parts.pcall
            && parts.repetitions.is_none()
            && crate::modal_groups::classify_g_command(&parts.name).is_some();
        if is_g_keyword {
            return;
        }
        // Refused here, so the first word that is no call is the one reported.
        if let Some(error) = uncallable(call, parts, target, locate) {
            self.error = Some(error);
            return;
        }
        if let Some(count) = self.count_before.as_ref().filter(|_| self.first.is_none()) {
            self.error = Some(context_error(
                count,
                "subprogram call",
                format!(
                    "{} before the call {}: a repeat count follows the subprogram name (manual 4.2.3.3)",
                    count.as_str().trim(),
                    call.as_str().trim()
                ),
                locate,
            ));
            return;
        }
        if let Some(first) = &self.first {
            self.error = Some(context_error(
                call,
                "subprogram call",
                format!(
                    "{} follows the call {} in the same block; program one call per block",
                    call.as_str().trim(),
                    first.as_str().trim()
                ),
                locate,
            ));
            return;
        }
        self.first = Some(call.clone());
        if target == CallTarget::Subprogram {
            self.excludes_replacement(call, "the subprogram call", locate);
        }
    }

    /// Read an M function that a subprogram replaces.
    fn replaced_m_function(&mut self, word: &Pair<'i, Rule>, locate: Locate) {
        if let Some(first) = self.replaced.clone() {
            self.replacement_error(word, &first, "the replaced M function", locate);
        } else if let Some((other, what)) = self.excluded.clone() {
            self.replacement_error(word, &other, what, locate);
        } else {
            self.replaced = Some(word.clone());
        }
    }

    /// Read a word that the block of a replaced M function cannot hold.
    fn excludes_replacement(&mut self, word: &Pair<'i, Rule>, what: &'static str, locate: Locate) {
        if let Some(replaced) = self.replaced.clone() {
            self.replacement_error(word, &replaced, "the replaced M function", locate);
        } else {
            self.excluded.get_or_insert_with(|| (word.clone(), what));
        }
    }

    fn replacement_error(&mut self, word: &Pair<Rule>, first: &Pair<Rule>, what: &str, locate: Locate) {
        let message = format!(
            "{} follows {what} {} in the same block. A block with an M function that a subprogram replaces \
             holds no second replacement, no subprogram call, no return and no program end \
             (Basic Functions 3.17.2.1, alarm 14016)",
            word.as_str().trim(),
            first.as_str().trim()
        );
        self.error = Some(context_error(word, "M function replacement", message, locate));
    }

    fn verdict(self) -> Result<(), ParsingError> {
        self.error.map_or(Ok(()), Err)
    }
}

/// The refusal of a call word that is neither a supplied subprogram, which
/// takes precedence, nor a callable name: calling a word like N10G55 or Y2O
/// would silently lose its commands (#140).
fn uncallable(call: &Pair<Rule>, parts: &CallParts, target: CallTarget, locate: Locate) -> Option<ParsingError> {
    if target == CallTarget::Subprogram || crate::words::is_callable_name(&parts.name) {
        return None;
    }
    let (line_no, preview) = locate(call);
    Some(crate::words::invalid_name_error(
        &parts.name,
        parts.text.trim(),
        crate::words::NameUse::Call,
        line_no,
        preview,
    ))
}

/// Whether the check refuses the call word as words written without a blank
/// (`X1Y2`, `N10G55`), which is how the map names its kind.
#[cfg_attr(not(test), allow(dead_code))] // The CLI binary has no map.
pub(crate) fn is_unseparated_words(call: &Pair<Rule>, registry: &Registry) -> bool {
    let parts = call_parts(call);
    crate::words::runs_past_a_din_word(&parts.name) && call_target(&parts, registry) != CallTarget::Subprogram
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

fn call_word(
    call: &Pair<Rule>,
    parts: &CallParts,
    target: CallTarget,
    registry: &Registry,
    locate: Locate,
) -> Result<(), ParsingError> {
    let name = parts.name.as_str();
    let decorated = parts.pcall || parts.repetitions.is_some();
    match target {
        CallTarget::Fgroup => {
            if decorated {
                return Err(context_error(
                    call,
                    "FGROUP",
                    "FGROUP is a predefined procedure; PCALL and a repeat count do not apply".to_string(),
                    locate,
                ));
            }
            // The arguments are axis names, which the run reads as written.
            return omitted_argument(call, parts, locate);
        }
        CallTarget::Preset => {
            preset_arguments(call, parts, locate)?;
            return parts
                .arguments
                .iter()
                .try_for_each(|arguments| check_operands(arguments, registry, locate));
        }
        CallTarget::Subprogram | CallTarget::Opaque => {}
    }
    if let Some(repetitions) = &parts.repetitions {
        if let Some(Err(message)) = literal_repetitions(repetitions).map(repetition_count) {
            return Err(context_error(repetitions, "subprogram call", message, locate));
        }
        check_operands(repetitions, registry, locate)?;
    }
    if target == CallTarget::Subprogram {
        // The arguments after an omitted one would bind to the wrong parameters.
        if omits_argument(parts) {
            return Err(context_error(
                call,
                &format!("call of subprogram {name}"),
                "omitted arguments are not supported".to_string(),
                locate,
            ));
        }
        return parts
            .arguments
            .iter()
            .try_for_each(|arguments| check_operands(arguments, registry, locate));
    }
    // The arguments of any other call reach the output as written and are not evaluated.
    if (registry.is_required)(name) {
        return Err(context_error(
            call,
            "subprogram call",
            format!("{name} is a required subprogram and is not among the supplied subprograms"),
            locate,
        ));
    }
    if !parts.text.contains('(') && bare_word(call, name, decorated, locate)? {
        return Ok(());
    }
    // The order of the calls has refused every such word but a count that no call follows (`P3`).
    uncallable(call, parts, target, locate).map_or(Ok(()), Err)
}

/// The readings of a call word without arguments that are no call. Whether the word is a G command.
fn bare_word(call: &Pair<Rule>, name: &str, decorated: bool, locate: Locate) -> Result<bool, ParsingError> {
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
        return Ok(true);
    }
    Ok(false)
}

/// What a call word is. It decides what the run does with the arguments, so
/// the executor dispatches on it and the check reads the same arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallTarget {
    /// `FGROUP(...)`: axis names, read as written.
    Fgroup,
    /// `PRESETON(...)` or `PRESETONS(...)`: axis names and evaluated values.
    Preset,
    /// A supplied subprogram: the arguments are evaluated and bound.
    Subprogram,
    /// Any other name: the call reaches the output as written.
    Opaque,
}

pub(crate) fn call_target(parts: &CallParts, registry: &Registry) -> CallTarget {
    if is_fgroup(parts) {
        CallTarget::Fgroup
    } else if is_preset(parts) {
        CallTarget::Preset
    } else if (registry.is_subprogram)(&parts.name) {
        CallTarget::Subprogram
    } else {
        CallTarget::Opaque
    }
}

/// Whether the argument list leaves an argument out (`F(,1)`, `F(1,,2)`).
fn omits_argument(parts: &CallParts) -> bool {
    parts.arguments.as_ref().is_some_and(has_omitted_argument)
}

fn has_omitted_argument(arguments: &Pair<Rule>) -> bool {
    argument_count(arguments).is_none()
}

/// The number of arguments in the list, `None` when it leaves one out.
fn argument_count(arguments: &Pair<Rule>) -> Option<usize> {
    arguments.clone().into_inner().try_fold(0, |count, argument| {
        (argument.as_rule() != Rule::omitted_argument).then_some(count + 1)
    })
}

/// Refuse an omitted argument of a predefined procedure or a function,
/// which takes every argument by its position.
fn omitted_argument(call: &Pair<Rule>, parts: &CallParts, locate: Locate) -> Result<(), ParsingError> {
    if omits_argument(parts) {
        return Err(omitted_argument_error(call, &parts.name, &parts.name, locate));
    }
    Ok(())
}

fn omitted_argument_error(at: &Pair<Rule>, context: &str, name: &str, locate: Locate) -> ParsingError {
    context_error(at, context, format!("{name} does not take omitted arguments"), locate)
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
    omitted_argument(call, parts, locate)?;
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
pub(crate) struct Function {
    name: &'static str,
    /// The fewest and the most arguments it takes.
    arguments: (usize, usize),
    pub(crate) kind: FunctionKind,
}

/// What a function takes and gives, which selects its evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FunctionKind {
    /// Numbers in, a number out.
    Arithmetic,
    /// Text among the arguments, a number out.
    StringQuery,
    /// Text out.
    StringValued,
}

const fn function(name: &'static str, least: usize, most: usize) -> Function {
    Function {
        name,
        arguments: (least, most),
        kind: FunctionKind::Arithmetic,
    }
}

const fn of_kind(kind: FunctionKind, name: &'static str, least: usize, most: usize) -> Function {
    Function {
        name,
        arguments: (least, most),
        kind,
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
    of_kind(FunctionKind::StringQuery, "INDEX", 2, 2),
    of_kind(FunctionKind::StringQuery, "RINDEX", 2, 2),
    of_kind(FunctionKind::StringQuery, "MINDEX", 2, 2),
    of_kind(FunctionKind::StringQuery, "MATCH", 2, 2),
    of_kind(FunctionKind::StringQuery, "NUMBER", 1, 1),
    of_kind(FunctionKind::StringQuery, "STRLEN", 1, 1),
    of_kind(FunctionKind::StringQuery, "ISNUMBER", 1, 1),
    of_kind(FunctionKind::StringValued, "SUBSTR", 2, 3),
    of_kind(FunctionKind::StringValued, "SPRINT", 1, usize::MAX),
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

/// The function `name` (uppercase) of the evaluator, when it takes `actual` arguments.
pub(crate) fn function_call(name: &str, actual: usize) -> Result<&'static Function, FunctionError> {
    let function = FUNCTIONS
        .iter()
        .find(|function| function.name == name)
        .ok_or(FunctionError::Unknown)?;
    let (least, most) = function.arguments;
    if (least..=most).contains(&actual) {
        Ok(function)
    } else {
        Err(FunctionError::Arity(least))
    }
}

/// What a value is, where its text says so without a declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Written {
    Text,
    Number,
}

/// Whether an argument or a right-hand side is written as text: a quoted
/// string or a `<<` chain.
pub(crate) fn written_as_text(value: &Pair<Rule>) -> bool {
    matches!(
        value.as_rule(),
        Rule::string | Rule::string_value | Rule::string_expression
    )
}

/// What the value `value` (unwrapped from a lone `string_expression`) is as
/// written. `None` when a declaration decides it: a variable read.
pub(crate) fn written(value: &Pair<Rule>) -> Option<Written> {
    if written_as_text(value) {
        return Some(Written::Text);
    }
    if value.as_rule() != Rule::expression {
        return None;
    }
    let mut parts = value.clone().into_inner();
    match (parts.next(), parts.next()) {
        // An operator gives a number.
        (Some(_), Some(_)) => Some(Written::Number),
        (Some(primary), None) if primary.as_rule() == Rule::primary => written_operand(&primary.into_inner().next()?),
        _ => None,
    }
}

/// [`written`] for the operand of a `primary`.
pub(crate) fn written_operand(operand: &Pair<Rule>) -> Option<Written> {
    match operand.as_rule() {
        Rule::string_value => Some(Written::Text),
        Rule::value | Rule::based_integer => Some(Written::Number),
        Rule::arith_fun => {
            let name = operand.clone().into_inner().next()?.as_str().to_uppercase();
            let function = FUNCTIONS.iter().find(|function| function.name == name)?;
            Some(match function.kind {
                FunctionKind::StringValued => Written::Text,
                FunctionKind::Arithmetic | FunctionKind::StringQuery => Written::Number,
            })
        }
        Rule::expression => written(operand),
        _ => None,
    }
}

/// The operand of the `primary` at `at` among the parts of an expression,
/// if it stands alone as one side of a comparison (no prefix, no other
/// operator). Only there may an operand be text.
pub(crate) fn lone_primary<'i>(pairs: &[Pair<'i, Rule>], at: usize) -> Option<Pair<'i, Rule>> {
    let is_relational = |index: usize| pairs.get(index).map(|p| p.as_rule() == Rule::relational_operator);
    let before = if at == 0 { None } else { is_relational(at - 1) };
    let after = is_relational(at + 1);
    if before == Some(false) || after == Some(false) || (before.is_none() && after.is_none()) {
        return None;
    }
    let pair = pairs.get(at).filter(|p| p.as_rule() == Rule::primary)?;
    pair.clone().into_inner().next()
}

/// The quoted string under `operand`, through any parentheses around it alone.
fn lone_string<'i>(operand: &Pair<'i, Rule>) -> Option<Pair<'i, Rule>> {
    match operand.as_rule() {
        Rule::string_value => Some(operand.clone()),
        Rule::expression => {
            let mut parts = operand.clone().into_inner();
            match (parts.next(), parts.next()) {
                (Some(primary), None) if primary.as_rule() == Rule::primary => {
                    lone_string(&primary.into_inner().next()?)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Refuse a quoted string among the operands of `expression` that an
/// operator takes as a number.
fn string_operands(expression: &Pair<Rule>, locate: Locate) -> Result<(), ParsingError> {
    if may_skip(!expression.as_str().contains('"')) {
        return Ok(());
    }
    let parts: Vec<Pair<Rule>> = expression.clone().into_inner().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    for (at, part) in parts.iter().enumerate() {
        if part.as_rule() != Rule::primary || lone_primary(&parts, at).is_some() {
            continue;
        }
        let operand = part.clone().into_inner().next();
        if let Some(literal) = operand.as_ref().and_then(lone_string) {
            return Err(string_as_number_error(&literal, locate));
        }
    }
    Ok(())
}

/// A quoted string where the evaluator needs a number.
pub(crate) fn string_as_number_error(literal: &Pair<Rule>, locate: Locate) -> ParsingError {
    context_error(
        literal,
        "expression evaluation",
        format!(
            "the string {} cannot be used as a number; strings only compare with == and <>",
            literal.as_str()
        ),
        locate,
    )
}

/// Text as an argument that a function takes as a number.
pub(crate) fn string_argument_error(argument: &Pair<Rule>, locate: Locate) -> ParsingError {
    context_error(
        argument,
        "function argument",
        format!("expected a number but got the string {}", argument.as_str()),
        locate,
    )
}

/// Text assigned to a variable the provider serves, which holds numbers.
pub(crate) fn string_to_served_error(assignment: &Pair<Rule>, name: &str, locate: Locate) -> ParsingError {
    context_error(
        assignment,
        "external variable",
        format!("'{name}' is an external variable; a string cannot be assigned to it"),
        locate,
    )
}

/// Text written into an element of a system variable (manual 4.1.4.8; a real control raises alarm 12620).
pub(crate) fn system_variable_character_error(name: &Pair<Rule>, locate: Locate) -> ParsingError {
    context_error(
        name,
        "single-character string write",
        format!(
            "'{}' is a system variable; single-character write is only allowed for user-defined variables",
            name.as_str().to_uppercase()
        ),
        locate,
    )
}

/// A variable defined with a value of the other kind than its type.
pub(crate) fn definition_value_error(item: &Pair<Rule>, name: &str, is_string: bool, locate: Locate) -> ParsingError {
    let message = if is_string {
        format!("DEF STRING variable '{name}' initialized with a number")
    } else {
        format!("numeric variable '{name}' initialized with a string (declare it DEF STRING[n])")
    };
    context_error(item, "interpret_definition", message, locate)
}

/// A FOR counter that starts as text.
pub(crate) fn for_counter_string_error(assignment: &Pair<Rule>, name: &str, locate: Locate) -> ParsingError {
    context_error(
        assignment,
        "FOR statement",
        format!("FOR counter '{name}' cannot be initialized with a string"),
        locate,
    )
}

/// A FOR counter that is `what` and so no numeric variable of the program,
/// which the loop reads and increments in the symbol table.
pub(crate) fn for_counter_error(assignment: &Pair<Rule>, what: &str, locate: Locate) -> ParsingError {
    let written = assignment
        .clone()
        .into_inner()
        .next()
        .map_or("", |target| target.as_str().trim());
    let (line_no, preview) = locate(assignment);
    ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("FOR with the counter {written}"),
        hint: format!("A FOR counter must be a numeric variable of the program; {written} is {what}."),
    }
}

/// The target and the value of an assignment, the value unwrapped from a lone `string_expression`.
fn assignment_parts<'i>(assignment: &Pair<'i, Rule>) -> Option<(Pair<'i, Rule>, Pair<'i, Rule>)> {
    let mut parts = assignment.clone().into_inner();
    Some((parts.next()?, unwrap_lone_operand(parts.next()?)))
}

/// The key of a plain variable an assignment or a definition names.
fn plain_variable(target: &Pair<Rule>) -> Option<String> {
    (target.as_rule() == Rule::variable).then(|| target.as_str().trim().to_uppercase())
}

/// The names a definition may not declare and the values it may not give,
/// as far as its text and the served names decide.
fn definition_items(definition: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    let mut is_string = false;
    for item in definition.clone().into_inner() {
        let target = match item.as_rule() {
            Rule::data_type => {
                is_string = is_string_type(&item);
                continue;
            }
            Rule::assignment | Rule::assignment_multi => item.clone().into_inner().next(),
            Rule::variable | Rule::variable_array => Some(item.clone()),
            _ => None,
        };
        let Some(target) = target else { continue };
        if let Some(name) = served_name(&target, registry) {
            return Err(context_error(
                &item,
                "definition",
                format!("'{name}' is an external variable; the program cannot define a variable of that name"),
                locate,
            ));
        }
        // A setting command is no variable name, in any shape of declaration.
        let base = match target.as_rule() {
            Rule::variable => Some(target.as_str().trim()),
            Rule::variable_array => target.clone().into_inner().next().map(|name| name.as_str()),
            _ => None,
        };
        if let Some((base, setting)) = base.and_then(|base| Some((base, AxisSetting::reserving(base)?))) {
            let (line_no, preview) = locate(&item);
            return Err(ParsingError::ReservedNameUsedAsVariable {
                name: base.to_uppercase(),
                reason: format!("names the per-axis setting {}", setting.spec().command),
                line_no,
                preview,
            });
        }
        if let Some((name, value)) = constant_name(&target) {
            let (line_no, preview) = locate(&item);
            return Err(ParsingError::ReservedNameUsedAsVariable {
                name,
                reason: format!("is a constant ({value})"),
                line_no,
                preview,
            });
        }
        let declared = match target.as_rule() {
            Rule::variable_single_char => Some(target.as_str().to_uppercase()),
            _ => plain_variable(&target),
        };
        // The addresses are those of the language, not of a machine.
        if let Some(name) = declared.filter(|name| crate::state::BLOCK_ADDRESSES.contains(&name.as_str())) {
            let (line_no, preview) = locate(&item);
            return Err(ParsingError::ReservedNameUsedAsVariable {
                name,
                reason: "is a reserved block address (spline PW/SD/PL)".to_string(),
                line_no,
                preview,
            });
        }
        let Some(name) = plain_variable(&target) else { continue };
        if item.as_rule() != Rule::assignment {
            continue;
        }
        let given = assignment_parts(&item).and_then(|(_, value)| written(&value));
        let wanted = if is_string { Written::Text } else { Written::Number };
        if given.is_some_and(|given| given != wanted) {
            return Err(definition_value_error(&item, &name, is_string, locate));
        }
    }
    Ok(())
}

/// Whether a `data_type` declares STRING variables.
pub(crate) fn is_string_type(data_type: &Pair<Rule>) -> bool {
    data_type.as_str().to_uppercase().starts_with("STRING")
}

/// The most indices a variable of the program has (manual 4.1.1.1).
pub(crate) const MAX_INDICES: usize = 3;

/// Refuse the operands under `pair` that no run can evaluate: a function the
/// evaluator does not have or with the wrong number of arguments, a read of
/// a per-axis setting, an index on a constant, and an array reference with more than `MAX_INDICES` indices. Also run on the defaults of a PROC header when a call binds them.
pub(crate) fn check_operands(pair: &Pair<Rule>, registry: &Registry, locate: Locate) -> Result<(), ParsingError> {
    // Each rule needs its own characters in the text; most words have none.
    let text = pair.as_str().as_bytes();
    let (mut quotes, mut parentheses, mut brackets, mut commas, mut letters) = (false, false, false, 0, false);
    let mut dollars = false;
    for byte in text {
        match byte {
            b'"' => quotes = true,
            b'(' => parentheses = true,
            b'[' => brackets = true,
            b',' => commas += 1,
            b'$' => dollars = true,
            // Every command of a per-axis setting holds a C or an E.
            b'C' | b'c' | b'E' | b'e' => letters = true,
            _ => {}
        }
    }
    // A string operand is quoted.
    let strings = !may_skip(!quotes);
    // A function and a frame value have their arguments in parentheses.
    let calls = !may_skip(!parentheses);
    // More than `MAX_INDICES` indices have that many commas between them.
    let long_arrays = !may_skip(!(brackets && commas >= MAX_INDICES));
    let settings = !may_skip(!(letters && holds_setting_command(text)));
    // The index of a constant stands in brackets.
    let constants = !may_skip(!(brackets && (dollars || holds_logical_constant(text))));
    if !(strings || calls || long_arrays || settings || constants) {
        return Ok(());
    }
    // The walk below starts under `pair`.
    if strings && pair.as_rule() == Rule::expression {
        string_operands(pair, locate)?;
    }
    // The pair that follows a `primary` in source order is its operand.
    let mut operand_of_primary = false;
    for operand in pair.clone().descendants() {
        let rule = operand.as_rule();
        let read = std::mem::replace(&mut operand_of_primary, rule == Rule::primary);
        match rule {
            Rule::expression if strings => string_operands(&operand, locate)?,
            Rule::arith_fun if calls => function_word(&operand, locate)?,
            Rule::frame_term if calls => {
                let mut parts = operand.clone().into_inner();
                let name = parts.next().map_or("", |name| name.as_str());
                if parts.next().as_ref().is_some_and(has_omitted_argument) {
                    return Err(omitted_argument_error(
                        &operand,
                        "frame value",
                        &name.to_uppercase(),
                        locate,
                    ));
                }
            }
            Rule::variable if settings && read => bare_setting(&operand, locate)?,
            Rule::variable_array if settings || long_arrays || constants => {
                if let Some((name, _)) = constant_name(&operand) {
                    return Err(context_error(
                        &operand,
                        "constant",
                        format!("{name} is a constant; it takes no index"),
                        locate,
                    ));
                }
                if let Some(setting) = (settings && read)
                    .then(|| array_setting(&operand, locate))
                    .transpose()?
                    .flatten()
                {
                    let (line_no, preview) = locate(&operand);
                    // The value lives only in the output rows, and the control default before the first write is not known.
                    return Err(ParsingError::UnsupportedStatement {
                        line_no,
                        preview,
                        statement: format!("Reading {}", operand.as_str().trim()),
                        hint: format!("{} can be set but not read back.", setting.spec().command),
                    });
                }
                let indices = (!long_arrays).then_some(0).unwrap_or_else(|| {
                    operand
                        .clone()
                        .into_inner()
                        .nth(1)
                        .map_or(0, |indices| indices.into_inner().count())
                });
                if indices > MAX_INDICES && served_name(&operand, registry).is_none() {
                    return Err(context_error(
                        &operand,
                        "array reference",
                        "Invalid number of indices for variable array".to_string(),
                        locate,
                    ));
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
    let arguments = parts.next();
    let upper = uppercase(name.as_str());
    let Some(actual) = arguments.as_ref().map_or(Some(0), argument_count) else {
        return Err(omitted_argument_error(call, "expression", &upper, locate));
    };
    match function_call(&upper, actual) {
        Ok(function) => {
            // An argument is text only as a quoted string or a `<<` chain.
            let may_hold_text = call.as_str().bytes().any(|byte| byte == b'"' || byte == b'<');
            let text = (!may_skip(!may_hold_text) && function.kind == FunctionKind::Arithmetic)
                .then(|| arguments.into_iter().flat_map(|arguments| arguments.into_inner()))
                .and_then(|mut arguments| {
                    arguments.find(|argument| written_as_text(&unwrap_lone_operand(argument.clone())))
                });
            match text {
                Some(argument) => Err(string_argument_error(&unwrap_lone_operand(argument), locate)),
                None => Ok(()),
            }
        }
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

/// Whether `text` holds the command of a per-axis setting, which every coupling variant starts with.
fn holds_setting_command(text: &[u8]) -> bool {
    AxisSetting::ALL.iter().any(|setting| {
        let command = setting.spec().command.as_bytes();
        text.windows(command.len())
            .any(|name| name.eq_ignore_ascii_case(command))
    })
}

/// Whether `text` holds the letters of TRUE or FALSE.
fn holds_logical_constant(text: &[u8]) -> bool {
    ["TRUE", "FALSE"].iter().any(|constant| {
        text.windows(constant.len())
            .any(|name| name.eq_ignore_ascii_case(constant.as_bytes()))
    })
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
