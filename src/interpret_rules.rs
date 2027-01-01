use crate::axis_settings::AxisSetting;
use crate::errors::ParsingError;
use crate::frame::{self, Matrix3};
use crate::output::FGROUP_COLUMN;
use crate::state::{ColKind, State};
use crate::types::Pair;
use crate::types::Rule;
use crate::types::Value;
use std::collections::HashMap;

type Output = crate::output::OutputRows;

// Experimental execution-cursor VM (#47), a child module so it can reuse this
// module's private leaf fns via `super::`. Gated behind `NC_VM=1`.
#[path = "vm.rs"]
pub(crate) mod vm;

/// Control-flow signal returned by block interpretation: either fall through
/// to the next block, or a pending GOTO that must be resolved against the
/// block list of the current scope or, failing that, an enclosing scope
/// (which is how a jump leaves an IF body or a LOOP).
#[derive(Debug, Clone)]
pub enum BlockFlow {
    Continue,
    Jump(JumpRequest),
    /// M2/M17/M30 executed: end of program. With jumps in play the end
    /// marker is not necessarily the last block (manual 4.1.5.2), so it must
    /// terminate interpretation instead of falling through to later blocks.
    EndProgram,
}

#[derive(Debug, Clone)]
pub struct JumpRequest {
    /// Canonical target key, comparable against `scan_jump_targets` keys.
    key: String,
    /// The destination as written in the program, for error messages.
    display: String,
    direction: JumpDirection,
    line_no: usize,
    preview: String,
}

impl JumpRequest {
    pub fn into_not_found_error(self, state: &State) -> ParsingError {
        // When the destination exists as written, "did you mean" would
        // absurdly suggest the very name the user typed; the actual problem
        // is the search direction or the scope it is defined in.
        let hint = if state.seen_jump_targets.contains(&self.key) {
            let reason = match self.direction {
                JumpDirection::Forward => {
                    "GOTOF only searches toward the end of the program; use GOTOB or GOTO for a destination that lies before this block"
                }
                JumpDirection::Backward => {
                    "GOTOB only searches toward the beginning of the program; use GOTOF or GOTO for a destination that lies after this block"
                }
                JumpDirection::BothForwardFirst => "a jump cannot enter an IF or loop body from outside",
            };
            format!(
                "\n'{}' is defined, but not where this jump searches: {}.",
                self.display, reason
            )
        } else {
            suggest_jump_target(&self.key, &state.seen_jump_targets)
                .map(|s| format!("\nDid you mean '{}'?", s))
                .unwrap_or_default()
        };
        ParsingError::JumpTargetNotFound {
            line_no: self.line_no,
            preview: self.preview,
            target: self.display,
            search_direction: self.direction.search_description().to_string(),
            hint,
        }
    }
}

/// Suggest the closest jump target of the same kind (label or block number)
/// within a small edit distance, for "did you mean" hints.
fn suggest_jump_target(key: &str, seen: &std::collections::HashSet<String>) -> Option<String> {
    let mut best: Option<(usize, &str)> = None;
    for candidate in seen {
        // Keys are prefixed "LABEL:"/"N:", so kinds can never cross-match
        // within distance 2 unless the names themselves are close.
        // Distance 0 (the target exists) is handled by the caller with a
        // direction/scope hint; suggesting the same name would be absurd.
        let distance = edit_distance(key, candidate);
        if (1..=2).contains(&distance) && best.map_or(true, |(d, _)| distance < d) {
            best = Some((distance, candidate));
        }
    }
    best.map(|(_, c)| {
        c.strip_prefix("LABEL:")
            .map(str::to_string)
            .or_else(|| c.strip_prefix("N:").map(|n| format!("N{}", n)))
            .unwrap_or_else(|| c.to_string())
    })
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut current = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        current[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let substitution = prev[j] + usize::from(ca != cb);
            current[j + 1] = substitution.min(prev[j + 1] + 1).min(current[j] + 1);
        }
        std::mem::swap(&mut prev, &mut current);
    }
    prev[b.len()]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JumpDirection {
    /// GOTOB: toward the beginning of the program.
    Backward,
    /// GOTOF: toward the end of the program.
    Forward,
    /// GOTO / GOTOC: first toward the end, then toward the beginning.
    BothForwardFirst,
}

impl JumpDirection {
    fn search_description(self) -> &'static str {
        match self {
            JumpDirection::Backward => "toward the beginning of the program (GOTOB)",
            JumpDirection::Forward => "toward the end of the program (GOTOF)",
            JumpDirection::BothForwardFirst => "in both directions (GOTO/GOTOC)",
        }
    }
}

/// Canonicalize a jump destination as written (`goto_target` lexeme) into a
/// key that matches `scan_jump_targets`. Labels are case-insensitive; block
/// numbers may be written as `200` or `N200` (manual 4.1.5.2) and are
/// normalized so `N020` and `20` compare equal.
pub(crate) fn canonical_jump_target(raw: &str) -> String {
    let trimmed = raw.trim();
    let digits = trimmed.strip_prefix(['N', 'n']).unwrap_or(trimmed);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        format!("N:{}", canonical_block_number(digits))
    } else {
        format!("LABEL:{}", trimmed.to_uppercase())
    }
}

pub(crate) fn canonical_block_number(digits: &str) -> &str {
    let stripped = digits.trim_start_matches('0');
    if stripped.is_empty() {
        "0"
    } else {
        stripped
    }
}

/// Collect the jump targets (labels and block numbers) defined by each block
/// of a scope, mapping the canonical key to the (ascending) block indices
/// where it is defined.
pub(crate) fn scan_jump_targets(block_pairs: &[Pair<Rule>]) -> HashMap<String, Vec<usize>> {
    let mut targets: HashMap<String, Vec<usize>> = HashMap::new();
    for (index, block) in block_pairs.iter().enumerate() {
        for item in block.clone().into_inner() {
            match item.as_rule() {
                Rule::block_number => {
                    let key = format!("N:{}", canonical_block_number(item.as_str().trim()));
                    targets.entry(key).or_default().push(index);
                }
                Rule::label_def => {
                    let name = item
                        .into_inner()
                        .next()
                        .expect("label_def always contains a label_name")
                        .as_str()
                        .to_uppercase();
                    targets.entry(format!("LABEL:{}", name)).or_default().push(index);
                }
                // Block numbers and labels can only appear at the start of a
                // block; stop peeking once the payload begins.
                _ => break,
            }
        }
    }
    targets
}

/// Resolve a jump request against the targets of one scope: GOTOB searches
/// backward from the current block (inclusive), GOTOF forward (exclusive),
/// GOTO/GOTOC forward first and then backward. Returns the destination block
/// index, or None when the target is not reachable in this scope.
pub(crate) fn resolve_jump(
    targets: &HashMap<String, Vec<usize>>,
    current: usize,
    request: &JumpRequest,
) -> Option<usize> {
    let positions = targets.get(&request.key)?;
    let forward = || positions.iter().copied().find(|&p| p > current);
    let backward = || positions.iter().copied().rev().find(|&p| p <= current);
    match request.direction {
        JumpDirection::Forward => forward(),
        JumpDirection::Backward => backward(),
        JumpDirection::BothForwardFirst => forward().or_else(backward),
    }
}

/// The frame instruction family, normally captured by the frame_op grammar
/// rule at block start. Also present in G-group 3, where they can only be
/// reached when they FOLLOW another statement in the block - which is invalid
/// (frame instructions must be alone in the block) and rejected loudly.
pub(crate) const FRAME_KEYWORDS: &[&str] = &[
    "TRANS", "ATRANS", "SCALE", "ASCALE", "ROT", "AROT", "ROTS", "AROTS", "CROTS", "MIRROR", "AMIRROR",
];

/// G group 52/53 commands that rotate the frame to the tool or workpiece
/// orientation (manual 3.12.3). The interpreter has no tool orientation or
/// kinematics to derive that rotation from.
pub(crate) const ORIENTATION_FRAME_COMMANDS: &[&str] = &[
    "TOFRAME", "TOFRAMEX", "TOFRAMEY", "TOFRAMEZ", "TOROT", "TOROTX", "TOROTY", "TOROTZ", "PAROT",
];
fn interpret_primary(primary: Pair<Rule>, state: &mut State) -> Result<f64, ParsingError> {
    let inner_pair = primary.into_inner().next().expect("Error");
    match inner_pair.as_rule() {
        Rule::value => parse_value_literal(inner_pair.as_str()).ok_or(()).map_err(|_| {
            annotate_error(
                &inner_pair,
                "numeric literal",
                format!("'{}' is not a valid number", inner_pair.as_str()),
                state,
            )
        }),
        Rule::variable => {
            let (line_no, preview) = get_error_context(&inner_pair, state);
            if let Some((name, indices)) = external_target(&inner_pair, state)? {
                return external_result(state.ext.read(&name, &indices), &name, line_no, preview);
            }
            let variable = inner_pair.clone();
            interpret_variable(inner_pair, state).and_then(|key| {
                // Checked before the lookup, so no input can make a setting command readable.
                reject_bare_axis_setting(&variable, &key, state)?;
                if let Some(value) = state.symbol_table.get(&key).cloned() {
                    state.note_read(&key);
                    Ok(value)
                } else if state.string_table.contains_key(&key) {
                    Err(ParsingError::with_context(
                        line_no,
                        preview.clone(),
                        "expression evaluation".to_string(),
                        format!("'{key}' is a STRING variable; string values cannot be used in numeric expressions (string expressions are not supported)"),
                    ))
                } else if state.allow_undefined_variables {
                    crate::state::emit_warning(format_args!("Warning: Variable '{}' is undefined, initializing to 0.0", key));
                    state.initialize_undefined(&key, line_no);
                    Ok(0.0)
                } else {
                    Err(ParsingError::UndefinedVariable {
                        line_no,
                        preview,
                        name: key,
                    })
                }
            })
        }
        Rule::variable_array => {
            let (line_no, preview) = get_error_context(&inner_pair, state);
            // A served name goes to the provider, also for actual positions.
            if let Some((name, indices)) = external_target(&inner_pair, state)? {
                return external_result(state.ext.read(&name, &indices), &name, line_no, preview);
            }
            if let Some(value) = read_actual_position_sysvar(&inner_pair, state)? {
                return Ok(value);
            }
            if let Some(word) = axis_setting_word(&inner_pair, state)? {
                // The value lives only in the output rows, and the control default before the first write is not known.
                return Err(ParsingError::UnsupportedStatement {
                    line_no,
                    preview,
                    statement: format!("Reading {}", inner_pair.as_str().trim()),
                    hint: format!("{} can be set but not read back.", word.spec().command),
                });
            }
            interpret_variable_array(inner_pair, state).and_then(|keys| {
                let key = &keys[keys.len() - 1];
                if let Some(value) = state.symbol_table.get(key).cloned() {
                    state.note_read(key);
                    Ok(value)
                } else if state.allow_undefined_variables {
                    crate::state::emit_warning(format_args!(
                        "Warning: Variable array element '{}' is undefined, initializing to 0.0",
                        key
                    ));
                    state.initialize_undefined(key, line_no);
                    Ok(0.0)
                } else {
                    Err(ParsingError::UnknownVariable {
                        line_no,
                        preview,
                        variable: key.clone(),
                    })
                }
            })
        }
        Rule::expression => evaluate_expression(inner_pair, state),
        Rule::arith_fun => evaluate_arithmetic_function(inner_pair, state),
        Rule::string_value => Err(annotate_error(
            &inner_pair,
            "expression evaluation",
            format!(
                "the string {} cannot be used as a number; strings only compare with == and <>",
                inner_pair.as_str()
            ),
            state,
        )),
        _ => {
            let (line_no, preview) = get_error_context(&inner_pair, state);
            Err(ParsingError::UnexpectedRule {
                rule: inner_pair.as_rule(),
                context: "interpret_primary".to_string(),
                line_no,
                preview,
                message: format!("Unexpected rule in interpret_primary: {:?}", inner_pair.as_rule()),
            })
        }
    }
}
fn evaluate_arithmetic_function(pair: Pair<Rule>, state: &mut State) -> Result<f64, ParsingError> {
    let (line_no, preview) = get_error_context(&pair, state);
    let mut pairs = pair.into_inner();

    // Get function name
    let func_name = pairs.next().ok_or_else(|| ParsingError::ParsingContext {
        line_no,
        column: None,
        preview: preview.clone(),
        context: "function evaluation".to_string(),
        message: "Missing function name".to_string(),
    })?;

    // Get arguments pair
    let args_pair = pairs.next().ok_or_else(|| ParsingError::ParsingContext {
        line_no,
        column: None,
        preview: preview.clone(),
        context: "function evaluation".to_string(),
        message: "Missing function arguments".to_string(),
    })?;

    // Raw argument pairs, preserving order and rule. String functions consume
    // some arguments as text, so they are dispatched from the raw pairs before
    // the numeric arguments below are evaluated (a string argument evaluated as
    // a number would error).
    let raw_args: Vec<Pair<Rule>> = args_pair.into_inner().map(unwrap_lone_operand).collect();
    let func_upper = func_name.as_str().to_uppercase();
    match func_upper.as_str() {
        // Number-returning string functions (manual 4.1.4): evaluate their
        // string argument as text, not as a numeric expression.
        "INDEX" | "RINDEX" | "MINDEX" | "MATCH" | "NUMBER" | "STRLEN" | "ISNUMBER" => {
            return evaluate_string_query_function(&func_upper, &raw_args, state, line_no, &preview);
        }
        // String-returning functions have no meaning where a number is wanted.
        "SPRINT" | "SUBSTR" => {
            return Err(ParsingError::with_context(
                line_no,
                preview,
                "expression".to_string(),
                format!("'{func_upper}' returns a string; it cannot be used where a number is required"),
            ));
        }
        _ => {}
    }

    // Numeric arguments; a string argument is a loud type error, not a
    // silently dropped operand.
    let mut args = Vec::new();
    for arg in &raw_args {
        args.push(eval_number_arg(arg, state, line_no, &preview)?);
    }

    // Helper to validate argument count
    let check_args = |expected: usize| -> Result<(), ParsingError> {
        if args.len() != expected {
            return Err(ParsingError::InvalidFunctionArity {
                line_no,
                preview: preview.clone(),
                name: func_name.as_str().to_string(),
                expected,
                actual: args.len(),
            });
        }
        Ok(())
    };

    // Apply the function.
    // Sinumerik trigonometric functions work in degrees, not radians
    // (NC programming manual, "Operators and arithmetic functions").
    // Names are case-insensitive like the rest of the NC language.
    match func_name.as_str().to_uppercase().as_str() {
        "SIN" => {
            check_args(1)?;
            Ok(args[0].to_radians().sin())
        }
        "COS" => {
            check_args(1)?;
            Ok(args[0].to_radians().cos())
        }
        "TAN" => {
            check_args(1)?;
            Ok(args[0].to_radians().tan())
        }
        "ASIN" => {
            check_args(1)?;
            Ok(args[0].asin().to_degrees())
        }
        "ACOS" => {
            check_args(1)?;
            Ok(args[0].acos().to_degrees())
        }
        "ATAN2" => {
            check_args(2)?;
            // ATAN2(a, b): angle of the vector sum of two perpendicular vectors,
            // in degrees (-180..180]. The angular reference is the SECOND value,
            // so e.g. ATAN2(30.5, 80.1) = 20.8455 (manual 4.1.3.1).
            Ok(args[0].atan2(args[1]).to_degrees())
        }
        "SQRT" => {
            check_args(1)?;
            Ok(args[0].sqrt())
        }
        "ABS" => {
            check_args(1)?;
            Ok(args[0].abs())
        }
        "POT" => {
            check_args(1)?;
            Ok(args[0].powi(2))
        }
        "TRUNC" => {
            check_args(1)?;
            Ok(args[0].trunc())
        }
        "ROUND" => {
            check_args(1)?;
            Ok(args[0].round())
        }
        "ROUNDUP" => {
            // Round up to the next higher integer (manual 4.1.3.5).
            check_args(1)?;
            Ok(args[0].ceil())
        }
        "MINVAL" => {
            check_args(2)?;
            Ok(args[0].min(args[1]))
        }
        "MAXVAL" => {
            check_args(2)?;
            Ok(args[0].max(args[1]))
        }
        "BOUND" => {
            // BOUND(<minimum>, <maximum>, <check value>): the check value
            // bounded to [minimum, maximum] (manual 4.1.1.13).
            check_args(3)?;
            let (min, max, value) = (args[0], args[1], args[2]);
            if min > max {
                return Err(ParsingError::ParsingContext {
                    line_no,
                    column: None,
                    preview,
                    context: "BOUND".to_string(),
                    message: format!("BOUND minimum ({}) is greater than maximum ({})", min, max),
                });
            }
            Ok(value.clamp(min, max))
        }
        "LN" => {
            check_args(1)?;
            Ok(args[0].ln())
        }
        "EXP" => {
            check_args(1)?;
            Ok(args[0].exp())
        }
        other => Err(ParsingError::ParsingContext {
            line_no,
            column: None,
            preview,
            context: "expression".to_string(),
            message: format!("'{}' is not a known arithmetic function", other),
        }),
    }
}
/// Evaluate an expression with the operator priorities of the Sinumerik NC
/// language: *, /, DIV and MOD bind more strongly than + and -; operators of
/// equal priority evaluate left to right; unary minus binds most strongly.
fn evaluate_expression(expression: Pair<Rule>, state: &mut State) -> Result<f64, ParsingError> {
    let pairs: Vec<Pair<Rule>> = expression.into_inner().collect();
    let mut pos = 0;
    let value = evaluate_comparison(&pairs, &mut pos, state)?;
    if let Some(pair) = pairs.get(pos) {
        let (line_no, preview) = get_error_context(pair, state);
        return Err(ParsingError::UnexpectedRule {
            rule: pair.as_rule(),
            context: "evaluate_expression".to_string(),
            line_no,
            preview,
            message: format!("Unexpected trailing rule in expression: {:?}", pair.as_rule()),
        });
    }
    Ok(value)
}

/// Operator tiers below additive, from the manual's priority table
/// (4.1.3.3, highest to lowest): ... 4. B_AND, 5. B_XOR, 6. B_OR, 7. AND,
/// 8. XOR, 9. OR, 11. comparisons. Same-priority operators evaluate left to
/// right; truth semantics are 0 = FALSE, anything else = TRUE (4.1.3.2).
/// All tiers produce f64 (BOOL results as 1.0/0.0, like the control's
/// implicit type conversion).
fn evaluate_comparison(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let rhs_is_text = lone_primary(pairs, *pos + 2).is_some_and(|p| primary_is_string(&p, state));
    let mut lhs = comparison_operand(pairs, pos, state, rhs_is_text)?;
    while let Some(pair) = pairs.get(*pos) {
        if pair.as_rule() != Rule::relational_operator {
            break;
        }
        let operator = pair.clone();
        *pos += 1;
        let rhs = comparison_operand(pairs, pos, state, matches!(lhs, Operand::Text(_)))?;
        let result = match (lhs, rhs) {
            (Operand::Number(a), Operand::Number(b)) => evaluate_relational_operator(operator, a, b)?,
            // Strings compare for equality only (manual 4.1.3.2).
            (Operand::Text(a), Operand::Text(b)) => match operator.as_str() {
                "==" => a == b,
                "<>" => a != b,
                other => {
                    return Err(annotate_error(
                        &operator,
                        "comparison",
                        format!("strings compare with == and <> only, not {other}"),
                        state,
                    ))
                }
            },
            _ => {
                return Err(annotate_error(
                    &operator,
                    "comparison",
                    "a string cannot be compared with a number".to_string(),
                    state,
                ))
            }
        };
        lhs = Operand::Number(result as u8 as f64);
    }
    match lhs {
        Operand::Number(value) => Ok(value),
        Operand::Text(text) => {
            let pair = &pairs[(*pos).min(pairs.len()) - 1];
            Err(annotate_error(
                pair,
                "expression evaluation",
                format!("the string \"{text}\" cannot be used as a number; strings only compare with == and <>"),
                state,
            ))
        }
    }
}

/// One side of a comparison.
enum Operand {
    Number(f64),
    Text(String),
}

/// The operand of `primary` at `at`, if it stands alone as one side of a
/// comparison (no prefix, no other operator). Plain expressions return None
/// before any lookup, so only comparisons pay for the string check.
fn lone_primary<'i>(pairs: &[Pair<'i, Rule>], at: usize) -> Option<Pair<'i, Rule>> {
    let is_relational = |index: usize| pairs.get(index).map(|p| p.as_rule() == Rule::relational_operator);
    let before = if at == 0 { None } else { is_relational(at - 1) };
    let after = is_relational(at + 1);
    if before == Some(false) || after == Some(false) || (before.is_none() && after.is_none()) {
        return None;
    }
    let pair = pairs.get(at).filter(|p| p.as_rule() == Rule::primary)?;
    pair.clone().into_inner().next()
}

/// Whether the operand of a `primary` yields a string: a literal, a STRING
/// variable, SPRINT/SUBSTR, or one of those in parentheses.
fn primary_is_string(operand: &Pair<Rule>, state: &State) -> bool {
    match operand.as_rule() {
        Rule::string_value => true,
        Rule::variable
            if state.ext.has_external() && state.ext.is_external(&operand.as_str().trim().to_uppercase()) =>
        {
            false
        }
        Rule::variable => interpret_variable(operand.clone(), state)
            .map(|k| state.string_table.contains_key(&normalize_reserved_case(k, state)))
            .unwrap_or(false),
        Rule::arith_fun => {
            let name = operand.clone().into_inner().next().map(|n| n.as_str().to_uppercase());
            matches!(name.as_deref(), Some("SPRINT") | Some("SUBSTR"))
        }
        Rule::expression => expression_is_string(operand, state),
        _ => false,
    }
}

/// Evaluate one side of a comparison. A served variable is read as text when
/// the other side is a string (`want_text`).
fn comparison_operand(
    pairs: &[Pair<Rule>],
    pos: &mut usize,
    state: &mut State,
    want_text: bool,
) -> Result<Operand, ParsingError> {
    if let Some(operand) = lone_primary(pairs, *pos) {
        if primary_is_string(&operand, state) {
            *pos += 1;
            let text = match operand.as_rule() {
                Rule::variable => {
                    let key = normalize_reserved_case(interpret_variable(operand, state)?, state);
                    state.note_read(&key);
                    state.string_table.get(&key).cloned().unwrap_or_default()
                }
                Rule::arith_fun => evaluate_string_function(operand, state)?,
                _ => evaluate_string(operand, state)?,
            };
            return Ok(Operand::Text(text));
        }
        if want_text {
            if let Some((name, indices)) = external_target(&operand, state)? {
                *pos += 1;
                let (line_no, preview) = get_error_context(&operand, state);
                return external_result(state.ext.read_text(&name, &indices), &name, line_no, preview)
                    .map(Operand::Text);
            }
        }
    }
    evaluate_or(pairs, pos, state).map(Operand::Number)
}

/// Validate a bit-by-bit operand: the manual restricts B_AND/B_XOR/B_OR to
/// CHAR/INT (with automatic conversion); a fractional, non-finite or
/// out-of-range REAL has no defined bit pattern, and `as i64` would silently
/// truncate/saturate it - loud error instead.
fn bit_operand(value: f64, operator: &Pair<Rule>, state: &State) -> Result<i64, ParsingError> {
    if !value.is_finite() || value.fract() != 0.0 || value.abs() >= 9_007_199_254_740_992.0 {
        let (line_no, preview) = get_error_context(operator, state);
        return Err(ParsingError::with_context(
            line_no,
            preview,
            "bit-by-bit operator".to_string(),
            format!(
                "{} requires integer operands (manual 4.1.3.2: types CHAR/INT), got {value}",
                operator.as_str()
            ),
        ));
    }
    Ok(value as i64)
}

fn evaluate_or(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut lhs = evaluate_xor(pairs, pos, state)?;
    while matches!(pairs.get(*pos).map(|p| p.as_rule()), Some(Rule::op_or)) {
        *pos += 1;
        let rhs = evaluate_xor(pairs, pos, state)?;
        lhs = ((lhs != 0.0) || (rhs != 0.0)) as u8 as f64;
    }
    Ok(lhs)
}

fn evaluate_xor(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut lhs = evaluate_and(pairs, pos, state)?;
    while matches!(pairs.get(*pos).map(|p| p.as_rule()), Some(Rule::op_xor)) {
        *pos += 1;
        let rhs = evaluate_and(pairs, pos, state)?;
        lhs = ((lhs != 0.0) != (rhs != 0.0)) as u8 as f64;
    }
    Ok(lhs)
}

fn evaluate_and(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut lhs = evaluate_b_or(pairs, pos, state)?;
    while matches!(pairs.get(*pos).map(|p| p.as_rule()), Some(Rule::op_and)) {
        *pos += 1;
        let rhs = evaluate_b_or(pairs, pos, state)?;
        lhs = ((lhs != 0.0) && (rhs != 0.0)) as u8 as f64;
    }
    Ok(lhs)
}

fn evaluate_b_or(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut lhs = evaluate_b_xor(pairs, pos, state)?;
    while matches!(pairs.get(*pos).map(|p| p.as_rule()), Some(Rule::op_b_or)) {
        let operator = pairs[*pos].clone();
        *pos += 1;
        let rhs = evaluate_b_xor(pairs, pos, state)?;
        lhs = (bit_operand(lhs, &operator, state)? | bit_operand(rhs, &operator, state)?) as f64;
    }
    Ok(lhs)
}

fn evaluate_b_xor(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut lhs = evaluate_b_and(pairs, pos, state)?;
    while matches!(pairs.get(*pos).map(|p| p.as_rule()), Some(Rule::op_b_xor)) {
        let operator = pairs[*pos].clone();
        *pos += 1;
        let rhs = evaluate_b_and(pairs, pos, state)?;
        lhs = (bit_operand(lhs, &operator, state)? ^ bit_operand(rhs, &operator, state)?) as f64;
    }
    Ok(lhs)
}

fn evaluate_b_and(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut lhs = evaluate_additive(pairs, pos, state)?;
    while matches!(pairs.get(*pos).map(|p| p.as_rule()), Some(Rule::op_b_and)) {
        let operator = pairs[*pos].clone();
        *pos += 1;
        let rhs = evaluate_additive(pairs, pos, state)?;
        lhs = (bit_operand(lhs, &operator, state)? & bit_operand(rhs, &operator, state)?) as f64;
    }
    Ok(lhs)
}

fn evaluate_additive(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut lhs = evaluate_multiplicative(pairs, pos, state)?;
    while let Some(pair) = pairs.get(*pos) {
        match pair.as_rule() {
            Rule::op_add => {
                *pos += 1;
                lhs += evaluate_multiplicative(pairs, pos, state)?;
            }
            Rule::op_sub => {
                *pos += 1;
                lhs -= evaluate_multiplicative(pairs, pos, state)?;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn evaluate_multiplicative(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut lhs = evaluate_unary(pairs, pos, state)?;
    while let Some(pair) = pairs.get(*pos) {
        match pair.as_rule() {
            Rule::op_mul => {
                *pos += 1;
                lhs *= evaluate_unary(pairs, pos, state)?;
            }
            Rule::op_div => {
                *pos += 1;
                lhs /= evaluate_unary(pairs, pos, state)?;
            }
            Rule::op_int_div => {
                let (line_no, preview) = get_error_context(pair, state);
                *pos += 1;
                let rhs = evaluate_unary(pairs, pos, state)?;
                if rhs == 0.0 {
                    return Err(ParsingError::ParsingContext {
                        line_no,
                        column: None,
                        preview,
                        context: "integer division".to_string(),
                        message: "Integer division (DIV) by zero".to_string(),
                    });
                }
                // DIV divides the REAL operands and truncates the result
                // (manual 4.1.3.1: 7 DIV 4.1 = 1); operands are NOT
                // truncated first.
                lhs = (lhs / rhs).trunc();
            }
            Rule::op_mod => {
                *pos += 1;
                lhs %= evaluate_unary(pairs, pos, state)?;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn evaluate_unary(pairs: &[Pair<Rule>], pos: &mut usize, state: &mut State) -> Result<f64, ParsingError> {
    let mut prefixes: Vec<Rule> = Vec::new();
    while let Some(rule) = pairs
        .get(*pos)
        .map(|p| p.as_rule())
        .filter(|r| matches!(r, Rule::neg | Rule::not_op))
    {
        prefixes.push(rule);
        *pos += 1;
    }
    let pair = pairs.get(*pos).ok_or_else(|| {
        let (line_no, preview) = pairs
            .last()
            .map(|p| get_error_context(p, state))
            .unwrap_or((0, "(could not retrieve line)".to_string()));
        ParsingError::ParsingContext {
            line_no,
            column: None,
            preview,
            context: "evaluate_unary".to_string(),
            message: "Expected an operand at end of expression".to_string(),
        }
    })?;
    if pair.as_rule() != Rule::primary {
        let (line_no, preview) = get_error_context(pair, state);
        return Err(ParsingError::UnexpectedRule {
            rule: pair.as_rule(),
            context: "evaluate_unary".to_string(),
            line_no,
            preview,
            message: format!("Expected an operand, found {:?}", pair.as_rule()),
        });
    }
    *pos += 1;
    let mut value = interpret_primary(pair.clone(), state)?;
    // Prefixes apply innermost-first: in `NOT -X` the negation happens
    // before the logical NOT, so fold over them right to left.
    for applied in prefixes.iter().rev() {
        value = match applied {
            Rule::neg => -value,
            Rule::not_op => {
                if value == 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            _ => unreachable!("prefix loop only collects neg/not_op"),
        };
    }
    Ok(value)
}
/// Classify a lexically G-shaped command (`G<digits>` or `GFRAME[<n>]`)
/// against the vocabulary table: the column key is the G-group name, the
/// value the canonical command. An unknown G number is a hard error, like
/// alarm 12470 "undefined G function" on a real control.
fn interpret_g_command(g_command: Pair<Rule>, state: &mut State) -> Result<(&'static str, String), ParsingError> {
    let command_str = g_command.as_str().trim().to_string();
    // Normalize both case and padding: downstream frame/curve handling
    // compares canonical codes, so g02 and G018 must become G2 and G18.
    let code = crate::modal_groups::normalize_g_command(&command_str);
    if let Some(error) = value_taking_g_command(&code, &g_command, state) {
        return Err(error);
    }
    match crate::modal_groups::classify_g_command(&code) {
        Some((group, modal)) => {
            // The frame model needs the active plane for RPL and the arc check.
            if group == "gg06_plane_select" {
                state.set_plane(&code);
            }
            if modal && state.ext.active() {
                state.ext.modal_g.insert(group, code.clone());
            }
            Ok((group, code))
        }
        None => {
            let (line_no, preview) = get_error_context(&g_command, state);
            Err(ParsingError::UnknownGCommand {
                line_no,
                preview,
                code: command_str.to_uppercase(),
            })
        }
    }
}
/// G group 3 words whose axis values are no target position. Read as a plain
/// G word they would turn those values into a move.
fn value_taking_g_command(code: &str, g_command: &Pair<Rule>, state: &State) -> Option<ParsingError> {
    if !matches!(code, "G58" | "G59" | "G25" | "G26" | "G110" | "G111" | "G112") {
        return None;
    }
    let (line_no, preview) = get_error_context(g_command, state);
    Some(ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("{code} after another statement"),
        hint: format!("{code} takes the axis values of its block and must start a separate NC block."),
    })
}
fn interpret_m_command(m_command: Pair<Rule>) -> (String, String) {
    // Log the interpretd M command for debugging
    //println!("Parsed M command: {:?}", m_command);

    // Initially, set the command string to the entire M command (e.g., "M3")
    // the parser should ommit trailing spaces, however, if there are any, remove them
    // (uppercased: the language is case-insensitive, m30 IS M30)
    let command_str = m_command.as_str().trim_end().to_uppercase();

    // Return the tuple with the rule name as the column header and the specific M command as the value
    ("M".to_string(), command_str)
}
fn interpret_tool_selection(
    tool_selection: Pair<Rule>,
    output: &mut Output,
    _state: &mut State,
) -> Result<(), ParsingError> {
    // Get the last HashMap from the output vector to insert the tool selection.
    let last = output.last_mut().expect("Output vector should not be empty");

    // `tool_selection` = { ^"T" ~ "=" ~ string_value }; string_value wraps the
    // inner `string`, so descend one level to read the tool name.
    let mut tool_name = String::new();

    // Iterate over the inner pairs to collect the strings.
    for pair in tool_selection.into_inner() {
        match pair.as_rule() {
            Rule::string_value => {
                if let Some(inner) = pair.into_inner().next() {
                    tool_name.push_str(inner.as_str());
                }
            }
            Rule::string => {
                tool_name.push_str(pair.as_str());
            }
            _ => {
                // Handle unexpected rules.
                return Err(ParsingError::UnexpectedRule {
                    rule: pair.as_rule(),
                    context: "interpret_tool_selection".to_string(),
                    line_no: pair.line_col().0,
                    preview: String::from("(state not available)"),
                    message: format!("Unexpected rule in interpret_tool_selection: {:?}", pair.as_rule()),
                });
            }
        }
    }

    // Insert the tool name into the output.
    last.insert("T", Value::Str(tool_name));

    Ok(())
}
/// The base name a DEF item declares (`DEF REAL A=1, B[3]`), for local scoping.
pub(crate) fn declared_base(item: &Pair<Rule>, state: &State) -> Option<String> {
    match item.as_rule() {
        Rule::assignment => definition_target_name(item, state),
        Rule::variable => interpret_variable(item.clone(), state).ok(),
        Rule::variable_array => interpret_identifier(item.clone().into_inner().next()?).ok(),
        Rule::assignment_multi => {
            let array = item.clone().into_inner().next()?;
            interpret_identifier(array.into_inner().next()?).ok()
        }
        _ => None,
    }
}

/// If `pair` (a `variable` or `variable_array`) names a variable the external
/// provider serves, its base name and evaluated indices.
fn external_target(
    pair: &Pair<Rule>,
    state: &mut State,
) -> Result<Option<(String, Vec<crate::subprogram::ExternalIndex>)>, ParsingError> {
    use crate::subprogram::ExternalIndex;
    if !state.ext.has_external() {
        return Ok(None);
    }
    match pair.as_rule() {
        Rule::variable => {
            let name = pair.as_str().trim().to_uppercase();
            Ok(state.ext.is_external(&name).then_some((name, Vec::new())))
        }
        Rule::variable_array => {
            let mut inner = pair.clone().into_inner();
            let (Some(name_pair), Some(indices_pair)) = (inner.next(), inner.next()) else {
                return Ok(None);
            };
            let name = name_pair.as_str().to_uppercase();
            if !state.ext.is_external(&name) {
                return Ok(None);
            }
            let mut indices = Vec::new();
            for index in indices_pair.into_inner() {
                let text = index.as_str().trim().to_uppercase();
                // An axis name is passed on as written: its meaning is the provider's.
                if state.is_axis(&text) || (is_index_keyword(&text) && !state.symbol_table.contains_key(&text)) {
                    indices.push(ExternalIndex::Name(text));
                    continue;
                }
                let value = evaluate_expression(index.clone(), state)?;
                if value.fract() != 0.0 {
                    return Err(annotate_error(
                        &index,
                        "external variable",
                        format!("index {value} of '{name}' is not an integer"),
                        state,
                    ));
                }
                indices.push(ExternalIndex::Int(value as i64));
            }
            Ok(Some((name, indices)))
        }
        _ => Ok(None),
    }
}

/// Index words that name something on the machine and are no variables: a
/// machine axis (`AX1`) or a frame component (`$P_UIFR[1, X, TR]`).
fn is_index_keyword(text: &str) -> bool {
    matches!(text, "TR" | "FI" | "RT" | "SC" | "MI")
        || text
            .strip_prefix("AX")
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The terms of a frame chain, arguments evaluated in program order.
fn frame_terms(chain: Pair<Rule>, state: &mut State) -> Result<Vec<crate::subprogram::FrameTerm>, ParsingError> {
    use crate::subprogram::{FrameArgument, FrameTerm};
    let mut terms = Vec::new();
    for term in chain.into_inner() {
        let mut parts = term.into_inner();
        let function = parts
            .next()
            .expect("frame_term starts with frame_fun")
            .as_str()
            .to_uppercase();
        let mut arguments = Vec::new();
        for argument in parts.next().into_iter().flat_map(|args| args.into_inner()) {
            let text = argument.as_str().trim().to_uppercase();
            if state.is_axis(&text) || is_index_keyword(&text) {
                arguments.push(FrameArgument::Axis(text));
                continue;
            }
            let (line_no, preview) = get_error_context(&argument, state);
            arguments.push(FrameArgument::Number(eval_number_arg(
                &unwrap_lone_operand(argument),
                state,
                line_no,
                &preview,
            )?));
        }
        terms.push(FrameTerm { function, arguments });
    }
    Ok(terms)
}

/// Turn a provider outcome into the interpreter's error type.
fn external_result<T>(
    result: Result<T, crate::subprogram::ExternalError>,
    name: &str,
    line_no: usize,
    preview: String,
) -> Result<T, ParsingError> {
    use crate::subprogram::ExternalError;
    result.map_err(|error| match error {
        ExternalError::Closed => ParsingError::StreamClosed,
        ExternalError::Failed(message) => ParsingError::with_context(
            line_no,
            preview,
            "external variable".to_string(),
            format!("the provider failed on '{name}': {message}"),
        ),
    })
}

/// A PROC header reached in sequence. The main program has no caller, so a
/// header with parameters there cannot be satisfied.
fn reject_unbound_parameters(header: &Pair<Rule>, state: &State) -> Result<(), ParsingError> {
    let has_parameters = header.clone().into_inner().any(|p| p.as_rule() == Rule::proc_params);
    if has_parameters && state.ext.frames.len() <= 1 {
        return Err(annotate_error(
            header,
            "subprogram header",
            "this program declares parameters, so it can only run as a subprogram: call it from a main program and pass its text in `subprograms`".to_string(),
            state,
        ));
    }
    Ok(())
}

/// One parameter of a PROC header.
struct ProcParam<'i> {
    by_reference: bool,
    is_string: bool,
    is_array: bool,
    name: String,
    default: Option<Pair<'i, Rule>>,
}

fn proc_params<'i>(header: Option<Pair<'i, Rule>>) -> Vec<ProcParam<'i>> {
    let Some(params) = header.and_then(|h| h.into_inner().find(|p| p.as_rule() == Rule::proc_params)) else {
        return Vec::new();
    };
    params
        .into_inner()
        .map(|param| {
            let mut spec = ProcParam {
                by_reference: false,
                is_string: false,
                is_array: false,
                name: String::new(),
                default: None,
            };
            for part in param.into_inner() {
                match part.as_rule() {
                    Rule::var_kw => spec.by_reference = true,
                    Rule::data_type => spec.is_string = part.as_str().to_uppercase().starts_with("STRING"),
                    Rule::identifier => spec.name = part.as_str().to_uppercase(),
                    Rule::proc_array => spec.is_array = true,
                    _ => spec.default = Some(part),
                }
            }
            spec
        })
        .collect()
}

/// The value a parameter starts with, evaluated in the caller's scope.
enum BoundValue {
    Number(f64),
    Text(String),
    /// VAR scalar: the caller's key and its value.
    NumberRef(String, f64),
    TextRef(String, String),
    /// VAR array: the caller's base name and its elements as (index suffix, value).
    ArrayRef(String, Vec<(String, f64)>),
}

/// The numeric value of a call argument or parameter default.
fn evaluate_call_number(arg: &Pair<Rule>, state: &mut State) -> Result<f64, ParsingError> {
    // A lone operand is a plain expression; anything else is a string construct.
    let mut operands = arg.clone().into_inner();
    if let (Some(operand), None) = (operands.next(), operands.next()) {
        if let Some(expression) = operand.into_inner().next().filter(|p| p.as_rule() == Rule::expression) {
            if !expression_is_string(&expression, state) {
                return evaluate_expression(expression, state);
            }
        }
    }
    Err(annotate_error(
        arg,
        "subprogram call",
        format!("expected a number but got the string {}", arg.as_str().trim()),
        state,
    ))
}

/// Execute the subprogram `name` for the call `statement`: bind the PROC
/// parameters, run the body in its own local scope, copy VAR parameters back.
fn call_subprogram(
    statement: &Pair<Rule>,
    call: CallParts,
    repetitions: u32,
    output: &mut Output,
    state: &mut State,
) -> Result<(), ParsingError> {
    let (call_line, call_preview) = get_error_context(statement, state);
    run_subprogram(
        &call.name,
        call.arguments,
        repetitions,
        call_line,
        call_preview,
        output,
        state,
    )
}

/// Run the subprogram that replaces an M function programmed in this block,
/// if one is configured. The replacement does not apply inside itself.
fn run_m_function_subprograms(
    block_line: usize,
    m_codes: &[String],
    output: &mut Output,
    state: &mut State,
) -> Result<(), ParsingError> {
    for code in m_codes {
        let Ok(number) = code.trim_start_matches(['M', 'm']).parse::<u32>() else {
            continue;
        };
        let Some(name) = state.ext.m_functions.get(&number).cloned() else {
            continue;
        };
        if state.ext.frames.iter().any(|frame| frame.name == name) {
            continue;
        }
        let preview = state.get_line(block_line).unwrap_or("").to_string();
        if !state.ext.subprograms.contains_key(&name) {
            return Err(ParsingError::with_context(
                block_line,
                preview,
                "M function replacement".to_string(),
                format!("M{number} is mapped to subprogram {name}, which is not among the supplied subprograms"),
            ));
        }
        run_subprogram(&name, None, 1, block_line, preview, output, state)?;
    }
    Ok(())
}

fn run_subprogram(
    name: &str,
    arguments: Option<Pair<Rule>>,
    repetitions: u32,
    call_line: usize,
    call_preview: String,
    output: &mut Output,
    state: &mut State,
) -> Result<(), ParsingError> {
    let call_error = |message: String| {
        ParsingError::with_context(
            call_line,
            call_preview.clone(),
            format!("call of subprogram {name}"),
            message,
        )
    };
    if state.ext.frames.len() > crate::subprogram::MAX_CALL_DEPTH {
        return Err(call_error(format!(
            "calls are nested more than {} levels deep",
            crate::subprogram::MAX_CALL_DEPTH
        )));
    }
    let subprogram = state
        .ext
        .subprograms
        .get(name)
        .cloned()
        .expect("caller checked the name");
    let parsed = state.ext.parsed_body(name).map_err(call_error)?;
    let blocks = parsed.blocks();
    let header = blocks
        .clone()
        .into_inner()
        .flat_map(|block| block.into_inner())
        .find(|item| item.as_rule() == Rule::proc_header);
    let saves_g_functions = header.clone().is_some_and(|header| {
        header
            .into_inner()
            .any(|part| part.as_rule() == Rule::proc_attr && part.as_str().eq_ignore_ascii_case("SAVE"))
    });
    let params = proc_params(header);
    for param in &params {
        if state.is_axis(&param.name) || state.is_block_address(&param.name) {
            return Err(call_error(format!(
                "parameter {} of the PROC header has the name of an axis or address",
                param.name
            )));
        }
        if state.ext.is_external(&param.name) {
            return Err(call_error(format!(
                "parameter {} of the PROC header has the name of an external variable",
                param.name
            )));
        }
    }

    let arguments: Vec<Pair<Rule>> = arguments
        .map(|arguments| {
            // An omitted argument leaves no trace in the parse tree, so
            // positions after it would shift silently.
            let raw: String = arguments.as_str().split_whitespace().collect();
            if raw.starts_with(',') || raw.contains(",,") {
                return Err(call_error("omitted arguments are not supported".to_string()));
            }
            Ok(arguments.into_inner().collect())
        })
        .transpose()?
        .unwrap_or_default();
    if arguments.len() > params.len() {
        return Err(call_error(format!(
            "{} arguments passed, the PROC header declares {}",
            arguments.len(),
            params.len()
        )));
    }

    // Evaluate everything in the caller's scope before it is hidden.
    let mut bound: Vec<BoundValue> = Vec::with_capacity(params.len());
    for (index, param) in params.iter().enumerate() {
        let argument = arguments.get(index);
        let value = if param.by_reference {
            bind_reference(param, argument, state, &call_error)?
        } else {
            match argument.or(param.default.as_ref()) {
                Some(source) if param.is_string => BoundValue::Text(evaluate_string(source.clone(), state)?),
                Some(source) => BoundValue::Number(evaluate_call_number(source, state)?),
                // An argument left off the end starts at zero, as on the control.
                None if param.is_string => BoundValue::Text(String::new()),
                None => BoundValue::Number(0.0),
            }
        };
        bound.push(value);
    }

    // PROC ... SAVE: the modal G functions before the call return after its last run.
    let saved_g_functions = saves_g_functions.then(|| state.ext.modal_g.clone());
    // Manual 4.2.3.3: the arguments are passed once, on the first run; a VAR
    // parameter still refers to the caller's variable on every run.
    for pass in 0..repetitions {
        if pass > 0 {
            for (index, param) in params.iter().enumerate() {
                if param.by_reference {
                    bound[index] = bind_reference(param, arguments.get(index), state, &call_error)?;
                }
            }
        }
        run_subprogram_pass(
            name,
            &subprogram,
            blocks.clone(),
            &params,
            &bound,
            call_line,
            &call_error,
            output,
            state,
        )?;
    }
    // The rest of the calling block gets a row of its own, after the body's rows.
    output.start_row(call_line)?;
    if let Some(saved) = saved_g_functions {
        restore_g_functions(name, saved, output, state, call_line)?;
    }
    Ok(())
}

/// One run of a subprogram body with its parameters bound to `bound`.
#[allow(clippy::too_many_arguments)]
fn run_subprogram_pass(
    name: &str,
    subprogram: &crate::subprogram::Subprogram,
    blocks: Pair<Rule>,
    params: &[ProcParam],
    bound: &[BoundValue],
    call_line: usize,
    call_error: &dyn Fn(String) -> ParsingError,
    output: &mut Output,
    state: &mut State,
) -> Result<(), ParsingError> {
    state.enter_call(name);
    for (param, value) in params.iter().zip(bound) {
        state.declare_local(&param.name);
        match value {
            BoundValue::Number(v) | BoundValue::NumberRef(_, v) => {
                state.symbol_table.insert(param.name.clone(), *v);
            }
            BoundValue::Text(t) | BoundValue::TextRef(_, t) => {
                state.string_table.insert(param.name.clone(), t.clone());
            }
            BoundValue::ArrayRef(_, elements) => {
                for (suffix, v) in elements {
                    state.symbol_table.insert(format!("{}{suffix}", param.name), *v);
                }
            }
        }
    }
    let caller_source = state.swap_source(subprogram.source.clone(), subprogram.line_offsets.clone());
    let (outer_line, path) = match output.call_context() {
        Some((line, path)) => (*line, format!("{path}/{name}")),
        None => (call_line, name.to_string()),
    };
    let caller_context = output.set_call_context(Some((outer_line, path)));

    let result = match interpret_blocks(blocks, output, state) {
        Ok(BlockFlow::Jump(request)) => Err(request.into_not_found_error(state)),
        Ok(BlockFlow::Continue | BlockFlow::EndProgram) => Ok(()),
        Err(error) => Err(error),
    };

    // Read the VAR parameters while the callee's scope still exists.
    let mut numbers_back: Vec<(String, f64)> = Vec::new();
    let mut strings_back: Vec<(String, String)> = Vec::new();
    let mut written_both_ways: Option<(String, String)> = None;
    for (param, value) in params.iter().zip(bound) {
        match value {
            // Only a value the subprogram changed goes back, so a direct
            // write to the caller's variable inside the subprogram survives.
            BoundValue::NumberRef(key, before) => {
                if let Some(v) = state.symbol_table.get(&param.name) {
                    if v.to_bits() != before.to_bits() {
                        // The caller's variable is visible here only when it is global and
                        // the parameter does not shadow it by having the same name.
                        let direct = *key != param.name
                            && state
                                .symbol_table
                                .get(key)
                                .is_some_and(|now| now.to_bits() != before.to_bits());
                        if direct {
                            written_both_ways = Some((key.clone(), param.name.clone()));
                        }
                        numbers_back.push((key.clone(), *v));
                    }
                }
            }
            BoundValue::TextRef(key, before) => {
                if let Some(t) = state.string_table.get(&param.name) {
                    if t != before {
                        strings_back.push((key.clone(), t.clone()));
                    }
                }
            }
            BoundValue::ArrayRef(key, before) => {
                let prefix = format!("{}[", param.name);
                for (k, v) in &state.symbol_table {
                    if k.starts_with(&prefix) {
                        let suffix = &k[param.name.len()..];
                        let unchanged = before.iter().any(|(s, b)| s == suffix && b.to_bits() == v.to_bits());
                        if !unchanged {
                            numbers_back.push((format!("{key}{suffix}"), *v));
                        }
                    }
                }
            }
            BoundValue::Number(_) | BoundValue::Text(_) => {}
        }
    }
    state.swap_source(caller_source.0, caller_source.1);
    output.set_call_context(caller_context);
    state.leave_call();
    match result {
        Ok(()) => {}
        Err(ParsingError::StreamClosed) => return Err(ParsingError::StreamClosed),
        Err(error) => return Err(call_error(error.to_string())),
    }
    // A VAR parameter is copied in and out, not aliased, so the order of the
    // two writes is lost.
    if let Some((key, param)) = written_both_ways {
        return Err(call_error(format!(
            "the subprogram wrote {key} both directly and through its VAR parameter {param}; that is not supported"
        )));
    }
    for (key, value) in numbers_back {
        output.record_variable_change(&key, value);
        state.symbol_table.insert(key, value);
    }
    state.string_table.extend(strings_back);
    Ok(())
}

/// PROC ... SAVE: the modal G functions active before the call are active
/// again after it (manual 4.2.2.4). They go on the row after the body's rows.
fn restore_g_functions(
    name: &str,
    saved: HashMap<&'static str, String>,
    output: &mut Output,
    state: &mut State,
    line_no: usize,
) -> Result<(), ParsingError> {
    let changed: Vec<(&'static str, String)> = state
        .ext
        .modal_g
        .iter()
        .filter(|(group, code)| saved.get(*group) != Some(code))
        .map(|(group, code)| (*group, code.clone()))
        .collect();
    for (group, code) in changed {
        match saved.get(group) {
            Some(before) => {
                if group == "gg06_plane_select" {
                    state.set_plane(before);
                } else if group == "gg08_work_offset" {
                    state.select_work_offset(before, line_no, false)?;
                }
                if let Some(row) = output.last_mut() {
                    row.insert(group, Value::Str(before.clone()));
                }
                state.ext.modal_g.insert(group, before.clone());
            }
            // The program never set this group, so its value before the call
            // is the control's default, which is not known here.
            None => crate::state::emit_warning(format_args!(
                "Warning: subprogram {name} has the SAVE attribute and set {code}; the value of {group} before the call is not known, so {code} stays active"
            )),
        }
    }
    Ok(())
}

/// Bind a VAR parameter to the caller's variable named by `argument`.
fn bind_reference(
    param: &ProcParam,
    argument: Option<&Pair<Rule>>,
    state: &State,
    call_error: &dyn Fn(String) -> ParsingError,
) -> Result<BoundValue, ParsingError> {
    let Some(argument) = argument else {
        return Err(call_error(format!("VAR parameter {} needs an argument", param.name)));
    };

    let key: String = argument.as_str().split_whitespace().collect::<String>().to_uppercase();
    let value = if param.is_array {
        let prefix = format!("{key}[");
        let elements: Vec<(String, f64)> = state
            .symbol_table
            .iter()
            .filter(|(k, _)| k.starts_with(&prefix))
            .map(|(k, v)| (k[key.len()..].to_string(), *v))
            .collect();
        if elements.is_empty() {
            return Err(call_error(format!(
                "'{key}' passed for VAR array parameter {} is not a defined array",
                param.name
            )));
        }
        BoundValue::ArrayRef(key, elements)
    } else if param.is_string {
        match state.string_table.get(&key) {
            Some(text) => BoundValue::TextRef(key, text.clone()),
            None => {
                return Err(call_error(format!(
                    "'{key}' passed for VAR parameter {} is not a defined STRING variable",
                    param.name
                )))
            }
        }
    } else {
        match state.symbol_table.get(&key) {
            Some(value) => BoundValue::NumberRef(key, *value),
            None => {
                return Err(call_error(format!(
                    "'{key}' passed for VAR parameter {} is not a defined variable",
                    param.name
                )))
            }
        }
    };
    Ok(value)
}

/// A subprogram call statement taken apart.
pub(crate) struct CallParts<'i> {
    /// The subprogram name, uppercased.
    pub(crate) name: String,
    /// The call as recorded in the call column.
    text: String,
    arguments: Option<Pair<'i, Rule>>,
    pcall: bool,
    path: Option<&'i str>,
    repetitions: Option<Pair<'i, Rule>>,
}

pub(crate) fn call_parts<'i>(statement: &Pair<'i, Rule>) -> CallParts<'i> {
    let mut pcall = false;
    let mut path = None;
    let mut target = None;
    let mut repetitions = None;
    for part in statement.clone().into_inner() {
        match part.as_rule() {
            Rule::pcall_kw => pcall = true,
            Rule::call_path => path = Some(part.as_str()),
            Rule::call_target => target = Some(part),
            Rule::call_repetitions => repetitions = Some(part),
            _ => {}
        }
    }
    let target = target.expect("a call has a call_target");
    let mut inner = target.clone().into_inner();
    let name = inner.next().map(|p| p.as_str().to_uppercase()).unwrap_or_default();
    // A plain call records its target span as written, as it always has.
    let text = if pcall || repetitions.is_some() {
        target.as_str().trim().to_string()
    } else {
        target.as_str().to_string()
    };
    CallParts {
        name,
        text,
        arguments: inner.next(),
        pcall,
        path,
        repetitions,
    }
}

/// The number of program runs set with `P<n>` or `P=<expr>` after a call.
fn call_repetition_count(pair: Pair<Rule>, state: &mut State) -> Result<u32, ParsingError> {
    let value = match pair.clone().into_inner().next() {
        Some(p) if p.as_rule() == Rule::call_repetitions_literal => p.as_str()[1..].parse::<f64>().unwrap_or(f64::NAN),
        Some(p) => evaluate_expression(p, state)?,
        None => f64::NAN,
    };
    // Manual 4.2.3.3: an INT from 1 to 9999.
    if value.fract() != 0.0 || !(1.0..=9999.0).contains(&value) {
        return Err(annotate_error(
            &pair,
            "subprogram call",
            format!("the number of program repetitions must be an integer from 1 to 9999, got {value}"),
            state,
        ));
    }
    Ok(value as u32)
}

/// A block holds one subprogram call: the output row has one call cell, and
/// a second call would silently replace the first. A repeat count before the
/// name would otherwise run the call once or set a variable P.
/// `PRESETON` and `PRESETONS` stand alone in their block (manual 4.8.5): next
/// to motion words the row could not tell the preset values from the movement.
fn reject_mixed_preset(block: &Pair<Rule>, state: &State) -> Result<(), ParsingError> {
    let mut preset: Option<Pair<Rule>> = None;
    let mut others = 0;
    for item in block.clone().into_inner() {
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
            Err(annotate_error(
                &call,
                &name,
                format!("{name} must be alone in the block (manual 4.8.5)"),
                state,
            ))
        }
        _ => Ok(()),
    }
}

/// Refuse a call that is neither a registered subprogram, which takes
/// precedence, nor a callable name: calling a word like N10G55 or Y2O would
/// silently lose its commands (#140).
fn refuse_uncallable(call: &Pair<Rule>, parts: &CallParts, state: &State) -> Result<(), ParsingError> {
    if crate::words::is_callable_name(&parts.name) || state.ext.subprograms.contains_key(&parts.name) {
        return Ok(());
    }
    let (line_no, preview) = get_error_context(call, state);
    let used_as = crate::words::NameUse::Call;
    Err(crate::words::invalid_name_error(
        &parts.name,
        parts.text.trim(),
        used_as,
        line_no,
        preview,
    ))
}

/// Refuse a block that holds a synchronized action before any of its words
/// runs: its actions belong to the main run (manual 4.18), not to the program.
fn reject_synchronized_action(block: &Pair<Rule>, state: &State) -> Result<(), ParsingError> {
    let Some(action) = synchronized_action_of(block) else {
        return Ok(());
    };
    let (line_no, preview) = get_error_context(&action, state);
    Err(ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: "A synchronized action (NC programming manual 4.18)".to_string(),
        hint: "Synchronized actions are not executed by this interpreter, so the block is refused, not run as ordinary statements.".to_string(),
    })
}

/// The synchronized action of a block. The grammar puts it last, before the
/// comment, so only the end of the block is read.
fn synchronized_action_of<'i>(block: &Pair<'i, Rule>) -> Option<Pair<'i, Rule>> {
    let mut items = block.clone().into_inner();
    let last = match items.next_back() {
        Some(comment) if comment.as_rule() == Rule::comment => items.next_back(),
        last => last,
    };
    last.filter(|item| item.as_rule() == Rule::synchronized_action)
}

/// The checks every block passes before it starts its output row, on both execution paths.
pub(crate) fn check_block(block: &Pair<Rule>, state: &State) -> Result<(), ParsingError> {
    reject_synchronized_action(block, state)?;
    reject_second_call(block, state)
}

fn reject_second_call(block: &Pair<Rule>, state: &State) -> Result<(), ParsingError> {
    reject_mixed_preset(block, state)?;
    let mut first: Option<Pair<Rule>> = None;
    let mut count_before: Option<Pair<Rule>> = None;
    for statement in block.clone().into_inner().filter(|p| p.as_rule() == Rule::statement) {
        let Some(item) = statement.into_inner().next() else {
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
        // Refused here, so the first word that is no call is the one reported.
        refuse_uncallable(&call, &parts, state)?;
        if let Some(count) = count_before.as_ref().filter(|_| first.is_none()) {
            return Err(annotate_error(
                &count,
                "subprogram call",
                format!(
                    "{} before the call {}: a repeat count follows the subprogram name (manual 4.2.3.3)",
                    count.as_str().trim(),
                    call.as_str().trim()
                ),
                state,
            ));
        }
        if let Some(first) = &first {
            return Err(annotate_error(
                &call,
                "subprogram call",
                format!(
                    "{} follows the call {} in the same block; program one call per block",
                    call.as_str().trim(),
                    first.as_str().trim()
                ),
                state,
            ));
        }
        first = Some(call);
    }
    Ok(())
}

/// `FGROUP(<axes>)` (manual 3.7.1): the comma-separated channel axes the path
/// feed refers to, uppercased, or `""` for `FGROUP()` (the machine-data
/// default). `None` when the call is not FGROUP. Every argument must be a
/// configured axis name: FGROUP takes channel axis names only.
fn interpret_fgroup(call: &Pair<Rule>, state: &State) -> Result<Option<String>, ParsingError> {
    let parts = call_parts(call);
    // Bare `FGROUP` without parentheses is not the predefined procedure.
    if parts.name != "FGROUP" || !parts.text.contains('(') {
        return Ok(None);
    }
    if parts.pcall || parts.repetitions.is_some() {
        return Err(annotate_error(
            call,
            "FGROUP",
            "FGROUP is a predefined procedure; PCALL and a repeat count do not apply".to_string(),
            state,
        ));
    }
    let mut axes: Vec<String> = Vec::new();
    for argument in parts.arguments.into_iter().flat_map(|arguments| arguments.into_inner()) {
        let axis = argument.as_str().trim().to_uppercase();
        if !state.is_channel_axis(&axis) {
            let (line_no, preview) = get_error_context(&argument, state);
            return Err(ParsingError::UnexpectedAxis {
                axis,
                axes: state.channel_axes(),
                line_no,
                preview,
            });
        }
        axes.push(axis);
    }
    Ok(Some(axes.join(",")))
}

/// `PRESETON(<axis>, <value>, ...)` and `PRESETONS` (manual 4.8.5): the new
/// actual value of each named axis, in pairs. `None` when the call is neither.
/// The axis does not move; later absolute and incremental values start from
/// the new value.
fn interpret_preset(call: &Pair<Rule>, state: &mut State) -> Result<Option<Vec<(String, f64)>>, ParsingError> {
    let parts = call_parts(call);
    let name = parts.name.as_str();
    if (name != "PRESETON" && name != "PRESETONS") || !parts.text.contains('(') {
        return Ok(None);
    }
    if parts.pcall || parts.repetitions.is_some() {
        return Err(annotate_error(
            call,
            name,
            format!("{name} is a predefined procedure; PCALL and a repeat count do not apply"),
            state,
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
        return Err(annotate_error(
            call,
            name,
            format!("{name} does not take omitted arguments"),
            state,
        ));
    }
    let arguments: Vec<Pair<Rule>> = parts
        .arguments
        .into_iter()
        .flat_map(|arguments| arguments.into_inner())
        .collect();
    if arguments.is_empty() || arguments.len() % 2 == 1 || arguments.len() > 16 {
        return Err(annotate_error(
            call,
            name,
            format!("{name} takes one to eight pairs of an axis and its new actual value"),
            state,
        ));
    }
    let mut presets = Vec::new();
    for pair in arguments.chunks(2) {
        let axis = pair[0].as_str().trim().to_uppercase();
        // Programs that preset an axis outside the configured list ran before; keep them running.
        if !state.is_channel_axis(&axis) {
            let (line_no, _) = get_error_context(&pair[0], state);
            crate::state::emit_warning(format_args!(
                "Warning [line {}]: {} names '{}', which is not a configured axis; the preset is not applied",
                line_no, name, axis
            ));
            continue;
        }
        // The rotated frame couples the geometry axes, so one of them cannot take a value alone.
        if state.rotated && crate::frame::geometry_index(&axis).is_some() {
            return Err(annotate_error(
                call,
                name,
                format!("{name} on the geometry axis {axis} under an active rotation is not supported"),
                state,
            ));
        }
        presets.push((axis, evaluate_call_number(&pair[1], state)?));
    }
    Ok(Some(presets))
}

/// The per-axis setting an array reference names (`FGREF`, `ACC`, `JERKLIM`,
/// `VELOLIM`), `None` for any other array. The coupling variants (`ACCLIMA`,
/// ...) are refused here, for reads and writes alike.
fn axis_setting_word(pair: &Pair<Rule>, state: &State) -> Result<Option<AxisSetting>, ParsingError> {
    let Some(name) = pair.clone().into_inner().next() else {
        return Ok(None);
    };
    if name.as_rule() != Rule::identifier {
        return Ok(None);
    }
    if let Some(setting) = AxisSetting::from_coupling_command(name.as_str()) {
        let (line_no, preview) = get_error_context(pair, state);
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

/// The setting and output key of a per-axis setting assignment target such
/// as `FGREF[<axis>]`, `None` when the array is no such setting. The index is
/// an axis name, resolved without `axis_index_map`: the value is kept per
/// axis, not as an array variable. The interpreter does not know the axis
/// types, so any configured channel axis is accepted.
fn axis_setting_target(pair: &Pair<Rule>, state: &State) -> Result<Option<(AxisSetting, String)>, ParsingError> {
    let Some(setting) = axis_setting_word(pair, state)? else {
        return Ok(None);
    };
    let spec = setting.spec();
    let index: Vec<Pair<Rule>> = pair
        .clone()
        .into_inner()
        .nth(1)
        .into_iter()
        .flat_map(Pair::into_inner)
        .collect();
    let axis = match index.as_slice() {
        [single] => single.as_str().trim().to_uppercase(),
        _ => String::new(),
    };
    // A configured channel axis wins, also one named like a spindle (S1).
    if state.is_channel_axis(&axis) {
        return Ok(Some((setting, setting.column(&axis))));
    }
    let (line_no, preview) = get_error_context(pair, state);
    if is_spindle_designator(&axis) {
        let command = spec.command;
        let hint = if spec.spindle_form {
            format!("Spindles are not modelled. Only {command}[<axis>] for a channel axis is interpreted.")
        } else {
            format!("{command} has no spindle form, and spindles are not modelled. It takes a channel axis: {command}[<axis>].")
        };
        return Err(ParsingError::UnsupportedStatement {
            line_no,
            preview,
            statement: format!("{} for a spindle", pair.as_str().trim()),
            hint,
        });
    }
    Err(ParsingError::UnexpectedAxis {
        axis: indices_text(pair),
        axes: state.channel_axes(),
        line_no,
        preview,
    })
}

/// Whether an index (uppercase) names a spindle: `S`, `S<n>` or `SPI(<n>)`.
fn is_spindle_designator(index: &str) -> bool {
    index.starts_with("SPI(")
        || index
            .strip_prefix('S')
            .is_some_and(|number| number.bytes().all(|byte| byte.is_ascii_digit()))
}

/// The text between the brackets of an array reference, for error messages.
fn indices_text(pair: &Pair<Rule>) -> String {
    pair.clone()
        .into_inner()
        .nth(1)
        .map(|p| p.as_str().trim().to_string())
        .unwrap_or_default()
}

/// Axis and block-address names are case-insensitive; normalize them to
/// uppercase so state lookups and output columns are consistent regardless
/// of the case used in the program (`x=10` must hit the same axis, column and
/// translation as `X=10`; the bare word form `X10` is uppercase-only in the
/// grammar).
fn normalize_reserved_case(key: String, state: &State) -> String {
    if state.is_axis(&key) || state.is_block_address(&key) {
        key.to_uppercase()
    } else {
        key
    }
}

/// What an assignment wrote to. A caller decides by this, never by the shape of the key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AssignmentTarget {
    /// A numeric user variable, stored in the symbol table.
    Variable,
    /// A variable the external provider serves; nothing is stored here.
    External,
    /// A STRING variable or one of its characters.
    Text,
    /// An axis word: the value is a position in local coordinates.
    Axis,
    /// A block address such as I or CR: only the output row takes it.
    BlockAddress,
    /// A modal per-axis setting; the key is its output column.
    AxisSetting(AxisSetting),
}

/// The result of one assignment: the target, its key, and the number
/// assigned (`None` for a string or a frame value, which never reach the
/// numeric pipeline).
#[derive(Debug)]
pub(crate) struct Assigned {
    pub target: AssignmentTarget,
    pub key: String,
    pub value: Option<f64>,
}

impl Assigned {
    fn new(target: AssignmentTarget, key: String, value: Option<f64>) -> Self {
        Assigned { target, key, value }
    }
}

/// Refuse a setting command (or its coupling variant) written without an axis index.
fn reject_bare_axis_setting(variable: &Pair<Rule>, key: &str, state: &State) -> Result<(), ParsingError> {
    let Some(setting) = AxisSetting::reserving(key) else {
        return Ok(());
    };
    let (line_no, preview) = get_error_context(variable, state);
    let command = setting.spec().command;
    Err(ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("{} without an axis index", key.to_uppercase()),
        hint: format!(
            "{} is a reserved NC command, not a variable; the per-axis setting is written {command}[<axis>]=<value>.",
            key.to_uppercase()
        ),
    })
}

/// The words that start a synchronized action; the grammar's `sync_action_kw`
/// must match exactly these (a test holds the two together).
pub(crate) const SYNCHRONIZED_ACTION_KEYWORDS: &[&str] = &["WHENEVER", "WHEN", "FROM", "EVERY", "DO"];

/// Apply the name rule to an array element target before its index is resolved (#140).
fn check_array_target_name(target: &Pair<Rule>, state: &State) -> Result<(), ParsingError> {
    let Some(name) = target.clone().into_inner().next() else {
        return Ok(());
    };
    // The rule reads only names that start with a DIN word, in either case.
    if name.as_rule() != Rule::identifier || !crate::words::starts_with_a_din_word(name.as_str().trim()) {
        return Ok(());
    }
    let base = name.as_str().trim().to_uppercase();
    state.check_assignment_name(&base, None, target.as_str().trim(), target.line_col().0)
}

/// Interpret one assignment and say what it wrote to.
pub(crate) fn interpret_assignment(element: Pair<Rule>, state: &mut State) -> Result<Assigned, ParsingError> {
    let (element_line_no, element_preview) = get_error_context(&element, state);
    // The assignment starts at its target, so this is the column of the name.
    let element_column = state.undeclared.is_some().then(|| element.line_col().1);
    let mut inner_pairs = element.into_inner();

    let variable_pair = inner_pairs
        .next()
        .ok_or_else(|| ParsingError::InvalidElementCount { expected: 2, actual: 0 })?;
    let written = variable_pair.as_str().trim();

    let expression_pair = inner_pairs
        .next()
        .map(unwrap_lone_operand)
        .ok_or_else(|| ParsingError::InvalidElementCount { expected: 2, actual: 1 })?;

    if expression_pair.as_rule() == Rule::frame_chain {
        let Some((name, indices)) = external_target(&variable_pair, state)? else {
            return Err(ParsingError::with_context(
                element_line_no,
                element_preview,
                "frame assignment".to_string(),
                format!(
                    "a frame value can only be assigned to a variable served by `external_variables`; '{}' is not",
                    variable_pair.as_str().trim()
                ),
            ));
        };
        let frame = frame_terms(expression_pair, state)?;
        external_result(
            state.ext.write_frame(&name, &indices, &frame),
            &name,
            element_line_no,
            element_preview,
        )?;
        return Ok(Assigned::new(
            AssignmentTarget::External,
            variable_pair.as_str().trim().to_uppercase(),
            None,
        ));
    }

    // A string-valued right-hand side: a quoted literal, a `<<` concatenation,
    // or an expression that yields a string (a STRING variable read or a
    // string-returning function such as SPRINT/SUBSTR). All are stored as text.
    let rhs_is_string = matches!(expression_pair.as_rule(), Rule::string_value | Rule::string_expression)
        || (expression_pair.as_rule() == Rule::expression && expression_is_string(&expression_pair, state));
    if rhs_is_string {
        if let Some((name, _)) = external_target(&variable_pair, state)? {
            return Err(ParsingError::with_context(
                element_line_no,
                element_preview,
                "external variable".to_string(),
                format!("'{name}' is an external variable; a string cannot be assigned to it"),
            ));
        }
        let text = evaluate_string(expression_pair.clone(), state)?;
        // STRING[<index>] = <one char>: write a single character into a string
        // variable (manual 4.1.4.8), as opposed to reassigning the whole string.
        if variable_pair.as_rule() == Rule::variable_array {
            return interpret_string_char_write(variable_pair, text, state);
        }
        let key = normalize_reserved_case(interpret_variable(variable_pair.clone(), state)?, state);
        reject_bare_axis_setting(&variable_pair, &key, state)?;
        if state.is_axis(&key) || state.is_block_address(&key) {
            return Err(annotate_error(
                &expression_pair,
                "a numeric value",
                format!("cannot assign a string to '{key}'"),
                state,
            ));
        }
        if state.symbol_table.contains_key(&key) {
            return Err(annotate_error(
                &expression_pair,
                "a numeric value",
                format!("'{key}' is a numeric variable; it cannot be assigned a string"),
                state,
            ));
        }
        state.note_assignment(&key, written, element_line_no, element_column)?;
        state.string_table.insert(key.clone(), text);
        return Ok(Assigned::new(AssignmentTarget::Text, key, None));
    }

    // A served variable is written to the provider and not stored here.
    if let Some((name, indices)) = external_target(&variable_pair, state)? {
        let value = match expression_pair.as_rule() {
            Rule::expression => evaluate_expression(expression_pair, state)?,
            _ => {
                return Err(ParsingError::with_context(
                    element_line_no,
                    element_preview,
                    "external variable".to_string(),
                    format!("'{name}' is an external variable; only a plain expression can be assigned to it"),
                ))
            }
        };
        external_result(
            state.ext.write(&name, &indices, value),
            &name,
            element_line_no,
            element_preview,
        )?;
        return Ok(Assigned::new(
            AssignmentTarget::External,
            variable_pair.as_str().trim().to_uppercase(),
            Some(value),
        ));
    }

    // All axis values are now stored as LOCAL coordinates.
    // Translation is applied at output time, not storage time.
    let (key, local_value) = match (variable_pair.as_rule(), expression_pair.as_rule()) {
        (Rule::variable_single_char, Rule::value) => {
            // Uppercase: the rule matches case-insensitively (x100 == X100).
            let key = variable_pair.as_str().to_uppercase();
            let value = parse_value_literal(expression_pair.as_str()).ok_or(()).map_err(|_| {
                annotate_error(
                    &expression_pair,
                    "numeric literal",
                    format!("'{}' is not a valid number", expression_pair.as_str()),
                    state,
                )
            })?;
            (key, value)
        }
        (Rule::variable, Rule::axis_increment) => {
            let key = normalize_reserved_case(interpret_variable(variable_pair.clone(), state)?, state);
            reject_bare_axis_setting(&variable_pair, &key, state)?;
            let value = interpret_axis_increment(expression_pair, state, key.clone())?;
            (key, value)
        }
        (Rule::variable, Rule::expression) => {
            let key = normalize_reserved_case(interpret_variable(variable_pair.clone(), state)?, state);
            reject_bare_axis_setting(&variable_pair, &key, state)?;
            let value = evaluate_expression(expression_pair, state)?;
            (key, value)
        }
        (Rule::variable_array, Rule::expression) => {
            if let Some(name) = actual_position_sysvar_name(&variable_pair) {
                let (line_no, preview) = get_error_context(&variable_pair, state);
                return Err(ParsingError::with_context(
                    line_no,
                    preview,
                    "actual-position system variable".to_string(),
                    format!("{name} is a read-only actual position; it cannot be assigned"),
                ));
            }
            if let Some((setting, key)) = axis_setting_target(&variable_pair, state)? {
                // A modal per-axis setting, not a variable: it reaches only the output row.
                let programmed = evaluate_expression(expression_pair, state)?;
                let value = match setting.check_value(programmed) {
                    Ok(value) => value,
                    Err(expected) => {
                        return Err(ParsingError::ValueOutOfRange {
                            line_no: element_line_no,
                            preview: element_preview,
                            name: key,
                            value: programmed,
                            expected,
                        })
                    }
                };
                return Ok(Assigned::new(AssignmentTarget::AxisSetting(setting), key, Some(value)));
            }
            check_array_target_name(&variable_pair, state)?;
            let keys = interpret_variable_array(variable_pair, state)?;
            let value = evaluate_expression(expression_pair, state)?;
            (keys[keys.len() - 1].clone(), value)
        }
        _ => {
            return Err(ParsingError::UnexpectedRule {
                rule: expression_pair.as_rule(),
                context: "interpret_assignment".to_string(),
                line_no: expression_pair.line_col().0,
                preview: state.get_line(expression_pair.line_col().0).unwrap_or("").to_string(),
                message: format!(
                    "Unexpected rule in interpret_assignment: {:?}",
                    expression_pair.as_rule()
                ),
            })
        }
    };

    let target = if state.is_axis(&key) {
        state.update_axis(&key, local_value)?;
        AssignmentTarget::Axis
    } else if state.is_block_address(&key) {
        // Block addresses (e.g. spline PW/SD/PL) only appear in the output row;
        // they are neither axes nor user variables, so nothing is stored.
        AssignmentTarget::BlockAddress
    } else if state.string_table.contains_key(&key) {
        // Keep every name in exactly one type: a STRING variable must not
        // silently become numeric (a real control raises a type error).
        return Err(ParsingError::with_context(
            element_line_no,
            element_preview,
            "assignment".to_string(),
            format!("'{key}' is a STRING variable; it cannot be assigned a number"),
        ));
    } else {
        state.note_assignment(&key, written, element_line_no, element_column)?;
        state.symbol_table.insert(key.clone(), local_value);
        AssignmentTarget::Variable
    };

    Ok(Assigned::new(target, key, Some(local_value)))
}

/// Write a single character into a STRING variable: `STRING[<index>] = "<char>"`
/// (manual 4.1.4.8 "Reading and writing of individual characters"). The index
/// is 0-based; the right-hand side is one character (type CHAR). Returns the
/// base variable name as a text target, mirroring the whole-string assignment path.
fn interpret_string_char_write(
    variable_pair: Pair<Rule>,
    text: String,
    state: &mut State,
) -> Result<Assigned, ParsingError> {
    // variable_array = { (nc_variable | identifier) ~ "[" ~ indices ~ "]" }
    let (line_no, preview) = get_error_context(&variable_pair, state);
    let mut inner = variable_pair.into_inner();
    let name_pair = inner.next().expect("variable_array always has a name");

    // Single-character access is only allowed for user-defined variables, not
    // system variables (manual 4.1.4.8; a real control raises alarm 12620).
    if name_pair.as_rule() == Rule::nc_variable {
        return Err(ParsingError::with_context(
            line_no,
            preview,
            "single-character string write".to_string(),
            format!(
                "'{}' is a system variable; single-character write is only allowed for user-defined variables",
                name_pair.as_str().to_uppercase()
            ),
        ));
    }
    let key = normalize_reserved_case(interpret_identifier(name_pair)?, state);

    // The target must be a declared STRING variable; a numeric array element
    // cannot take a string (keep every name in exactly one type).
    if !state.string_table.contains_key(&key) {
        return Err(ParsingError::with_context(
            line_no,
            preview,
            "single-character string write".to_string(),
            format!(
                "'{key}' is not a STRING variable; only strings support single-character (STRING[i] = \"c\") writes"
            ),
        ));
    }

    // A string is one-dimensional: exactly one index (interpret_indices already
    // guarantees each index is a non-negative integer).
    let indices_pair = inner.next().expect("variable_array always has indices");
    let indices = interpret_indices(indices_pair, state)?;
    let index = match indices.as_slice() {
        [i] => *i as usize,
        _ => {
            return Err(ParsingError::with_context(
                line_no,
                preview,
                "single-character string write".to_string(),
                format!("single-character write into '{key}' requires exactly one index"),
            ))
        }
    };

    // The right-hand side is one character (type CHAR).
    let mut rhs_chars = text.chars();
    let (new_char, extra) = (rhs_chars.next(), rhs_chars.next());
    let new_char = match (new_char, extra) {
        (Some(c), None) => c,
        _ => {
            return Err(ParsingError::with_context(
                line_no,
                preview,
                "single-character string write".to_string(),
                format!(
                    "single-character write into '{key}' expects exactly one character on the right-hand side, got \"{text}\""
                ),
            ))
        }
    };

    // Replace the character in place. Index range is 0..(current length - 1).
    let current = state.string_table.get_mut(&key).expect("checked above");
    let mut chars: Vec<char> = current.chars().collect();
    if index >= chars.len() {
        return Err(ParsingError::with_context(
            line_no,
            preview,
            "single-character string write".to_string(),
            format!(
                "index {index} is out of range for '{key}' (length {}); valid range is 0..{}",
                chars.len(),
                chars.len().saturating_sub(1)
            ),
        ));
    }
    chars[index] = new_char;
    *current = chars.into_iter().collect();

    Ok(Assigned::new(AssignmentTarget::Text, key, None))
}

// ---------------------------------------------------------------------------
// String-valued expressions (manual 4.1.4 "String operations")
//
// The numeric evaluator stays f64-only; string handling is a parallel path that
// meets the numeric one at two seams: string-returning functions (SPRINT,
// SUBSTR) evaluate here, and number-returning string functions (INDEX, RINDEX,
// MINDEX, MATCH, NUMBER, STRLEN, ISNUMBER) are dispatched from
// `evaluate_arithmetic_function` through `evaluate_string_query_function`.
// ---------------------------------------------------------------------------

/// A `string_expression` is one operand with zero or more `<<` links, parsed
/// once. Without a link, hand back the operand itself (the expression or
/// quoted string) so callers see the usual tokens. The prefix form `<< X`
/// keeps its chain: its operand starts after the chain does.
fn unwrap_lone_operand(pair: Pair<Rule>) -> Pair<Rule> {
    if pair.as_rule() != Rule::string_expression {
        return pair;
    }
    let mut operands = pair.clone().into_inner();
    match (operands.next(), operands.next()) {
        (Some(operand), None) if operand.as_span().start() == pair.as_span().start() => {
            operand.into_inner().next().expect("concat_operand has one child")
        }
        _ => pair,
    }
}

/// True when a `Rule::expression` right-hand side actually yields a string: a
/// bare STRING-variable read, or a string-returning function (SPRINT/SUBSTR).
/// Anything with an operator, or the number-returning string functions, is
/// false - those stay on the numeric path.
fn expression_is_string(expression: &Pair<Rule>, state: &State) -> bool {
    let mut inner = expression.clone().into_inner();
    // More than one child means an operator is present => numeric.
    let (Some(first), None) = (inner.next(), inner.next()) else {
        return false;
    };
    if first.as_rule() != Rule::primary {
        return false;
    }
    let Some(prim) = first.into_inner().next() else {
        return false;
    };
    // Parenthesized operands recurse: the nested expression's own operator
    // count decides string-ness, e.g. `(DT)` or `(SPRINT(...))`.
    primary_is_string(&prim, state)
}

/// Evaluate a string-valued construct to its text: a quoted literal, a `<<`
/// concatenation, a string function, a STRING variable, or a number (which the
/// `<<` operator converts to text).
fn evaluate_string(pair: Pair<Rule>, state: &mut State) -> Result<String, ParsingError> {
    match pair.as_rule() {
        // "..." (string_value wraps an optional inner `string`; "" is empty).
        Rule::string_value => Ok(pair
            .into_inner()
            .next()
            .map(|s| s.as_str().to_string())
            .unwrap_or_default()),
        // Bare literal token, as it appears among function arguments (the
        // `quoted_string` rule is silent, so its inner `string` surfaces here).
        Rule::string => Ok(pair.as_str().to_string()),
        // << chain: concatenate every operand's text.
        Rule::string_expression => {
            let mut out = String::new();
            for operand in pair.into_inner() {
                out.push_str(&evaluate_string(operand, state)?);
            }
            Ok(out)
        }
        Rule::concat_operand => evaluate_string(pair.into_inner().next().expect("concat_operand has one child"), state),
        Rule::arith_fun => evaluate_string_function(pair, state),
        Rule::expression => {
            if expression_is_string(&pair, state) {
                let prim = pair
                    .into_inner()
                    .next()
                    .and_then(|p| p.into_inner().next())
                    .expect("string expression has a primary operand");
                match prim.as_rule() {
                    Rule::variable => {
                        let key = normalize_reserved_case(interpret_variable(prim, state)?, state);
                        state.note_read(&key);
                        Ok(state.string_table.get(&key).cloned().unwrap_or_default())
                    }
                    Rule::arith_fun => evaluate_string_function(prim, state),
                    Rule::string_value => evaluate_string(prim, state),
                    // Parenthesized: recurse into the wrapped expression (mirrors
                    // the recursive case in expression_is_string above).
                    Rule::expression => evaluate_string(prim, state),
                    _ => unreachable!(
                        "expression_is_string guarantees a string variable, function, or parenthesized expression"
                    ),
                }
            } else {
                // A number joined by << (manual 4.1.4.1): plain integer, or a
                // real with up to 10 decimals, trailing zeros trimmed.
                Ok(format_nc_concat_number(evaluate_expression(pair, state)?))
            }
        }
        other => {
            let (line_no, preview) = get_error_context(&pair, state);
            Err(ParsingError::UnexpectedRule {
                rule: other,
                context: "evaluate_string".to_string(),
                line_no,
                preview,
                message: format!("cannot evaluate {other:?} as a string"),
            })
        }
    }
}

/// Render a number as text for the `<<` operator (manual 4.1.4.1): integers in
/// plain form, reals with up to 10 decimal places and trailing zeros trimmed.
/// (This differs from SPRINT `%F`, which forces exactly six decimals.)
fn format_nc_concat_number(n: f64) -> String {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.007_199_254_740_992e15 {
        format!("{}", n as i64)
    } else {
        let s = format!("{n:.10}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Parse the lexeme of a `value` literal. Rust's float parser wants `E` where
/// SINUMERIK writes `EX`; the plain form is tried first to keep it cheap.
fn parse_value_literal(lexeme: &str) -> Option<f64> {
    lexeme
        .parse::<f64>()
        .ok()
        .or_else(|| lexeme.to_ascii_uppercase().replacen("EX", "E", 1).parse::<f64>().ok())
}

/// Parse a string as a number the way NUMBER/ISNUMBER do. SINUMERIK writes the
/// exponent with the marker `EX` (manual 4.1.4.2, e.g. `1234.9876EX-7`); Rust's
/// float parser wants `E`.
fn parse_nc_number(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    t.to_uppercase().replace("EX", "E").parse::<f64>().ok()
}

/// String-returning functions (manual 4.1.4): SPRINT and SUBSTR.
fn evaluate_string_function(arith_fun: Pair<Rule>, state: &mut State) -> Result<String, ParsingError> {
    let (line_no, preview) = get_error_context(&arith_fun, state);
    let mut pairs = arith_fun.into_inner();
    let name = pairs.next().map(|n| n.as_str().to_uppercase()).unwrap_or_default();
    let raw_args: Vec<Pair<Rule>> = pairs
        .next()
        .map(|a| a.into_inner().map(unwrap_lone_operand).collect())
        .unwrap_or_default();
    match name.as_str() {
        "SPRINT" => evaluate_sprint(&raw_args, state, line_no, &preview),
        "SUBSTR" => evaluate_substr(&raw_args, state, line_no, &preview),
        other => Err(ParsingError::with_context(
            line_no,
            preview,
            "string function".to_string(),
            format!("'{other}' is not a string-valued function"),
        )),
    }
}

/// Number-returning string functions dispatched from the numeric evaluator:
/// INDEX, RINDEX, MINDEX, MATCH, NUMBER, STRLEN, ISNUMBER (manual 4.1.4). All
/// string indices are 0-based; the search family returns -1 when the
/// character or string is not found.
fn evaluate_string_query_function(
    name: &str,
    raw_args: &[Pair<Rule>],
    state: &mut State,
    line_no: usize,
    preview: &str,
) -> Result<f64, ParsingError> {
    let arity = |expected: usize| ParsingError::InvalidFunctionArity {
        line_no,
        preview: preview.to_string(),
        name: name.to_string(),
        expected,
        actual: raw_args.len(),
    };
    match name {
        "INDEX" | "RINDEX" => {
            if raw_args.len() != 2 {
                return Err(arity(2));
            }
            let haystack = evaluate_string(raw_args[0].clone(), state)?;
            let needle = evaluate_string(raw_args[1].clone(), state)?;
            let Some(target) = needle.chars().next() else {
                return Err(ParsingError::with_context(
                    line_no,
                    preview.to_string(),
                    name.to_string(),
                    format!("{name} needs a non-empty search character"),
                ));
            };
            let chars: Vec<char> = haystack.chars().collect();
            let pos = if name == "INDEX" {
                chars.iter().position(|&c| c == target)
            } else {
                chars.iter().rposition(|&c| c == target)
            };
            Ok(pos.map(|p| p as f64).unwrap_or(-1.0))
        }
        // MINDEX(<string>, <list>): position of the first character of <string>
        // that occurs in <list> (manual 4.1.4.6). The list is taken character by
        // character; its example list "M,N,O,P" therefore includes the commas.
        "MINDEX" => {
            if raw_args.len() != 2 {
                return Err(arity(2));
            }
            let haystack = evaluate_string(raw_args[0].clone(), state)?;
            let list: Vec<char> = evaluate_string(raw_args[1].clone(), state)?.chars().collect();
            let pos = haystack.chars().position(|c| list.contains(&c));
            Ok(pos.map(|p| p as f64).unwrap_or(-1.0))
        }
        // MATCH(<string>, <search>): position of the first occurrence of
        // <search> as a substring (manual 4.1.4.6). An empty search string
        // occurs at position 0, as with C's strstr.
        "MATCH" => {
            if raw_args.len() != 2 {
                return Err(arity(2));
            }
            let haystack: Vec<char> = evaluate_string(raw_args[0].clone(), state)?.chars().collect();
            let needle: Vec<char> = evaluate_string(raw_args[1].clone(), state)?.chars().collect();
            let pos = if needle.is_empty() {
                Some(0)
            } else {
                haystack
                    .windows(needle.len())
                    .position(|window| window == needle.as_slice())
            };
            Ok(pos.map(|p| p as f64).unwrap_or(-1.0))
        }
        "NUMBER" => {
            if raw_args.len() != 1 {
                return Err(arity(1));
            }
            let s = evaluate_string(raw_args[0].clone(), state)?;
            parse_nc_number(&s).ok_or_else(|| {
                ParsingError::with_context(
                    line_no,
                    preview.to_string(),
                    "NUMBER".to_string(),
                    format!("NUMBER(\"{s}\"): the string is not a valid number"),
                )
            })
        }
        "STRLEN" => {
            if raw_args.len() != 1 {
                return Err(arity(1));
            }
            let s = evaluate_string(raw_args[0].clone(), state)?;
            // The internal 0 character terminates a string (manual 4.1.4).
            Ok(s.chars().take_while(|&c| c != '\0').count() as f64)
        }
        "ISNUMBER" => {
            if raw_args.len() != 1 {
                return Err(arity(1));
            }
            let s = evaluate_string(raw_args[0].clone(), state)?;
            Ok(parse_nc_number(&s).is_some() as u8 as f64)
        }
        _ => unreachable!("caller restricts the name set"),
    }
}

/// SUBSTR(<string>, <index>[, <length>]) (manual 4.1.4.7). The index is 0-based;
/// a start past the end yields an empty string, and an over-long length is
/// clamped to the end of the string.
fn evaluate_substr(
    raw_args: &[Pair<Rule>],
    state: &mut State,
    line_no: usize,
    preview: &str,
) -> Result<String, ParsingError> {
    if raw_args.len() != 2 && raw_args.len() != 3 {
        return Err(ParsingError::InvalidFunctionArity {
            line_no,
            preview: preview.to_string(),
            name: "SUBSTR".to_string(),
            expected: 2,
            actual: raw_args.len(),
        });
    }
    let chars: Vec<char> = evaluate_string(raw_args[0].clone(), state)?.chars().collect();
    let start = eval_index_arg(&raw_args[1], state, line_no, preview)?.min(chars.len());
    let end = match raw_args.get(2) {
        Some(len_arg) => (start + eval_index_arg(len_arg, state, line_no, preview)?).min(chars.len()),
        None => chars.len(),
    };
    Ok(chars[start..end].iter().collect())
}

/// SPRINT(<format>, <value>...) (manual 4.1.4.9): a printf-style formatter. Each
/// `%` consumes the next value; `%%` is a literal percent. Field width pads with
/// spaces (right-justified); there are no flags.
fn evaluate_sprint(
    raw_args: &[Pair<Rule>],
    state: &mut State,
    line_no: usize,
    preview: &str,
) -> Result<String, ParsingError> {
    let Some((fmt_arg, value_args)) = raw_args.split_first() else {
        return Err(sprint_err(line_no, preview, "SPRINT needs a format string".to_string()));
    };
    let fmt = evaluate_string(fmt_arg.clone(), state)?;
    let mut values = value_args.iter();
    let mut out = String::new();
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        if chars.peek() == Some(&'%') {
            chars.next();
            out.push('%');
            continue;
        }
        // "[width][.precision]" - digits and an optional dot; no flags.
        let mut spec = String::new();
        while let Some(&pc) = chars.peek() {
            if pc.is_ascii_digit() || pc == '.' {
                spec.push(pc);
                chars.next();
            } else {
                break;
            }
        }
        let conv = chars
            .next()
            .ok_or_else(|| sprint_err(line_no, preview, "dangling '%' at end of SPRINT format".to_string()))?;
        let arg = values.next().ok_or_else(|| {
            sprint_err(
                line_no,
                preview,
                "SPRINT format has more conversions than arguments".to_string(),
            )
        })?;
        format_sprint_spec(&mut out, &spec, conv, arg, state, line_no, preview)?;
    }
    Ok(out)
}

fn sprint_err(line_no: usize, preview: &str, message: String) -> ParsingError {
    ParsingError::with_context(line_no, preview.to_string(), "SPRINT".to_string(), message)
}

/// Format one SPRINT conversion. `spec` is the "[width][.precision]" text
/// between `%` and the (case-insensitive) conversion letter.
fn format_sprint_spec(
    out: &mut String,
    spec: &str,
    conv: char,
    arg: &Pair<Rule>,
    state: &mut State,
    line_no: usize,
    preview: &str,
) -> Result<(), ParsingError> {
    let (width_str, prec_str) = match spec.split_once('.') {
        Some((w, p)) => (w, Some(p)),
        None => (spec, None),
    };
    let width: usize = if width_str.is_empty() {
        0
    } else {
        width_str
            .parse()
            .map_err(|_| sprint_err(line_no, preview, format!("invalid SPRINT field width '{width_str}'")))?
    };
    let prec: Option<usize> = match prec_str {
        Some(p) => Some(
            p.parse()
                .map_err(|_| sprint_err(line_no, preview, format!("invalid SPRINT precision '{p}'")))?,
        ),
        None => None,
    };

    let body = match conv.to_ascii_uppercase() {
        'D' => format!("{}", eval_number_arg(arg, state, line_no, preview)?.round() as i64),
        'F' => format!(
            "{:.*}",
            prec.unwrap_or(6),
            eval_number_arg(arg, state, line_no, preview)?
        ),
        'X' => format!("{:X}", eval_number_arg(arg, state, line_no, preview)?.round() as i64),
        'S' => {
            let s = evaluate_string(arg.clone(), state)?;
            match prec {
                Some(p) => s.chars().take(p).collect(),
                None => s,
            }
        }
        'B' => {
            let truthy = if arg_is_string(arg, state) {
                !evaluate_string(arg.clone(), state)?.is_empty()
            } else {
                eval_number_arg(arg, state, line_no, preview)? != 0.0
            };
            (if truthy { "TRUE" } else { "FALSE" }).to_string()
        }
        'C' => {
            if arg_is_string(arg, state) {
                evaluate_string(arg.clone(), state)?
                    .chars()
                    .next()
                    .map(String::from)
                    .unwrap_or_default()
            } else {
                let code = eval_number_arg(arg, state, line_no, preview)?.round();
                if !(0.0..=255.0).contains(&code) {
                    return Err(sprint_err(
                        line_no,
                        preview,
                        format!("%c character code {code} is outside 0..255"),
                    ));
                }
                ((code as u8) as char).to_string()
            }
        }
        other => {
            return Err(sprint_err(
                line_no,
                preview,
                format!("SPRINT conversion '%{other}' is not supported (supported: %d %f %s %x %b %c)"),
            ))
        }
    };

    // Field width: pad with spaces so the value is right-justified (manual
    // 4.1.4.9: missing positions "are filled with spaces").
    let len = body.chars().count();
    if len < width {
        out.extend(std::iter::repeat_n(' ', width - len));
    }
    out.push_str(&body);
    Ok(())
}

/// True when a function argument evaluates to a string rather than a number.
fn arg_is_string(arg: &Pair<Rule>, state: &State) -> bool {
    match arg.as_rule() {
        Rule::string | Rule::string_value | Rule::string_expression => true,
        Rule::expression => expression_is_string(arg, state),
        _ => false,
    }
}

/// Evaluate a function argument that must be numeric; a quoted-string argument
/// is a loud type error rather than a silent 0.
fn eval_number_arg(arg: &Pair<Rule>, state: &mut State, line_no: usize, preview: &str) -> Result<f64, ParsingError> {
    if matches!(
        arg.as_rule(),
        Rule::string | Rule::string_value | Rule::string_expression
    ) {
        return Err(ParsingError::with_context(
            line_no,
            preview.to_string(),
            "function argument".to_string(),
            format!("expected a number but got the string {}", arg.as_str()),
        ));
    }
    evaluate_expression(arg.clone(), state)
}

/// Evaluate a 0-based, non-negative integer index argument (for SUBSTR).
fn eval_index_arg(arg: &Pair<Rule>, state: &mut State, line_no: usize, preview: &str) -> Result<usize, ParsingError> {
    let n = eval_number_arg(arg, state, line_no, preview)?;
    if n < 0.0 || n.fract() != 0.0 {
        return Err(ParsingError::with_context(
            line_no,
            preview.to_string(),
            "string index".to_string(),
            format!("expected a non-negative integer index, got {n}"),
        ));
    }
    Ok(n as usize)
}

fn interpret_axis_increment(pair: Pair<Rule>, state: &mut State, key: String) -> Result<f64, ParsingError> {
    // axis_increment = { "IC" ~ "(" ~ expression ~ ")" }
    // Returns the new LOCAL coordinate. Since axes now store local coordinates,
    // we simply add the increment to the current local value.
    // Note: when the frame changed since the previous move, the machine-space
    // delta is increment + frame change. This matches the control's factory
    // default SD42440 $SC_FRAME_OFFSET_INCR_PROG = TRUE ("changes to work
    // offsets are traversed after a frame change"); machines configured with
    // FALSE traverse the pure increment instead, which is not modeled here.
    let pair_clone = pair.clone();
    let inner_pair = pair
        .into_inner()
        .next()
        .expect("Expected an expression inside axis_increment, found none");
    if inner_pair.as_rule() != Rule::expression {
        return Err(ParsingError::UnexpectedRule {
            rule: inner_pair.as_rule(),
            context: "interpret_axis_increment::axis_increment".to_string(),
            line_no: pair_clone.line_col().0,
            preview: state.get_line(pair_clone.line_col().0).unwrap_or("").to_string(),
            message: format!(
                "Unexpected rule in interpret_axis_increment: {:?}",
                inner_pair.as_rule()
            ),
        });
    }
    let increment = evaluate_expression(inner_pair, state)?;
    match state.get_axis_local(&key) {
        Some(local_coord) => {
            // Add increment to current local coordinate
            Ok(local_coord + increment)
        }
        None => {
            crate::state::emit_warning(format_args!(
                "Warning: axis '{}' is incremented with IC() before any absolute position was set; assuming it starts at 0 (a real control would start from the actual axis position).",
                key
            ));
            // The flattener ramps the axis from the same assumed start.
            if matches!(state.resolve_output_key(&key), Some((ColKind::Axis, _))) {
                let start = state.get_translation(&key);
                state.assumed_starts.push((key.clone(), start));
            }
            Ok(increment)
        }
    }
}
/// Returns each target key with the value assigned to it, or `None` for
/// keys a gap in the value array left untouched.
fn interpret_assignment_multi(
    element: Pair<Rule>,
    state: &mut State,
) -> Result<Vec<(String, Option<f64>)>, ParsingError> {
    // assignment_multi =  { variable_array ~ "=" ~ (value_array | value_repeating) }
    let mut inner_pairs = element.into_inner();
    let variable_pair = inner_pairs
        .next()
        .ok_or(ParsingError::InvalidElementCount { expected: 2, actual: 0 })?;
    let keys = declared_array_keys(variable_pair, state)?;
    let value_pair = inner_pairs
        .next()
        .ok_or(ParsingError::InvalidElementCount { expected: 2, actual: 1 })?;

    let values = interpret_value_array(value_pair, state)?;
    if values.len() > keys.len() {
        return Err(ParsingError::InvalidElementCount {
            expected: keys.len(),
            actual: values.len(),
        });
    }
    Ok(keys
        .into_iter()
        .enumerate()
        .map(|(i, key)| {
            let value = values.get(i).copied().flatten();
            if let Some(value) = value {
                state.symbol_table.insert(key.clone(), value);
            }
            (key, value)
        })
        .collect())
}
/// The element keys a definition `NAME[n, m]` declares: indices 0..n-1.
fn declared_array_keys(declaration: Pair<Rule>, state: &mut State) -> Result<Vec<String>, ParsingError> {
    let sizes: Vec<String> = declaration
        .clone()
        .into_inner()
        .nth(1)
        .map(|indices| interpret_indices(indices, state))
        .transpose()?
        .unwrap_or_default()
        .iter()
        .map(|size| (*size as i64).to_string())
        .collect();
    // interpret_variable_array lists every element up to and including the index.
    let mut keys = interpret_variable_array(declaration, state)?;
    keys.retain(|key| {
        let inner = key.rsplit('[').next().unwrap_or("").trim_end_matches(']');
        inner.split(',').zip(&sizes).all(|(index, size)| index != size)
    });
    Ok(keys)
}

/// `NAME[n] = SET(v, ...)` or `REP(v[, count])` as a statement: the values go
/// to consecutive elements starting at the indexed one, last index fastest
/// (manual 4.1.1.9). Unlike a DEF initializer the index is a start position.
fn interpret_array_write(element: Pair<Rule>, output: &mut Output, state: &mut State) -> Result<(), ParsingError> {
    let (line_no, preview) = get_error_context(&element, state);
    let error =
        |message: String| ParsingError::with_context(line_no, preview.clone(), "array assignment".to_string(), message);
    let mut parts = element.into_inner();
    let target = parts.next().expect("assignment_multi has a target");
    if let Some(setting) = axis_setting_word(&target, state)? {
        // Not an array: SET or REP would store the values as variables and drop the setting.
        let command = setting.spec().command;
        return Err(ParsingError::UnsupportedStatement {
            line_no,
            preview,
            statement: format!("SET or REP on {command}"),
            hint: format!("{command} takes one value per axis: {command}[<axis>]=<value>."),
        });
    }
    check_array_target_name(&target, state)?;
    let mut target = target.into_inner();
    let name = interpret_identifier(target.next().expect("variable_array has a name"))?;
    let indices = interpret_indices(target.next().expect("variable_array has indices"), state)?;
    let mut position: Vec<usize> = indices.iter().map(|i| *i as usize).collect();
    let values_pair = parts.next().expect("assignment_multi has values");
    let repeating = values_pair.as_rule() == Rule::value_repeating;
    let mut values = interpret_value_array(values_pair, state)?;

    // Sizes are not stored; the defined elements give them where needed.
    let sizes = |state: &State| -> Option<Vec<usize>> {
        let prefix = format!("{name}[");
        let mut sizes = vec![0usize; position.len()];
        for key in state.symbol_table.keys().filter(|k| k.starts_with(&prefix)) {
            let inner = key[prefix.len()..].trim_end_matches(']');
            let element: Vec<usize> = inner.split(',').filter_map(|i| i.parse().ok()).collect();
            if element.len() != sizes.len() {
                return None;
            }
            for (size, index) in sizes.iter_mut().zip(element) {
                *size = (*size).max(index + 1);
            }
        }
        sizes.iter().all(|s| *s > 0).then_some(sizes)
    };
    let external = state.ext.has_external() && state.ext.is_external(&name.to_uppercase());
    let needs_sizes = position.len() > 1 || (repeating && values.len() == 1);
    let sizes = match sizes(state) {
        Some(sizes) => Some(sizes),
        // The provider holds a served array; its size is not known here.
        None if external && !needs_sizes => None,
        None => return Err(error(format!("'{name}' is not a defined array of this dimension"))),
    };
    if repeating {
        let value = values[0];
        let count = match (values.get(1).copied().flatten(), &sizes) {
            (Some(count), _) if count >= 0.0 && count.fract() == 0.0 => count as usize,
            (Some(count), _) => return Err(error(format!("REP count {count} is not a whole number"))),
            // Without a count REP fills to the end of the array.
            (None, Some(sizes)) => {
                let total: usize = sizes.iter().product();
                let offset = position.iter().zip(sizes).fold(0, |acc, (p, s)| acc * s + p);
                total.saturating_sub(offset)
            }
            (None, None) => unreachable!("sizes are resolved for REP without a count"),
        };
        values = vec![value; count];
    }

    for value in values {
        if let Some(sizes) = &sizes {
            if position.iter().zip(sizes).any(|(p, s)| p >= s) {
                return Err(error(format!(
                    "more values than '{name}' has elements from the given index"
                )));
            }
        }
        if let Some(value) = value {
            if external {
                let indices: Vec<_> = position
                    .iter()
                    .map(|i| crate::subprogram::ExternalIndex::Int(*i as i64))
                    .collect();
                let name = name.to_uppercase();
                external_result(state.ext.write(&name, &indices, value), &name, line_no, preview.clone())?;
            } else {
                let joined: Vec<String> = position.iter().map(|i| i.to_string()).collect();
                let key = format!("{name}[{}]", joined.join(","));
                output.record_variable_change(&key, value);
                state.symbol_table.insert(key, value);
            }
        }
        // Advance, last index fastest.
        for axis in (0..position.len()).rev() {
            position[axis] += 1;
            match &sizes {
                Some(sizes) if axis > 0 && position[axis] >= sizes[axis] => position[axis] = 0,
                _ => break,
            }
        }
    }
    Ok(())
}
fn interpret_value_array(pair: Pair<Rule>, state: &mut State) -> Result<Vec<Option<f64>>, ParsingError> {
    let mut values = Vec::new();
    for inner in pair.into_inner() {
        match inner.as_rule() {
            Rule::expression => {
                let value = evaluate_expression(inner, state)?;
                values.push(Some(value));
            }
            Rule::value_none => {
                values.push(None);
            }
            _ => {
                return Err(ParsingError::UnexpectedRule {
                    rule: inner.as_rule(),
                    context: "interpret_value_array".to_string(),
                    line_no: inner.line_col().0,
                    preview: state.get_line(inner.line_col().0).unwrap_or("").to_string(),
                    message: format!("Unexpected rule in interpret_value_array: {:?}", inner.as_rule()),
                })
            }
        }
    }

    Ok(values)
}
fn interpret_variable(pair: Pair<Rule>, state: &State) -> Result<String, ParsingError> {
    let inner = pair.clone().into_inner().next().ok_or_else(|| {
        annotate_error(
            &pair,
            "variable parsing",
            "Expected inner pair, found none".to_string(),
            state,
        )
    })?;
    match inner.as_rule() {
        // A plain user variable, or a `$`-prefixed system variable such as
        // `$AC_TIMER`. There is no system-variable model, so system variables
        // are keyed and stored like ordinary variables by their full name.
        // Uppercased: the language is case-insensitive (manual 3.3.2), so
        // `lAYER_HEIGHT` and `LAYER_HEIGHT` are the same variable.
        Rule::identifier | Rule::nc_variable => Ok(inner.as_str().to_uppercase()),
        _ => Err(annotate_error(
            &pair,
            "variable parsing",
            format!("Expected identifier, found '{:?}'", inner.as_rule()),
            state,
        )),
    }
}
fn interpret_variable_array(inner: Pair<Rule>, state: &mut State) -> Result<Vec<String>, ParsingError> {
    // variable_array = { (nc_variable | identifier) ~ "[" ~ indices ~ "]" }
    let mut inner_pairs = inner.into_inner();
    let identifier = interpret_identifier(inner_pairs.next().expect("Expected an identifier"))?;
    let indices_pair = inner_pairs.next().expect("Expected indices");
    let indices = interpret_indices(indices_pair, state)?;

    // Generate each variable name in the array based on the indices length
    let mut variable_names = Vec::new();
    match indices.len() {
        1 => {
            for i in 0..(indices[0] as i32 + 1) {
                variable_names.push(format!("{}[{}]", identifier, i));
            }
        }
        2 => {
            for i in 0..(indices[0] as i32 + 1) {
                for j in 0..(indices[1] as i32 + 1) {
                    variable_names.push(format!("{}[{},{}]", identifier, i, j));
                }
            }
        }
        3 => {
            for i in 0..(indices[0] as i32 + 1) {
                for j in 0..(indices[1] as i32 + 1) {
                    for k in 0..(indices[2] as i32 + 1) {
                        variable_names.push(format!("{}[{},{},{}]", identifier, i, j, k));
                    }
                }
            }
        }
        _ => {
            return Err(ParsingError::ParseError {
                message: "Invalid number of indices for variable array".to_string(),
            })
        }
    }
    Ok(variable_names)
}
/// Read of `$AA_IW[<axis>]` / `$AA_IM[<axis>]`: the actual work / machine
/// position of an axis, served from the interpreted axis state (work = the
/// local coordinate, machine = local + active translation). Real programs
/// use this to loop until a height is reached (`UNTIL $AA_IW[Z] > ...`);
/// without it the read came back as an undefined user variable stuck at 0.0
/// and such loops never terminated. Returns `Ok(None)` when the variable is
/// not one of these two or the index is not a plain axis name - those fall
/// through to the generic variable-array path.
/// The uppercased name if `pair` is a `variable_array` whose base is the
/// `$AA_IW` / `$AA_IM` system variable (whatever the index): structural
/// check on the parse tree, so it is immune to whitespace and case in the
/// source (`\$aa_iw [ Z ]`).
fn actual_position_sysvar_name(pair: &Pair<Rule>) -> Option<String> {
    let name_pair = pair.clone().into_inner().next()?;
    if name_pair.as_rule() != Rule::nc_variable {
        return None;
    }
    let name = name_pair.as_str().to_uppercase();
    (name == "$AA_IW" || name == "$AA_IM").then_some(name)
}

fn read_actual_position_sysvar(pair: &Pair<Rule>, state: &mut State) -> Result<Option<f64>, ParsingError> {
    let Some(name) = actual_position_sysvar_name(pair) else {
        return Ok(None);
    };
    let mut inner = pair.clone().into_inner();
    let (Some(_name_pair), Some(indices_pair)) = (inner.next(), inner.next()) else {
        return Ok(None);
    };
    let index_exprs: Vec<Pair<Rule>> = indices_pair.into_inner().collect();
    let [index_expr] = index_exprs.as_slice() else {
        return Ok(None);
    };
    let axis = index_expr.as_str().trim().to_uppercase();
    if !state.is_axis(&axis) {
        return Ok(None);
    }
    let value = if name == "$AA_IW" {
        state.get_axis_local(&axis)
    } else {
        state.get_axis_machine(&axis)
    };
    match value {
        Some(v) => Ok(Some(v)),
        None => {
            // The axis has no interpreted position yet. A real control always
            // has an actual value; we do not, so this is machine-state-
            // dependent logic the interpretation cannot answer.
            let (line_no, preview) = get_error_context(pair, state);
            if state.allow_undefined_variables {
                crate::state::emit_warning(format_args!(
                    "Warning [line {}]: {}[{}] read before axis {} was positioned; returning 0.0",
                    line_no, name, axis, axis
                ));
                Ok(Some(0.0))
            } else {
                Err(ParsingError::with_context(
                    line_no,
                    preview,
                    "actual-position system variable".to_string(),
                    format!(
                        "{name}[{axis}] is read before axis {axis} has a position; set a start position (e.g. in start['axes']) or pass allow_undefined_variables"
                    ),
                ))
            }
        }
    }
}

fn interpret_indices(pair: Pair<Rule>, state: &mut State) -> Result<Vec<f64>, ParsingError> {
    let mut indices = Vec::new();
    // Get error context before consuming pair
    let (pair_line_no, pair_preview) = get_error_context(&pair, state);

    for inner in pair.into_inner() {
        match inner.as_rule() {
            Rule::expression => {
                // Try to resolve axis identifier to index if possible
                let expr_str = inner.as_str().trim().to_string();

                if state.is_axis(&expr_str) {
                    let (line_no, preview) = get_error_context(&inner, state);
                    let index = state.get_axis_index(&expr_str, line_no, &preview)?;
                    indices.push(index as f64);
                } else {
                    let value = evaluate_expression(inner, state)?;
                    // Validate the index value
                    if value < 0.0 || value.fract() != 0.0 {
                        return Err(ParsingError::InvalidAxisIndex {
                            line_no: pair_line_no,
                            preview: pair_preview,
                            axis: expr_str,
                            index: value as usize,
                        });
                    }
                    indices.push(value);
                }
            }
            _ => {
                let (line_no, preview) = get_error_context(&inner, state);
                return Err(ParsingError::UnexpectedRule {
                    rule: inner.as_rule(),
                    context: "array index expression".to_string(),
                    line_no,
                    preview,
                    message: "Expected a valid array index expression".to_string(),
                });
            }
        }
    }
    Ok(indices)
}
fn interpret_identifier(pair: Pair<Rule>) -> Result<String, ParsingError> {
    let line_no = pair.line_col().0;
    let preview = pair.as_str().to_string();

    // Accept both plain identifiers and `$`-prefixed system variables (e.g.
    // `$AC_TIMER[1]`); the latter are stored by their full name like ordinary
    // variables, since there is no dedicated system-variable model.
    if pair.as_rule() == Rule::identifier || pair.as_rule() == Rule::nc_variable {
        // Uppercased: identifiers are case-insensitive (manual 3.3.2).
        Ok(pair.as_str().to_uppercase())
    } else {
        Err(ParsingError::ParsingContext {
            line_no,
            column: None,
            preview,
            context: "identifier parsing".to_string(),
            message: format!("Found '{:?}' but expected an identifier", pair.as_rule()),
        })
    }
}
/// The declared variable name on the left of a DEF initializer (`DEF <type>
/// <name> = <value>`), for the reserved-name collision check. Returns `None`
/// when the left-hand side has an unexpected shape - the downstream
/// interpreter then surfaces any real problem.
fn definition_target_name(assignment: &Pair<Rule>, state: &State) -> Option<String> {
    let lhs = assignment.clone().into_inner().next()?;
    let name = match lhs.as_rule() {
        Rule::variable_single_char => lhs.as_str().to_uppercase(),
        Rule::variable => interpret_variable(lhs, state).ok()?,
        Rule::variable_array => interpret_identifier(lhs.into_inner().next()?).ok()?,
        _ => return None,
    };
    Some(normalize_reserved_case(name, state))
}
/// Why a block address cannot be declared, for `ReservedNameUsedAsVariable`.
const BLOCK_ADDRESS_REASON: &str = "is a reserved block address (spline PW/SD/PL)";

fn interpret_definition(element: Pair<Rule>, output: &mut Output, state: &mut State) -> Result<(), ParsingError> {
    let pairs = element.into_inner();
    // Whether this DEF declares STRING[n] variables (the data_type pair
    // precedes the declared names in the grammar).
    let mut is_string = false;
    let mut declared = crate::state::VarType::Real;
    for pair in pairs {
        // A setting command is no variable name, in any shape of declaration.
        if let Some(base) = declared_base(&pair, state) {
            if let Some(setting) = AxisSetting::reserving(&base) {
                let (line_no, preview) = get_error_context(&pair, state);
                return Err(ParsingError::ReservedNameUsedAsVariable {
                    name: base.to_uppercase(),
                    reason: format!("names the per-axis setting {}", setting.spec().command),
                    line_no,
                    preview,
                });
            }
        }
        // Kept so `variables` and `start` can check a value against the type.
        if let Some(base) = declared_base(&pair, state) {
            let base = crate::subprogram::base_name(&base).to_uppercase();
            state.note_declaration(&base);
            state.var_types.insert(base, declared);
        }
        if !state.ext.frames.is_empty() {
            if let Some(base) = declared_base(&pair, state) {
                if state.ext.is_external(&base.to_uppercase()) {
                    let (line_no, preview) = get_error_context(&pair, state);
                    return Err(ParsingError::with_context(
                        line_no,
                        preview,
                        "definition".to_string(),
                        format!("'{base}' is an external variable; the program cannot define a variable of that name"),
                    ));
                }
                state.declare_local(&base);
            }
        }
        match pair.as_rule() {
            Rule::assignment => {
                let (line_no, preview) = get_error_context(&pair, state);
                // A DEF must not declare a name that collides with a reserved
                // axis letter or block address (a real control rejects e.g.
                // `DEF STRING[13] S`, S being the spindle). Check the declared
                // name before interpreting the initializer, so the collision -
                // not a downstream type error on the value - is what surfaces.
                if let Some(name) = definition_target_name(&pair, state) {
                    if state.is_axis(&name) {
                        return Err(ParsingError::AxisUsedAsVariable { name, line_no, preview });
                    } else if state.is_block_address(&name) {
                        return Err(ParsingError::ReservedNameUsedAsVariable {
                            name,
                            reason: BLOCK_ADDRESS_REASON.to_string(),
                            line_no,
                            preview,
                        });
                    }
                }
                let declaring = std::mem::replace(&mut state.declaring, true);
                let res = interpret_assignment(pair, state);
                state.declaring = declaring;
                let Assigned { target, key, value } = res?;
                match (target, value) {
                    (AssignmentTarget::Axis, _) => {
                        return Err(ParsingError::AxisUsedAsVariable {
                            name: key,
                            line_no,
                            preview,
                        })
                    }
                    (AssignmentTarget::BlockAddress, _) => {
                        return Err(ParsingError::ReservedNameUsedAsVariable {
                            name: key,
                            reason: BLOCK_ADDRESS_REASON.to_string(),
                            line_no,
                            preview,
                        })
                    }
                    (AssignmentTarget::AxisSetting(setting), _) => {
                        return Err(ParsingError::ReservedNameUsedAsVariable {
                            name: key,
                            reason: format!("names the per-axis setting {}", setting.spec().command),
                            line_no,
                            preview,
                        })
                    }
                    (AssignmentTarget::Variable | AssignmentTarget::Text | AssignmentTarget::External, Some(value)) => {
                        if is_string {
                            return Err(ParsingError::with_context(
                                line_no,
                                preview,
                                "interpret_definition".to_string(),
                                format!("DEF STRING variable '{key}' initialized with a number"),
                            ));
                        }
                        output.record_variable_change(&key, value);
                    }
                    (AssignmentTarget::Variable | AssignmentTarget::Text | AssignmentTarget::External, None) => {
                        if !is_string {
                            return Err(ParsingError::with_context(
                                line_no,
                                preview,
                                "interpret_definition".to_string(),
                                format!(
                                    "numeric variable '{key}' initialized with a string (declare it DEF STRING[n])"
                                ),
                            ));
                        }
                    }
                }
            }
            Rule::assignment_multi => {
                for (key, value) in interpret_assignment_multi(pair, state)? {
                    if let Some(value) = value {
                        output.record_variable_change(&key, value);
                    }
                }
            }
            Rule::variable => {
                let (line_no, preview) = get_error_context(&pair, state);
                let key = interpret_variable(pair, state)?;
                if state.is_axis(&key) {
                    return Err(ParsingError::AxisUsedAsVariable {
                        name: key,
                        line_no,
                        preview,
                    });
                } else if state.is_block_address(&key) {
                    return Err(ParsingError::ReservedNameUsedAsVariable {
                        name: key,
                        reason: BLOCK_ADDRESS_REASON.to_string(),
                        line_no,
                        preview,
                    });
                }
                if is_string {
                    state.string_table.insert(key.clone(), String::new());
                } else {
                    state.symbol_table.insert(key.clone(), 0.0);
                    output.record_variable_change(&key, 0.0);
                }
            }
            Rule::variable_array => {
                let keys = declared_array_keys(pair, state)?;
                for key in keys {
                    state.symbol_table.insert(key.clone(), 0.0);
                    output.record_variable_change(&key, 0.0);
                }
            }
            Rule::def_attr => {}
            Rule::data_type => {
                // Numeric types (INT/REAL/BOOL) are all treated as f64;
                // STRING[n] routes the declared names to the string table.
                is_string = pair.as_str().to_uppercase().starts_with("STRING");
                declared = crate::state::VarType::from_data_type(pair.as_str());
            }
            _ => Err(ParsingError::UnexpectedRule {
                rule: pair.as_rule(),
                context: "interpret_definition".to_string(),
                line_no: pair.line_col().0,
                preview: state.get_line(pair.line_col().0).unwrap_or("").to_string(),
                message: format!("Unexpected rule in interpret_definition: {:?}", pair.as_rule()),
            })?,
        }
    }
    Ok(())
}
fn evaluate_condition(condition: Pair<Rule>, state: &mut State) -> Result<bool, ParsingError> {
    assert_eq!(
        condition.as_rule(),
        Rule::condition,
        "Expected condition pair to be of type Rule::condition"
    );

    // condition = { expression }: comparisons and logic operators are
    // ordinary expression operators; TRUE is any non-zero value (4.1.3.2).
    let inner_elements: Vec<Pair<Rule>> = condition.into_inner().collect();
    match inner_elements.as_slice() {
        [expression] => {
            let result = evaluate_expression(expression.clone(), state)?;
            Ok(result != 0.0)
        }
        _ => Err(ParsingError::InvalidCondition),
    }
}
/// Sinumerik REAL comparisons check for relative rather than absolute
/// equality, with a relative tolerance of 10^-12 (NC programming manual,
/// 4.1.3.6 "Precision correction on comparison errors (TRUNC)"). This applies to
/// ==, <>, <= and >=, and by default also excludes relatively-equal values
/// from < and >.
const REAL_EQUALITY_RELATIVE_TOLERANCE: f64 = 1e-12;

pub(crate) fn reals_equal(lhs: f64, rhs: f64) -> bool {
    lhs == rhs || (lhs - rhs).abs() <= REAL_EQUALITY_RELATIVE_TOLERANCE * lhs.abs().max(rhs.abs())
}

fn evaluate_relational_operator(operator: Pair<Rule>, lhs: f64, rhs: f64) -> Result<bool, ParsingError> {
    match operator.as_str() {
        "<" => Ok(lhs < rhs && !reals_equal(lhs, rhs)),
        ">" => Ok(lhs > rhs && !reals_equal(lhs, rhs)),
        "==" => Ok(reals_equal(lhs, rhs)),
        "<>" => Ok(!reals_equal(lhs, rhs)),
        "<=" => Ok(lhs < rhs || reals_equal(lhs, rhs)),
        ">=" => Ok(lhs > rhs || reals_equal(lhs, rhs)),
        _ => Err(ParsingError::UnexpectedOperator {
            operator: operator.as_str().to_string(),
        }),
    }
}
fn interpret_statement_if(
    element: Pair<Rule>,
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, ParsingError> {
    let mut pairs = element.into_inner().peekable();

    // Match the condition
    let condition = pairs
        .next()
        .ok_or_else(|| ParsingError::InvalidElementCount { expected: 1, actual: 0 })?;
    if condition.as_rule() != Rule::condition {
        return Err(ParsingError::UnexpectedRule {
            rule: condition.as_rule(),
            context: "interpret_statement_if".to_string(),
            line_no: condition.line_col().0,
            preview: state.get_line(condition.line_col().0).unwrap_or("").to_string(),
            message: format!("Unexpected rule in interpret_statement_if: {:?}", condition.as_rule()),
        });
    }

    // Optionally match a comment
    let mut comment: Option<Pair<Rule>> = None;
    if let Some(next_pair) = pairs.peek() {
        if next_pair.as_rule() == Rule::comment {
            comment = Some(pairs.next().unwrap());
        }
    }

    // Match the true block
    let true_block = pairs
        .next()
        .ok_or_else(|| ParsingError::InvalidElementCount { expected: 1, actual: 0 })?;
    if true_block.as_rule() != Rule::blocks {
        return Err(ParsingError::UnexpectedRule {
            rule: true_block.as_rule(),
            context: "interpret_statement_if".to_string(),
            line_no: true_block.line_col().0,
            preview: state.get_line(true_block.line_col().0).unwrap_or("").to_string(),
            message: format!("Unexpected rule in interpret_statement_if: {:?}", true_block.as_rule()),
        });
    }

    // Optionally match the false block
    let false_block = if let Some(next_pair) = pairs.next() {
        if next_pair.as_rule() == Rule::blocks {
            Some(next_pair)
        } else {
            return Err(ParsingError::UnexpectedRule {
                rule: next_pair.as_rule(),
                context: "interpret_statement_if::else".to_string(),
                line_no: next_pair.line_col().0,
                preview: state.get_line(next_pair.line_col().0).unwrap_or("").to_string(),
                message: format!("Unexpected rule in else block: {:?}", next_pair.as_rule()),
            });
        }
    } else {
        None
    };

    // Ensure no extra rules are present
    if pairs.next().is_some() {
        return Err(ParsingError::InvalidElementCount { expected: 3, actual: 4 });
    }

    // Handle the comment
    if let Some(comment_pair) = comment {
        let last = output.last_mut().expect("Output vector should not be empty");
        last.insert("comment", Value::Str(comment_pair.as_str().to_string()));
    }

    // Evaluate the condition and execute the appropriate block. A jump out
    // of either branch propagates to the enclosing scope.
    if evaluate_condition(condition, state)? {
        interpret_blocks(true_block, output, state)
    } else if let Some(false_block) = false_block {
        interpret_blocks(false_block, output, state)
    } else {
        Ok(BlockFlow::Continue)
    }
}
fn interpret_statement_while(
    element: Pair<Rule>,
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, ParsingError> {
    let mut pairs = element.into_inner();
    let condition = pairs.next().expect("Expected a pair, got none");
    let blocks = pairs.next().expect("Expected a pair, got none");
    let mut loop_count = 0;
    while evaluate_condition(condition.clone(), state)? && loop_count < state.iteration_limit {
        loop_count += 1;
        match interpret_blocks(blocks.clone(), output, state)? {
            BlockFlow::Continue => {}
            // A jump leaves the loop (resolving in an enclosing scope), and
            // an executed end-of-program M code stops it outright.
            other => return Ok(other),
        }
    }
    if loop_count >= state.iteration_limit {
        return Err(ParsingError::LoopLimit {
            limit: state.iteration_limit.to_string(),
        });
    }
    Ok(BlockFlow::Continue)
}
/// LOOP ... ENDLOOP: an endless loop that can only be left with a jump out
/// of its body (manual 4.1.7.2); without one the iteration limit trips.
fn interpret_statement_loop(
    element: Pair<Rule>,
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, ParsingError> {
    let mut pairs = element.into_inner();
    let blocks = pairs.next().expect("Expected a pair, got none");
    let mut loop_count = 0;
    loop {
        match interpret_blocks(blocks.clone(), output, state)? {
            BlockFlow::Continue => {}
            other => return Ok(other),
        }
        loop_count += 1;
        if loop_count >= state.iteration_limit {
            return Err(ParsingError::LoopLimit {
                limit: state.iteration_limit.to_string(),
            });
        }
    }
}
/// Run the initial assignment of a FOR statement and return the counter's
/// key. The loop reads and increments the counter in the symbol table, so
/// only a numeric variable of the program can count.
pub(crate) fn initialize_for_counter(
    assignment: Pair<Rule>,
    output: &mut Output,
    state: &mut State,
) -> Result<String, ParsingError> {
    let (line_no, preview) = get_error_context(&assignment, state);
    let written = assignment
        .clone()
        .into_inner()
        .next()
        .map(|target| target.as_str().trim().to_string())
        .unwrap_or_default();
    if let Some(target) = assignment.clone().into_inner().next() {
        if let Some((name, _)) = external_target(&target, state)? {
            return Err(ParsingError::with_context(
                line_no,
                preview,
                "FOR statement".to_string(),
                format!("FOR counter '{name}' is an external variable; a counter must be a variable of the program"),
            ));
        }
    }
    let Assigned { target, key, value } = interpret_assignment(assignment, state)?;
    let what = match target {
        AssignmentTarget::Variable => match value {
            Some(value) => {
                output.record_variable_change(&key, value);
                return Ok(key);
            }
            None => "a string",
        },
        AssignmentTarget::Text => {
            return Err(ParsingError::with_context(
                line_no,
                preview,
                "FOR statement".to_string(),
                format!("FOR counter '{key}' cannot be initialized with a string"),
            ))
        }
        AssignmentTarget::External => "an external variable",
        AssignmentTarget::Axis => "an axis",
        AssignmentTarget::BlockAddress => "a block address",
        AssignmentTarget::AxisSetting(_) => "a per-axis setting",
    };
    Err(ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("FOR with the counter {written}"),
        hint: format!("A FOR counter must be a numeric variable of the program; {written} is {what}."),
    })
}

fn interpret_statement_for(
    element: Pair<Rule>,
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, ParsingError> {
    let mut pairs = element.into_inner();

    // Parse and execute the assignment statement
    let assignment = pairs.next().expect("Expected an assignment, got none");
    let variable_name = initialize_for_counter(assignment, output, state)?;

    // Evaluate the TO expression to determine the loop's end value
    let to_expression = pairs.next().expect("Expected a TO expression, got none");
    let end_value = evaluate_expression(to_expression, state)?;

    // Retrieve the blocks to execute within the loop
    let blocks = pairs.next().expect("Expected blocks, got none");

    // Loop control
    while let Some(&current_value) = state.symbol_table.get(&variable_name) {
        if current_value > end_value {
            break; // Exit loop if current value exceeds end value
        }

        // Parse and execute the blocks
        match interpret_blocks(blocks.clone(), output, state)? {
            BlockFlow::Continue => {}
            // A jump leaves the loop (resolving in an enclosing scope), and
            // an executed end-of-program M code stops it outright.
            other => return Ok(other),
        }

        // After parsing blocks, increment the loop control variable
        // Ensure this is done in a separate scope to avoid mutable borrow conflict
        {
            let loop_control_value = state
                .symbol_table
                .get_mut(&variable_name)
                .expect("Variable should exist");
            *loop_control_value += 1.0; // Increment value directly
            let new_value = *loop_control_value;
            // Recorded on the row current at this point: the ENDFOR line,
            // whose (otherwise empty) block is the loop body's last row -
            // exactly where the control performs the increment.
            output.record_variable_change(&variable_name, new_value);
        }
    }
    Ok(BlockFlow::Continue)
}
fn interpret_statement_repeat_until(
    element: Pair<Rule>,
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, ParsingError> {
    let mut pairs = element.into_inner();
    let first_pair = pairs.next().expect("Expected a pair, got none");
    let blocks;
    match first_pair.as_rule() {
        Rule::comment => {
            let last = output.last_mut().expect("Output vector should not be empty");
            last.insert("comment", Value::Str(first_pair.as_str().to_string()));

            // The next rule are the block
            match pairs.next().expect("Expected a pair, got none").as_rule() {
                Rule::blocks => {
                    blocks = first_pair;
                }
                _ => {
                    return Err(ParsingError::UnexpectedRule {
                        rule: first_pair.as_rule(),
                        context: "interpret_statement_repeat_until".to_string(),
                        line_no: first_pair.line_col().0,
                        preview: state.get_line(first_pair.line_col().0).unwrap_or("").to_string(),
                        message: format!(
                            "Unexpected rule in interpret_statement_repeat_until: {:?}",
                            first_pair.as_rule()
                        ),
                    });
                }
            }
        }
        Rule::blocks => {
            blocks = first_pair;
        }
        _ => {
            return Err(ParsingError::UnexpectedRule {
                rule: first_pair.as_rule(),
                context: "interpret_statement_repeat_until".to_string(),
                line_no: first_pair.line_col().0,
                preview: state.get_line(first_pair.line_col().0).unwrap_or("").to_string(),
                message: format!(
                    "Unexpected rule in interpret_statement_repeat_until: {:?}",
                    first_pair.as_rule()
                ),
            });
        }
    }
    let condition = pairs.next().expect("Expected condition, got none");
    let mut loop_count = 0;
    loop {
        match interpret_blocks(blocks.clone(), output, state)? {
            BlockFlow::Continue => {}
            // A jump leaves the loop (resolving in an enclosing scope), and
            // an executed end-of-program M code stops it outright.
            other => return Ok(other),
        }
        loop_count += 1;
        if loop_count >= state.iteration_limit {
            return Err(ParsingError::LoopLimit {
                limit: state.iteration_limit.to_string(),
            });
        }
        if evaluate_condition(condition.clone(), state)? {
            break;
        }
    }
    Ok(BlockFlow::Continue)
}
/// Interpret an unconditional jump statement into a pending jump request.
/// GOTOC is the exception: when its destination does not exist anywhere on
/// the active scope chain, the alarm is suppressed and execution simply
/// continues with the next block (manual 4.1.5.2).
fn interpret_goto(pair: Pair<Rule>, state: &State) -> Result<BlockFlow, ParsingError> {
    let (line_no, preview) = get_error_context(&pair, state);
    let mut pairs = pair.into_inner();
    let keyword_pair = pairs.next().expect("goto_statement starts with its keyword");
    let keyword = keyword_pair.as_str().to_uppercase();
    let target_pair = pairs.next().expect("goto_statement contains a goto_target");
    let display = target_pair.as_str().trim().to_string();
    let key = canonical_jump_target(&display);

    let direction = match keyword.as_str() {
        "GOTOB" => JumpDirection::Backward,
        "GOTOF" => JumpDirection::Forward,
        "GOTO" | "GOTOC" => JumpDirection::BothForwardFirst,
        other => {
            return Err(ParsingError::ParsingContext {
                line_no,
                column: None,
                preview,
                context: "jump statement".to_string(),
                message: format!("Unexpected jump keyword '{}'", other),
            })
        }
    };

    if keyword == "GOTOC" && !state.jump_target_visible(&key) {
        crate::state::emit_warning(format_args!(
            "Warning: GOTOC destination '{}' not found; alarm suppressed, continuing with the next block (line {})",
            display, line_no
        ));
        return Ok(BlockFlow::Continue);
    }

    Ok(BlockFlow::Jump(JumpRequest {
        key,
        display,
        direction,
        line_no,
        preview,
    }))
}

/// IF <condition> GOTO... <target>: single-block conditional jump.
fn interpret_if_goto(pair: Pair<Rule>, state: &mut State) -> Result<BlockFlow, ParsingError> {
    let mut pairs = pair.into_inner();
    let condition = pairs.next().expect("if_goto_statement starts with a condition");
    let goto = pairs.next().expect("if_goto_statement contains a goto_statement");
    if evaluate_condition(condition, state)? {
        interpret_goto(goto, state)
    } else {
        Ok(BlockFlow::Continue)
    }
}

/// CASE(<expr>) OF <const> GOTO... <target> ... DEFAULT GOTO... <target>:
/// jump to the arm whose constant equals the expression; without a matching
/// arm the DEFAULT applies, and without a DEFAULT execution falls through to
/// the next block (manual 4.1.5.3).
fn interpret_case(pair: Pair<Rule>, state: &mut State) -> Result<BlockFlow, ParsingError> {
    let mut pairs = pair.into_inner();
    // Skip the atomic case_kw pair preceding the expression.
    let expression = pairs
        .find(|p| p.as_rule() == Rule::expression)
        .expect("case_statement contains an expression");
    let value = evaluate_expression(expression, state)?;

    for arm in pairs {
        match arm.as_rule() {
            Rule::case_arm => {
                let mut arm_pairs = arm.clone().into_inner();
                let constant_pair = arm_pairs.next().expect("case_arm starts with a value");
                let constant = parse_value_literal(constant_pair.as_str().trim())
                    .ok_or(())
                    .map_err(|_| {
                        annotate_error(
                            &constant_pair,
                            "CASE constant",
                            format!("'{}' is not a valid number", constant_pair.as_str()),
                            state,
                        )
                    })?;
                if reals_equal(value, constant) {
                    let goto = arm_pairs.next().expect("case_arm contains a goto_statement");
                    return interpret_goto(goto, state);
                }
            }
            Rule::case_default => {
                // Skip the atomic default_kw pair preceding the jump.
                let goto = arm
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::goto_statement)
                    .expect("case_default contains a goto_statement");
                return interpret_goto(goto, state);
            }
            // The atomic keyword pairs (of_kw etc.) carry no content.
            _ => {}
        }
    }
    Ok(BlockFlow::Continue)
}

fn interpret_control(element: Pair<Rule>, output: &mut Output, state: &mut State) -> Result<BlockFlow, ParsingError> {
    // A control element is a single statement, except for conditional jumps
    // where several may share one block; the first satisfied jump wins.
    for pair in element.into_inner() {
        let flow = match pair.as_rule() {
            Rule::if_statement => interpret_statement_if(pair, output, state)?,
            Rule::for_statement => interpret_statement_for(pair, output, state)?,
            Rule::while_statement => interpret_statement_while(pair, output, state)?,
            Rule::repeat_until_statement => interpret_statement_repeat_until(pair, output, state)?,
            Rule::loop_statement => interpret_statement_loop(pair, output, state)?,
            Rule::goto_statement => interpret_goto(pair, state)?,
            Rule::if_goto_statement => interpret_if_goto(pair, state)?,
            Rule::case_statement => interpret_case(pair, state)?,
            // RET returns like M17; at the top level it ends the program.
            Rule::return_statement => {
                // RET(<target>, ...) continues at a block of the caller.
                if pair
                    .clone()
                    .into_inner()
                    .any(|part| part.as_rule() == Rule::function_arguments)
                {
                    return Err(annotate_error(
                        &pair,
                        "RET",
                        "RET with arguments (a return target) is not supported".to_string(),
                        state,
                    ));
                }
                BlockFlow::EndProgram
            }
            Rule::gotos_statement => {
                // GOTOS repeats the program only when the PLC requests it via
                // <Chan>.basic.out.enableGoToStart; without that request the
                // control continues with the next block (Basic Functions
                // manual 3.5.10.1). An offline interpreter has no PLC, and a
                // restart would produce an unbounded trace, so the
                // no-request behavior is modeled.
                let (line_no, _) = get_error_context(&pair, state);
                crate::state::emit_warning(format_args!(
                    "Warning: GOTOS ignored (line {}): the program restart depends on the PLC signal enableGoToStart; continuing with the next block",
                    line_no
                ));
                BlockFlow::Continue
            }
            _ => {
                return Err(annotate_error(
                    &pair,
                    "control statement",
                    format!("Unexpected rule in interpret_control: {:?}", pair.as_rule()),
                    state,
                ))
            }
        };
        match flow {
            BlockFlow::Continue => {}
            other => return Ok(other),
        }
    }
    Ok(BlockFlow::Continue)
}
/// Canonical spelling of an M word: uppercase (m30 IS M30) and without
/// leading zeros (M03 IS M3, manual 3.2.2.1), so output values compare equal.
pub(crate) fn normalize_m_command(word: &str) -> String {
    let mut code = word.to_ascii_uppercase();
    if let Some(digits) = code.strip_prefix('M') {
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            let zeros = digits.bytes().take_while(|&b| b == b'0').count();
            code.drain(1..1 + zeros.min(digits.len() - 1));
        }
    }
    code
}

pub(crate) fn insert_m_key(
    last: &mut crate::output::CellMap,
    value: &str,
    line_no: usize,
    preview: String,
) -> Result<(), ParsingError> {
    let m_key = "M";
    let value = normalize_m_command(value);
    for _i in 1..=5 {
        if let Some(existing_value) = last.get_mut(m_key) {
            // If the key already exists and is a list, append the new value
            if let Value::StrList(ref mut vec) = existing_value {
                if vec.len() < 5 {
                    vec.push(value.to_string());
                    return Ok(()); // Successfully added to the list
                }
            } else {
                // If the key exists but is not a list, return an error
                return Err(ParsingError::ParseError {
                    message: format!("M command key '{}' is not a list", m_key),
                });
            }
        } else {
            // If the key doesn't exist, insert a new StrList with the first value
            last.insert(m_key, Value::StrList(vec![value.to_string()]));
            return Ok(()); // Exit early after insertion
        }
    }
    Err(ParsingError::TooManyMCommands {
        line_no,
        preview,
        message: "Too many M commands in a single block".to_string(),
    })
}
/// M codes that end the program: M2/M02 and M30 end a main program, M17 a
/// subprogram. Execution of one of these stops interpretation; the rest of
/// the containing block still executes.
pub(crate) fn is_end_of_program_m_code(code: &str) -> bool {
    let digits = code.trim_start_matches(['M', 'm']);
    matches!(digits.trim_start_matches('0'), "2" | "17" | "30")
}

/// The refusal of a grammar `unseparated_words` pair, which spans the words as written.
fn unseparated_words_error(pair: &Pair<Rule>, state: &State) -> ParsingError {
    let (line_no, preview) = get_error_context(pair, state);
    crate::words::unseparated_words_error(pair.as_str(), line_no, preview)
}

fn interpret_statement(element: Pair<Rule>, output: &mut Output, state: &mut State) -> Result<BlockFlow, ParsingError> {
    // Grammar:
    // statement           =  {
    //     g_command_numbered
    //   | m_command
    //   | assignment_multi
    //   | assignment
    //   | g_command
    //   | non_returning_function_call
    //   | tool_selection
    // }

    let mut flow = BlockFlow::Continue;
    for statement in element.into_inner() {
        let last = output.last_mut().expect("Output vector should not be empty");
        match statement.as_rule() {
            Rule::unseparated_words => return Err(unseparated_words_error(&statement, state)),
            Rule::non_returning_function_call => {
                let (line_no, preview) = get_error_context(&statement, state);
                if let Some(axes) = interpret_fgroup(&statement, state)? {
                    last.insert(crate::output::intern_column(FGROUP_COLUMN), Value::Str(axes));
                    continue;
                }
                if let Some(presets) = interpret_preset(&statement, state)? {
                    for (axis, value) in presets {
                        let Some((ColKind::Axis, skey)) = state.resolve_output_key(&axis) else {
                            continue;
                        };
                        // The preset is a machine value; the state keeps local coordinates.
                        let local_value = state.other_local(skey, value);
                        state.update_axis(skey, local_value)?;
                        let last = output.last_mut().expect("Output vector should not be empty");
                        state.insert_machine_axis(skey, local_value, last);
                    }
                    let last = output.last_mut().expect("Output vector should not be empty");
                    last.insert(
                        "non_returning_function_call",
                        Value::Str(statement.as_str().trim().to_string()),
                    );
                    continue;
                }
                let call = call_parts(&statement);
                let repetitions = match call.repetitions.clone() {
                    Some(pair) => Some(call_repetition_count(pair, state)?),
                    None => None,
                };
                if let Some(path) = call.path {
                    crate::state::emit_warning(format_args!(
                        "Warning: the PCALL path '{}' (line {}) is not interpreted; {} is called by its name",
                        path, line_no, call.name
                    ));
                }
                let last = output.last_mut().expect("Output vector should not be empty");
                if let Some(count) = repetitions {
                    last.insert(crate::output::CALL_REPETITIONS_COLUMN, Value::Float(count as f64));
                }
                if state.ext.active() {
                    let name = call.name.clone();
                    if !state.ext.subprograms.contains_key(&name) {
                        if state.ext.required.contains(&name) {
                            return Err(annotate_error(
                                &statement,
                                "subprogram call",
                                format!("{name} is a required subprogram and is not among the supplied subprograms"),
                                state,
                            ));
                        }
                        if state.ext.stop_on_setal && name == "SETAL" {
                            return Err(annotate_error(
                                &statement,
                                "alarm",
                                format!("the program raised an alarm: {}", statement.as_str().trim()),
                                state,
                            ));
                        }
                    } else {
                        // The call stays visible as a marker row ahead of the
                        // rows its body produces.
                        last.insert("non_returning_function_call", Value::Str(call.text.trim().to_string()));
                        call_subprogram(&statement, call, repetitions.unwrap_or(1), output, state)?;
                        continue;
                    }
                }
                let value = call.text.clone();
                let name = call.name.as_str();
                let decorated = call.pcall || repetitions.is_some();
                if !value.contains('(') {
                    // Frame instructions are only interpreted as frame_op at
                    // the start of a block ("alone in the block" per manual
                    // 3.12.2.1). Reaching this point means one followed
                    // another statement, and e.g. `G1 MIRROR X0` would
                    // silently move X to 0. Error loudly - independent of the
                    // G-vocabulary table, which does not carry every frame
                    // keyword (e.g. CROTS).
                    if FRAME_KEYWORDS.iter().any(|kw| kw.eq_ignore_ascii_case(name)) {
                        return Err(ParsingError::UnsupportedStatement {
                            line_no,
                            preview,
                            statement: format!("The frame instruction {} after another statement", name),
                            hint: "Frame instructions must be programmed in a separate NC block \
                                   (manual 3.12.2.1)."
                                .to_string(),
                        });
                    }
                    // Accepting these as a plain modal word would read every
                    // following block in the wrong frame.
                    if ORIENTATION_FRAME_COMMANDS
                        .iter()
                        .any(|kw| kw.eq_ignore_ascii_case(name))
                    {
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
                    // Keyword-shaped G commands (POLY, BSPLINE, SOFT, CP, ...)
                    // parse as bare words; the vocabulary table decides
                    // whether this is a G command or a subprogram call.
                    if let Some((group, _modal)) = crate::modal_groups::classify_g_command(name) {
                        if decorated {
                            return Err(annotate_error(
                                &statement,
                                "subprogram call",
                                format!("{name} is a G command, not a subprogram: PCALL and P do not apply"),
                                state,
                            ));
                        }
                        // `value` may carry trailing whitespace from the
                        // backtracked optional argument list; store the
                        // trimmed word uppercased like the g_command path.
                        last.insert(group, Value::Str(name.to_string()));
                        continue;
                    }
                }
                refuse_uncallable(&statement, &call, state)?;
                if let Some(transformation) = crate::output::transformation_value(&value) {
                    last.insert(crate::output::TRANSFORMATION_COLUMN, Value::Str(transformation));
                }
                last.insert("non_returning_function_call", Value::Str(value));
            }
            Rule::g_command => {
                let (key, value) = interpret_g_command(statement, state)?;
                last.insert(key, Value::Str(value));
            }
            Rule::g_command_numbered => {
                let inner = statement.into_inner().next().expect("Error parsing g_command_numbered");
                let (key, value) = interpret_g_command(inner, state)?;
                last.insert(key, Value::Str(value));
            }
            Rule::m_command => {
                let (line_no, preview) = get_error_context(&statement, state);
                let (_key, value) = interpret_m_command(statement);
                // there are 5 M codes allowed in a block. Store them in separate columns in the output
                insert_m_key(last, &value, line_no, preview)?;
                // The whole block still executes; interpretation stops after it.
                if is_end_of_program_m_code(&value) {
                    flow = BlockFlow::EndProgram;
                }
            }
            // axis_word is the hoisted fast-path form of assignment's first
            // alternative; both carry (variable_single_char, value) inners.
            Rule::assignment | Rule::axis_word => {
                let line_no = statement.line_col().0;
                let Assigned { target, key, value } = interpret_assignment(statement, state)?;
                // A string assignment is fully handled in the state (string
                // table); nothing lands in the output row.
                let Some(local_value) = value else { continue };
                if let AssignmentTarget::AxisSetting(_) = target {
                    // Only the output row takes a setting; it is no variable and no axis position.
                    last.insert(crate::output::intern_column(&key), Value::Float(local_value));
                    continue;
                }
                match state.resolve_output_key(&key) {
                    Some((ColKind::Axis, skey)) => {
                        // State keeps local coordinates; the output row gets the machine
                        // coordinate under the frame active here (`update_axis` just
                        // stored this axis' local == `local_value`).
                        state.insert_machine_axis(skey, local_value, last);
                    }
                    Some((ColKind::Block | ColKind::Modal, skey)) => {
                        last.insert(skey, Value::Float(local_value));
                    }
                    None => {
                        state.warn_unsupported_address(&key, line_no);
                        if key.eq_ignore_ascii_case("T") {
                            last.insert("T", Value::Str(crate::output::tool_number_text(local_value)));
                        }
                        output.record_variable_change(&key, local_value);
                    }
                }
            }
            Rule::assignment_multi => interpret_array_write(statement, output, state)?,
            Rule::tool_selection => interpret_tool_selection(statement, output, state)?,
            _ => Err(ParsingError::UnexpectedRule {
                rule: statement.as_rule(),
                context: "interpret_statement".to_string(),
                line_no: statement.line_col().0,
                preview: state.get_line(statement.line_col().0).unwrap_or("").to_string(),
                message: format!("Unexpected rule in interpret_statement: {:?}", statement.as_rule()),
            })?,
        }
    }
    Ok(flow)
}
/// Evaluate the assignments of a frame instruction without moving any axis:
/// the axis state is saved and restored around parsing, and each assignment
/// must target a valid axis.
fn frame_assignments(pairs: Vec<Pair<Rule>>, state: &mut State) -> Result<Vec<(String, f64)>, ParsingError> {
    let mut result = Vec::with_capacity(pairs.len());
    // Save the axis state once for the whole instruction; interpret_assignment
    // mutates it as a side effect and frame instructions must not move axes.
    let saved_axes = state.axes.clone();
    for pair in pairs {
        let (pair_line_no, pair_preview) = get_error_context(&pair, state);
        let Assigned { target, key, value } = interpret_assignment(pair, state)?;
        let Some(value) = value else {
            state.axes = saved_axes;
            return Err(ParsingError::with_context(
                pair_line_no,
                pair_preview,
                "frame instruction".to_string(),
                format!("frame instruction cannot assign a string to '{key}'"),
            ));
        };
        if target != AssignmentTarget::Axis {
            state.axes = saved_axes;
            return Err(ParsingError::UnexpectedAxis {
                axis: key,
                axes: state.axis_identifiers.join(", "),
                line_no: pair_line_no,
                preview: pair_preview,
            });
        }
        result.push((key, value));
    }
    // Undo the axis-position side effects of interpret_assignment
    state.axes = saved_axes;
    Ok(result)
}

/// Evaluate the words of a block whose values are no positions (limits, a
/// pole) without moving an axis. `others` names the non-axis words it takes.
fn values_without_motion(
    pairs: Vec<Pair<Rule>>,
    state: &mut State,
    others: &[&str],
    takes: &str,
) -> Result<(), ParsingError> {
    for pair in pairs {
        let (line_no, preview) = get_error_context(&pair, state);
        let mut inner = pair.into_inner();
        let key = inner.next().expect("assignment has a target").as_str().to_uppercase();
        let value = unwrap_lone_operand(inner.next().expect("assignment has a value"));
        let error = || {
            ParsingError::with_context(
                line_no,
                preview.clone(),
                "frame instruction".to_string(),
                format!("{takes}, not '{key}'"),
            )
        };
        if !state.is_axis(&key) && !others.contains(&key.as_str()) {
            return Err(error());
        }
        match value.as_rule() {
            Rule::value => {
                parse_value_literal(value.as_str()).ok_or_else(error)?;
            }
            Rule::expression => {
                evaluate_expression(value, state)?;
            }
            Rule::axis_increment => {
                interpret_axis_increment(value, state, key)?;
            }
            _ => return Err(error()),
        }
    }
    Ok(())
}

/// The words of a frame instruction that name geometry axes (plus `RPL=`
/// where `rpl` allows it), evaluated without moving any axis.
struct GeometryWords {
    values: [Option<f64>; 3],
    rpl: Option<f64>,
    /// Non-geometry axis words, collected only where `others` allows them.
    others: Vec<(String, f64)>,
}

/// Evaluate the words of a ROT/SCALE/MIRROR-style block. The words name
/// geometry axes, which need not be configured axes (a rotation about Z on an
/// X/Y machine is fine), so they are evaluated here rather than as axis
/// assignments. `what` names the instruction family in error messages.
fn geometry_words(
    pairs: Vec<Pair<Rule>>,
    state: &mut State,
    what: &str,
    rpl: bool,
    others: bool,
) -> Result<GeometryWords, ParsingError> {
    let mut words = GeometryWords {
        values: [None; 3],
        rpl: None,
        others: Vec::new(),
    };
    for pair in pairs {
        let (pair_line_no, pair_preview) = get_error_context(&pair, state);
        let error = |message: String| {
            ParsingError::with_context(pair_line_no, pair_preview.clone(), format!("frame {what}"), message)
        };
        let mut inner = pair.into_inner();
        let target = inner.next().expect("assignment has a target");
        // `RPL=30` parses as a one-operand string_expression (#78); unwrap it
        // to the expression it is.
        let value_pair = unwrap_lone_operand(inner.next().expect("assignment has a value"));
        let name = target.as_str().trim().to_uppercase();
        let value = match value_pair.as_rule() {
            Rule::value => parse_value_literal(value_pair.as_str())
                .ok_or_else(|| error(format!("'{}' is not a valid number", value_pair.as_str())))?,
            Rule::expression => evaluate_expression(value_pair, state)?,
            _ => {
                let noun = if what == "rotation" {
                    "angle in degrees"
                } else {
                    "value"
                };
                return Err(error(format!("{name}= expects a numeric {noun}")));
            }
        };
        if rpl && name == "RPL" {
            words.rpl = Some(value);
            continue;
        }
        let Some(index) = frame::geometry_index(&name) else {
            if others && state.is_axis(&name) {
                if words.others.iter().any(|(other, _)| *other == name) {
                    return Err(error(format!("axis {name} is programmed twice")));
                }
                words.others.push((name, value));
                continue;
            }
            if others {
                return Err(error(format!(
                    "'{name}' is not a configured axis ({})",
                    state.axis_identifiers.join(", ")
                )));
            }
            return Err(error(format!(
                "a frame {what} is modeled for the geometry axes X, Y, Z only; '{name}' is not one of them"
            )));
        };
        if words.values[index].is_some() {
            return Err(error(format!("axis {name} is programmed twice")));
        }
        words.values[index] = Some(value);
    }
    Ok(words)
}

/// Evaluate the angle words of a ROT/AROT block into a rotation matrix:
/// either `X.. Y.. Z..` (RPY angles) or `RPL=..` (about the active plane's
/// normal). Manual 3.12.2.4 lists the two as alternative syntaxes, so mixing
/// them in one block is rejected rather than guessed at.
fn rotation_assignments(
    pairs: Vec<Pair<Rule>>,
    state: &mut State,
    line_no: usize,
    preview: &str,
) -> Result<Matrix3, ParsingError> {
    let words = geometry_words(pairs, state, "rotation", true, false)?;
    let has_axis_angle = words.values.iter().any(Option::is_some);
    let angles = words.values.map(|angle| angle.unwrap_or(0.0));
    match words.rpl {
        Some(_) if has_axis_angle => Err(ParsingError::with_context(
            line_no,
            preview.to_string(),
            "frame rotation".to_string(),
            "RPL= cannot be combined with X/Y/Z angles in one block (manual 3.12.2.4 lists them as \
             alternative syntaxes)"
                .to_string(),
        )),
        // RPL=a is the rotation about the plane normal: Z in G17, Y in G18,
        // X in G19, with the same sign as ROT about that axis.
        Some(angle) => Ok(frame::axis_rotation(state.plane.normal_axis(), angle)),
        None => Ok(frame::rpy_rotation(angles[0], angles[1], angles[2])),
    }
}

/// ROTS/AROTS/CROTS: one solid angle is the same rotation as ROT/AROT about
/// that axis (manual 3.12.2.5). Two solid angles are rejected, because the
/// manuals disagree on which angle tilts which axis.
fn solid_angle_rotation(
    op: &str,
    pairs: Vec<Pair<Rule>>,
    state: &mut State,
    line_no: usize,
    preview: &str,
) -> Result<Matrix3, ParsingError> {
    let words = geometry_words(pairs, state, "rotation", false, false)?;
    let programmed: Vec<usize> = (0..3).filter(|&index| words.values[index].is_some()).collect();
    match programmed[..] {
        [index] => Ok(frame::axis_rotation(index, words.values[index].unwrap_or(0.0))),
        [_, _] => Err(ParsingError::UnsupportedStatement {
            line_no,
            preview: preview.to_string(),
            statement: format!("{op} with two solid angles"),
            hint: "The Sinumerik manuals describe the two-angle form in two ways that give \
                   different rotations (which axis each angle tilts), so it is not interpreted \
                   until it is checked against a control. One solid angle, or ROT/AROT, is supported."
                .to_string(),
        }),
        _ => Err(ParsingError::with_context(
            line_no,
            preview.to_string(),
            "frame rotation".to_string(),
            format!("{op} takes at most two solid angles; a third would over-define the plane (manual 3.12.2.5)"),
        )),
    }
}

/// SCALE/ASCALE factors: a matrix for the geometry axes plus a factor per
/// other configured axis, since manual 3.12.2.6 scales all path, synchronized
/// and positioning axes.
fn scale_assignments(
    pairs: Vec<Pair<Rule>>,
    state: &mut State,
    line_no: usize,
    preview: &str,
) -> Result<(Matrix3, Vec<(String, f64)>), ParsingError> {
    let words = geometry_words(pairs, state, "scaling", false, true)?;
    let factors = words.values.map(|factor| factor.unwrap_or(1.0));
    let geometry = factors
        .iter()
        .zip(frame::AXIS_NAMES)
        .map(|(factor, name)| (name, *factor));
    let others = words.others.iter().map(|(name, factor)| (name.as_str(), *factor));
    if let Some((name, factor)) = geometry
        .chain(others)
        .find(|(_, factor)| !factor.is_finite() || *factor <= 0.0)
    {
        return Err(ParsingError::with_context(
            line_no,
            preview.to_string(),
            "frame scaling".to_string(),
            format!(
                "the scale factor {factor} for axis {name} must be greater than 0 (mirroring is programmed with MIRROR/AMIRROR)"
            ),
        ));
    }
    Ok((frame::scaling(factors), words.others))
}

/// MIRROR/AMIRROR: every programmed geometry axis changes direction. The
/// value is not evaluated, which is the toggle behaviour of MD10612
/// MIRROR_TOGGLE = 0, the default (manual 3.12.2.7).
fn mirror_assignments(pairs: Vec<Pair<Rule>>, state: &mut State) -> Result<Matrix3, ParsingError> {
    let words = geometry_words(pairs, state, "mirroring", false, false)?;
    Ok(frame::scaling(words.values.map(|value| {
        if value.is_some() {
            -1.0
        } else {
            1.0
        }
    })))
}

fn interpret_frame_op(element: Pair<Rule>, state: &mut State) -> Result<(), ParsingError> {
    let (line_no, preview) = get_error_context(&element, state);
    let mut pairs = element.into_inner();
    let kw = pairs.next().expect("frame_op must start with a frame keyword");
    let op = crate::modal_groups::normalize_g_command(kw.as_str());
    let assignments: Vec<Pair<Rule>> = pairs.collect();
    if let Some(words) = assignments
        .iter()
        .find(|pair| pair.as_rule() == Rule::unseparated_words)
    {
        return Err(unseparated_words_error(words, state));
    }

    // A frame instruction never moves the machine (State::change_frame).
    state.change_frame_as(crate::frame::FrameKind::from_keyword(&op), |state| match op.as_str() {
        "TRANS" => {
            // TRANS is a substituting frame instruction: it deletes ALL
            // previously programmed frame components, the rotation included
            // and offsets on axes not mentioned in this block (manual
            // 3.12.2.2 and the Notice "Absolute frame instructions delete all
            // programmed frames"; 3.12.2.4 example 1 relies on a TRANS after
            // AROT dropping the rotation). Bare TRANS is therefore just the reset.
            state.reset_frame();
            let offsets = frame_assignments(assignments, state)?;
            for (index, (key, value)) in offsets.iter().enumerate() {
                if !offsets[index + 1..].iter().any(|(later, _)| later == key) {
                    state.add_translation(key, *value, line_no, &preview)?;
                }
            }
            Ok(())
        }
        "ATRANS" => {
            // Additive in the current workpiece system, so under a rotation
            // the offset is rotated with the frame (State::add_translation).
            for (key, value) in frame_assignments(assignments, state)? {
                state.add_fine_translation(&key, value, line_no, &preview)?;
            }
            Ok(())
        }
        "G58" | "G59" => {
            // Each named axis gets its coarse (G58) or fine (G59) offset
            // replaced; the other axes and the rotation stay (manual 3.12.2.3).
            for (key, value) in frame_assignments(assignments, state)? {
                state.set_translation_part(&key, value, op == "G59");
            }
            Ok(())
        }
        // Working area and spindle speed limits (manual 3.14.3.1, 3.6.5)
        // bound the motion without changing it, and are not modeled.
        "G25" | "G26" => values_without_motion(
            assignments,
            state,
            &["S"],
            "G25 and G26 take axis values and spindle speeds",
        ),
        // A pole is no position. Polar coordinates are not modeled, and the
        // AP/RP words that use the pole warn on their own.
        "G110" | "G111" | "G112" => {
            state.warn_pole_definition(&op, line_no);
            values_without_motion(
                assignments,
                state,
                &["AP", "RP"],
                "A pole definition takes axis values, AP and RP",
            )
        }
        "ROT" | "AROT" => {
            let absolute = op == "ROT";
            if assignments.is_empty() {
                // Bare ROT deletes the programmable frame (manual 3.12.2.1);
                // bare AROT adds nothing.
                if absolute {
                    state.reset_frame();
                }
                return Ok(());
            }
            let rotation = rotation_assignments(assignments, state, line_no, &preview)?;
            state.compose_frame(rotation, absolute, line_no, &preview)
        }
        // A bare absolute instruction deletes the whole programmable frame,
        // translation included (manual 3.12.2.1). A bare additive one adds nothing.
        _ if assignments.is_empty() => {
            if !op.starts_with('A') {
                // CROTS is absolute despite the leading C.
                state.reset_frame();
            }
            Ok(())
        }
        "ROTS" | "AROTS" | "CROTS" => {
            let rotation = solid_angle_rotation(&op, assignments, state, line_no, &preview)?;
            state.compose_frame(rotation, op != "AROTS", line_no, &preview)
        }
        "SCALE" | "ASCALE" => {
            // Chained onto the frame, so a later ATRANS is scaled as well
            // (manual 3.12.2.6 note "Work offset after scaling").
            let (scale, others) = scale_assignments(assignments, state, line_no, &preview)?;
            state.compose_frame(scale, op == "SCALE", line_no, &preview)?;
            for (axis, factor) in others {
                state.chain_axis_scale(&axis, factor);
            }
            Ok(())
        }
        "MIRROR" | "AMIRROR" => {
            // Chaining a second mirror of the same axis undoes the first.
            let mirror = mirror_assignments(assignments, state)?;
            state.compose_frame(mirror, op == "MIRROR", line_no, &preview)
        }
        _ => unreachable!("frame_kw matches no other keyword"),
    })
}
fn interpret_block_number(element: Pair<Rule>, output: &mut Output) {
    let mut pairs = element.into_inner();
    let pair = pairs.next().expect("Expected a pair, got none");

    let last = output.last_mut().expect("Output vector should not be empty");
    // The grammar guarantees an integer token; keep the original lexeme so
    // large block numbers survive without float round-tripping.
    let value = match pair.as_rule() {
        Rule::integer => pair.as_str().to_string(),
        _ => panic!("Unexpected rule: {:?}", pair.as_rule()),
    };
    last.insert("N", Value::Str(value));
}
fn get_error_context(pair: &Pair<Rule>, state: &State) -> (usize, String) {
    let (line_no, _) = pair.line_col();
    let preview = state
        .get_line(line_no)
        .unwrap_or("(could not retrieve line)")
        .to_string();
    (line_no, preview)
}

fn annotate_error(pair: &Pair<Rule>, context: &str, message: String, state: &State) -> ParsingError {
    let (line_no, preview) = get_error_context(pair, state);
    ParsingError::with_context(line_no, preview, context.to_string(), message)
}

fn begin_offset_block(
    block: &Pair<Rule>,
    state: &mut State,
    line_no: usize,
) -> Result<Option<crate::state::SuppressedFrame>, ParsingError> {
    if state.ext.work_offsets.is_none() {
        return Ok(None);
    }
    // A G word applies to axes anywhere on its block, including axes before it.
    state.begin_offset_block(
        block
            .clone()
            .into_inner()
            .filter(|p| p.as_rule() == Rule::statement)
            .filter_map(|p| p.into_inner().next())
            .filter(|p| {
                matches!(
                    p.as_rule(),
                    Rule::g_command | Rule::g_command_numbered | Rule::non_returning_function_call
                )
            })
            .map(|p| p.as_str()),
        line_no,
    )
}

/// Whether `block` is a line that holds only a comment. A comment after a
/// structure head (`WHILE ... ; text`) parses as a block of its own, but its
/// line starts with the head, so it is a trailing comment.
pub(crate) fn is_comment_line(block: &Pair<Rule>) -> bool {
    let mut items = block.clone().into_inner();
    match (items.next(), items.next()) {
        (Some(item), None) if item.as_rule() == Rule::comment => {
            item.as_span().start_pos().line_of().trim_start().starts_with(';')
        }
        _ => false,
    }
}

pub(crate) fn interpret_block(
    element: Pair<Rule>,
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, ParsingError> {
    match element.as_rule() {
        Rule::block => {
            // Start this block's output row, flushing the previous one.
            let line_no = element.line_col().0;
            check_block(&element, state)?;
            let suppressed = begin_offset_block(&element, state, line_no)?;
            output.start_row(line_no)?;
            let omit_comment = state.ext.omit_comment_rows && is_comment_line(&element);

            let mut flow = BlockFlow::Continue;
            let mut had_statements = false;
            for item in element.into_inner() {
                match item.as_rule() {
                    Rule::statement => {
                        had_statements = true;
                        if let BlockFlow::EndProgram = interpret_statement(item, output, state)? {
                            flow = BlockFlow::EndProgram;
                        }
                    }
                    Rule::block_number => interpret_block_number(item, output),
                    // Jump labels are collected by scan_jump_targets before
                    // execution; at execution time they are inert.
                    Rule::label_def => {}
                    Rule::control => flow = interpret_control(item, output, state)?,
                    Rule::definition => interpret_definition(item, output, state)?,
                    Rule::frame_op => interpret_frame_op(item, state)?,
                    // A call binds the header's parameters before the body
                    // runs; reached in sequence the header does nothing.
                    Rule::proc_header => reject_unbound_parameters(&item, state)?,
                    Rule::extern_decl | Rule::redef_decl => {}
                    Rule::comment if omit_comment => {}
                    Rule::comment => {
                        let last = output.last_mut().expect("Output vector should not be empty");
                        last.insert("comment", Value::Str(item.as_str().to_string()));
                    }
                    _ => {
                        return Err(annotate_error(
                            &item,
                            "block interpretation",
                            format!("Unexpected rule: {:?}", item.as_rule()),
                            state,
                        ))
                    }
                }
            }
            // Only a statement row can carry arc words; a control block's
            // rows belong to its body blocks, which ran this hook themselves.
            // A frame block is no statement, and its comment or block number can still give a row.
            output.note_frame_change(state);
            if had_statements {
                output.seed_assumed_starts(&mut state.assumed_starts);
                output.finish_block_frame(state, line_no)?;
                state.end_offset_block(suppressed)?;
                if !state.ext.m_functions.is_empty() {
                    let m_codes = match output.last_mut().expect("row started").get("M") {
                        Some(Value::StrList(codes)) => codes.clone(),
                        _ => Vec::new(),
                    };
                    run_m_function_subprograms(line_no, &m_codes, output, state)?;
                }
            }
            Ok(flow)
        }
        _ => {
            return Err(annotate_error(
                &element,
                "blocks interpretation",
                format!("Expected blocks, found {:?}", element.as_rule()),
                state,
            ));
        }
    }
}

pub fn interpret_blocks(blocks: Pair<Rule>, output: &mut Output, state: &mut State) -> Result<BlockFlow, ParsingError> {
    if blocks.as_rule() != Rule::blocks {
        return Err(annotate_error(
            &blocks,
            "blocks interpretation",
            format!("Expected blocks, found {:?}", blocks.as_rule()),
            state,
        ));
    }
    let block_pairs: Vec<Pair<Rule>> = blocks.into_inner().collect();
    let targets = scan_jump_targets(&block_pairs);
    state.seen_jump_targets.extend(targets.keys().cloned());
    state.jump_scopes.push(targets.keys().cloned().collect());
    let result = run_blocks(&block_pairs, &targets, output, state);
    state.jump_scopes.pop();
    result
}

/// Execute the blocks of one scope in order, resolving jumps against the
/// scope's own labels and block numbers. A jump that cannot be resolved here
/// is handed to the enclosing scope (that is how a jump leaves an IF body or
/// a LOOP); the outermost caller turns an unresolved jump into an error.
fn run_blocks(
    block_pairs: &[Pair<Rule>],
    targets: &HashMap<String, Vec<usize>>,
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, ParsingError> {
    let mut index = 0;
    let mut jumps_taken = 0;
    while index < block_pairs.len() {
        match interpret_block(block_pairs[index].clone(), output, state)? {
            BlockFlow::Continue => index += 1,
            BlockFlow::EndProgram => return Ok(BlockFlow::EndProgram),
            BlockFlow::Jump(request) => match resolve_jump(targets, index, &request) {
                Some(destination) => {
                    // Only backward jumps can form cycles; bound them like the
                    // loop statements (tripping at the same >= threshold).
                    // Forward jumps strictly advance and are fine in any number.
                    if destination <= index {
                        jumps_taken += 1;
                        if jumps_taken >= state.iteration_limit {
                            return Err(ParsingError::LoopLimit {
                                limit: state.iteration_limit.to_string(),
                            });
                        }
                    }
                    index = destination;
                }
                None => return Ok(BlockFlow::Jump(request)),
            },
        }
    }
    Ok(BlockFlow::Continue)
}

/// Regression tests for #16: every arithmetic function in
/// `evaluate_arithmetic_function` validates its argument count via
/// `check_args` before indexing `args[..]`, so a wrong-arity call returns
/// `ParsingError::InvalidFunctionArity` instead of panicking.
#[cfg(test)]
mod block_check_tests {
    use super::{synchronized_action_of, Rule};
    use crate::types::NCParser;
    use pest::Parser;

    /// Reading the end of a block finds the action that a search of every item finds.
    #[test]
    fn the_synchronized_action_is_read_from_the_end_of_the_block() {
        let mut blocks = 0;
        let mut actions = 0;
        for line in [
            "",
            "; only a comment",
            "X1",
            "N10 X1 Y2 ; c",
            "N10 LBL: G1 X1 M3 FOO(1) ; c",
            "MSG(\"DO it\") ; WHEN",
            "TRANS X1",
            "DEF REAL DO_IT=1",
            "DO R1=5",
            "DO R1=5 ; c",
            "N10 DO",
            "ID=1 DO R1=5",
            "ID=1 WHENEVER $AA_IW[X]>5 DO R1=1 ; c",
            "N20 X2 Y3 M3 DO R1=5",
            "X1 FROM R1==1 DO M3;c",
            "TRANS X1 EVERY R1==1 DO M3",
            "IF R1==1 GOTOF END",
            "WHILE R1<3\nDO R1=5 ; c\nX1\nENDWHILE",
            "IF R1==1 ; c\nWHEN R1==1 DO M3\nELSE\nX1 ; c\nENDIF",
        ] {
            let file = NCParser::parse(Rule::file, line).unwrap_or_else(|error| panic!("{line}: {error}"));
            for block in file.flatten().filter(|pair| pair.as_rule() == Rule::block) {
                let block = super::Pair::from(block);
                let found = block
                    .clone()
                    .into_inner()
                    .find(|item| item.as_rule() == Rule::synchronized_action);
                let read = synchronized_action_of(&block);
                assert_eq!(
                    read.as_ref().map(|action| action.as_span()),
                    found.as_ref().map(|action| action.as_span()),
                    "{line}"
                );
                blocks += 1;
                actions += usize::from(found.is_some());
            }
        }
        assert!(blocks >= 25 && actions >= 10, "{blocks} blocks, {actions} actions");
    }
}

#[cfg(test)]
mod arity_tests {
    use crate::interpreter::nc_to_table;

    fn run(program: &str) -> Result<(), String> {
        nc_to_table(program, None, None, None, 10_000, false, None, false, None)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    #[test]
    fn unary_function_with_two_args_errors_not_panics() {
        // SIN expects 1 argument; feeding it 2 must not index out of bounds.
        let err = run("X=SIN(30, 45)\nM30\n").expect_err("wrong arity must error");
        assert!(err.contains("SIN"), "error should name the offending function: {err}");
        assert!(
            err.contains("expects 1 argument"),
            "error should state the expected arity: {err}"
        );
    }

    #[test]
    fn unary_function_with_zero_args_errors_not_panics() {
        // COS expects 1 argument; feeding it 0 must not index out of bounds.
        let err = run("X=COS()\nM30\n").expect_err("wrong arity must error");
        assert!(err.contains("COS"), "error should name the offending function: {err}");
    }

    #[test]
    fn binary_function_with_one_arg_errors_not_panics() {
        // ATAN2 expects 2 arguments; feeding it 1 must not index out of bounds.
        let err = run("X=ATAN2(30)\nM30\n").expect_err("wrong arity must error");
        assert!(err.contains("ATAN2"), "error should name the offending function: {err}");
        assert!(
            err.contains("expects 2 argument"),
            "error should state the expected arity: {err}"
        );
    }

    #[test]
    fn ternary_function_with_two_args_errors_not_panics() {
        // BOUND expects 3 arguments; feeding it 2 must not index out of bounds.
        let err = run("X=BOUND(0, 10)\nM30\n").expect_err("wrong arity must error");
        assert!(err.contains("BOUND"), "error should name the offending function: {err}");
        assert!(
            err.contains("expects 3 argument"),
            "error should state the expected arity: {err}"
        );
    }

    #[test]
    fn correct_arity_still_succeeds() {
        run("X=SIN(30)\nM30\n").expect("correct arity must not error");
        run("X=ATAN2(30, 45)\nM30\n").expect("correct arity must not error");
        run("X=BOUND(0, 10, 5)\nM30\n").expect("correct arity must not error");
    }
}
