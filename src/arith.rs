//! The arithmetic the control refuses with alarm 14051 ("arithmetic error in
//! part program") or 14096 ("illegal type conversion"): a division by zero,
//! a result outside the REAL range, and a REAL an INT cannot hold. Every
//! execution path computes through these functions, so they refuse alike.

use crate::errors::{Cause, ParsingError, RunError};
use std::fmt;

/// A binary arithmetic operator of the NC language (manual 4.1.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    IntDiv,
    Mod,
}

impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::Add => "Addition (+)",
            Op::Sub => "Subtraction (-)",
            Op::Mul => "Multiplication (*)",
            Op::Div => "Division (/)",
            Op::IntDiv => "Integer division (DIV)",
            Op::Mod => "Modulo division (MOD)",
        }
    }
}

/// Why an operation has no result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fault {
    ByZero(Op),
    NotFinite(Op),
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Fault::ByZero(op) => write!(f, "{} by zero", op.name()),
            Fault::NotFinite(op) => write!(f, "{} gives no finite number: {RANGE}", op.name()),
        }
    }
}

const RANGE: &str = "the result is outside the value range of REAL (alarm 14051, arithmetic error)";

/// The run error of an arithmetic fault on `line_no`: the one place that
/// gives it its kind, `arithmetic_error`, and its origin.
#[cold]
pub(crate) fn error(line_no: usize, preview: String, fault: impl fmt::Display) -> RunError {
    ParsingError::Arithmetic {
        line_no,
        preview,
        message: fault.to_string(),
    }
    .at_run(Cause::Value)
}

/// `lhs <op> rhs`, or the fault the control answers with alarm 14051.
#[inline]
pub(crate) fn apply(op: Op, lhs: f64, rhs: f64) -> Result<f64, Fault> {
    let value = match op {
        Op::Add => lhs + rhs,
        Op::Sub => lhs - rhs,
        Op::Mul => lhs * rhs,
        Op::Div | Op::IntDiv | Op::Mod if rhs == 0.0 => return Err(Fault::ByZero(op)),
        Op::Div => lhs / rhs,
        // DIV divides the REAL operands and truncates the result (manual 4.1.3.1: 7 DIV 4.1 = 1).
        Op::IntDiv => (lhs / rhs).trunc(),
        Op::Mod => lhs % rhs,
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Fault::NotFinite(op))
    }
}

/// The message for a function call whose result is no finite number, such as SQRT(-1) or LN(0).
#[cold]
pub(crate) fn function_fault(name: &str, args: &[f64]) -> String {
    let args: Vec<String> = args.iter().map(|value| show(*value)).collect();
    format!("{name}({}) gives no finite number: {RANGE}", args.join(", "))
}

/// The message for a numeric literal that no REAL holds, such as 1EX400.
#[cold]
pub(crate) fn literal_fault(literal: &str) -> String {
    format!("the number {} is no finite number: {RANGE}", literal.trim())
}

/// A number read from text, when a REAL holds it: `1EX400` reads as infinity.
#[inline]
pub(crate) fn real(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// A value for an error message: a very large or very small one in exponent form.
pub(crate) fn show(value: f64) -> String {
    let size = value.abs();
    if value.is_finite() && size != 0.0 && !(1e-5..1e16).contains(&size) {
        format!("{value:e}")
    } else {
        value.to_string()
    }
}

/// What an INT variable holds, for the error of a value that does not fit.
pub(crate) const INT_RANGE: &str =
    "an INT variable holds a whole number from -2147483648 to 2147483647 (alarm 14096, illegal type conversion)";

/// The INT a REAL converts to on an assignment or a parameter transfer: the
/// value rounded like ROUND (manual 4.1.1.16), or `None` outside the INT range (4.1.1.12).
#[inline]
pub(crate) fn to_int(value: f64) -> Option<f64> {
    // Adding 0.0 turns the -0.0 that -0.4 rounds to into 0.0.
    let whole = value.round() + 0.0;
    (f64::from(i32::MIN)..=f64::from(i32::MAX))
        .contains(&whole)
        .then_some(whole)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_outside_the_real_range_is_no_number_and_messages_stay_short() {
        assert_eq!(real(1e308), Some(1e308));
        assert_eq!(real("1E400".parse().unwrap()), None);
        assert_eq!(show(3000000000.0), "3000000000");
        assert_eq!(show(-2.5), "-2.5");
        assert_eq!(show(0.0), "0");
        assert_eq!(show(1e200), "1e200");
        assert_eq!(show(-1.5e-7), "-1.5e-7");
        assert_eq!(show(f64::INFINITY), "inf");
        assert_eq!(function_fault("POT", &[1e200]).split(' ').next(), Some("POT(1e200)"));
    }

    #[test]
    fn a_zero_divisor_is_a_fault_of_all_three_divisions() {
        for op in [Op::Div, Op::IntDiv, Op::Mod] {
            assert_eq!(apply(op, 100.0, 0.0), Err(Fault::ByZero(op)));
            assert_eq!(apply(op, 0.0, -0.0), Err(Fault::ByZero(op)));
        }
        assert_eq!(apply(Op::Div, 3.0, 4.0), Ok(0.75));
        assert_eq!(apply(Op::IntDiv, 7.0, 4.1), Ok(1.0));
        assert!((apply(Op::Mod, 7.0, 4.1).unwrap() - 2.9).abs() < 1e-12);
    }

    #[test]
    fn a_result_outside_the_real_range_is_a_fault() {
        assert_eq!(apply(Op::Mul, 1e308, 10.0), Err(Fault::NotFinite(Op::Mul)));
        assert_eq!(apply(Op::Add, f64::MAX, f64::MAX), Err(Fault::NotFinite(Op::Add)));
        assert_eq!(apply(Op::Sub, -f64::MAX, f64::MAX), Err(Fault::NotFinite(Op::Sub)));
        assert_eq!(apply(Op::Div, 1e308, 1e-10), Err(Fault::NotFinite(Op::Div)));
        // A huge finite REAL is a legal value.
        assert_eq!(apply(Op::Mul, 1e300, 1e8), Ok(1e308));
    }

    #[test]
    fn a_real_converts_to_the_nearest_int_in_range() {
        assert_eq!(to_int(2.5), Some(3.0));
        assert_eq!(to_int(2.4), Some(2.0));
        assert_eq!(to_int(-2.6), Some(-3.0));
        assert!(to_int(-0.4).is_some_and(|zero| zero == 0.0 && zero.is_sign_positive()));
        assert_eq!(to_int(2147483647.4), Some(2147483647.0));
        assert_eq!(to_int(-2147483648.4), Some(-2147483648.0));
        assert_eq!(to_int(2147483647.5), None);
        assert_eq!(to_int(-2147483649.0), None);
        assert_eq!(to_int(f64::INFINITY), None);
        assert_eq!(to_int(f64::NEG_INFINITY), None);
        assert_eq!(to_int(f64::NAN), None);
    }
}
