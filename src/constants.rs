//! System variables that hold a constant. They are read like a variable and
//! are none: no program, input or provider can set them.

/// Every system variable the list manual "System variables" (04/2026)
/// describes as a constant: its one value, which is also its minimum and maximum.
const CONSTANTS: &[(&str, f64)] = &[
    // With the digits of the manual; the control's own value may have more.
    ("$PI", 3.1415927),
];

/// The value of the constant `name` (uppercase, without an index).
#[inline]
pub(crate) fn value(name: &str) -> Option<f64> {
    if !name.starts_with('$') {
        return None;
    }
    CONSTANTS
        .iter()
        .find(|(constant, _)| *constant == name)
        .map(|(_, value)| *value)
}
