//! Names that hold a constant. They are read like a variable and are none:
//! no program, input or provider can set them.

use crate::keyword_list;

/// The logical constants, and every system variable the list manual "System
/// variables" (04/2026) describes as a constant: its one value, which is
/// also its minimum and maximum.
const CONSTANTS: [(&str, f64); 3] = [
    ("TRUE", 1.0),
    ("FALSE", 0.0),
    // With the digits of the manual; the control's own value may have more.
    ("$PI", 3.1415927),
];

const LENGTHS: u64 = {
    let mut set = 0;
    let mut i = 0;
    while i < CONSTANTS.len() {
        set |= keyword_list::lengths(&[CONSTANTS[i].0]);
        i += 1;
    }
    set
};

/// The value of the constant `name` (without an index), in any case.
#[inline]
pub(crate) fn value(name: &str) -> Option<f64> {
    if !keyword_list::admits(LENGTHS, name) {
        return None;
    }
    CONSTANTS
        .iter()
        .find(|(constant, _)| constant.eq_ignore_ascii_case(name))
        .map(|(_, value)| *value)
}
