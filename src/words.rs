//! Word rules of a block: its words are separated by blanks (#140), and a
//! bare word that is called is a registered subprogram or a valid name.
//!
//! The grammar decides which text is one word (`unseparated_words` and the
//! word boundaries of `value`, `g_command` and `m_command`). A word that
//! tokenises as a name reaches the call rule, which knows the registered
//! subprograms and applies the name rule here. This module holds that rule
//! and the errors, so every path refuses a block with the same message.

use crate::errors::ParsingError;

/// A name that can be called without being registered: its first two
/// characters are letters or underscores (manual 3.15.5), or it is an L
/// number (`L100`).
pub(crate) fn is_callable_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    let starts_like_a_name = bytes.len() >= 2 && bytes[..2].iter().all(|b| b.is_ascii_alphabetic() || *b == b'_');
    let is_l_number =
        bytes.len() >= 2 && bytes[0].eq_ignore_ascii_case(&b'L') && bytes[1..].iter().all(u8::is_ascii_digit);
    starts_like_a_name || is_l_number
}

/// Whether `name` reads as two or more DIN words written together (`N10G55`,
/// `M3S1000`, `X1EX3Y2`): groups of letters and digits, the first group
/// with a single address letter.
fn is_word_run(name: &str) -> bool {
    let bytes = name.as_bytes();
    let mut i = 0;
    let mut words = 0;
    while i < bytes.len() {
        let letters = bytes[i..].iter().take_while(|b| b.is_ascii_alphabetic()).count();
        let digits = bytes[i + letters..].iter().take_while(|b| b.is_ascii_digit()).count();
        if letters == 0 || digits == 0 || (words == 0 && letters != 1) {
            return false;
        }
        i += letters + digits;
        words += 1;
    }
    words >= 2
}

/// Whether `name` looks like an axis word with a typo: a letter, a digit and
/// a later letter (`Y2O` for `Y20`).
fn looks_like_mistyped_axis_word(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1].is_ascii_digit()
        && bytes[2..].iter().any(u8::is_ascii_alphabetic)
}

const SEPARATE_HINT: &str = "The words of a block must be separated by a space (N10 G55 instead of N10G55). \
                             Words written together are not split: how the controller reads them has not been \
                             verified on a machine.";

/// The error for words written without a blank between them (#140).
pub(crate) fn unseparated_words_error(word: &str, line_no: usize, preview: String) -> ParsingError {
    ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("The word '{word}'"),
        hint: SEPARATE_HINT.to_string(),
    }
}

/// Whether `name` starts with a complete DIN word: an address letter and a
/// digit (`M30B`, `X10Y`, `N10G55`). Such a name is never a valid one.
pub(crate) fn starts_with_a_din_word(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1].is_ascii_digit()
}

/// Whether something follows the digits of the DIN word `name` starts with
/// (`M2X`, `M3_`, `X10Y`, `N10G55`): only then are words written together.
pub(crate) fn runs_past_a_din_word(name: &str) -> bool {
    starts_with_a_din_word(name) && name[1..].bytes().any(|b| !b.is_ascii_digit())
}

/// What a name that is no valid name is used as.
#[derive(Clone, Copy)]
pub(crate) enum NameUse {
    /// A bare word, called unless a subprogram of that name is registered.
    Call,
    /// The target of an assignment that nothing declares and that starts with a DIN word.
    Assignment,
}

/// The error for `name`, written as `word`, that is no valid name and that
/// nothing registers or declares. Reading it as a name would silently drop
/// the words it stands for (`N10G55`, `M30B=-2`, `Y2O`).
pub(crate) fn invalid_name_error(
    name: &str,
    word: &str,
    used_as: NameUse,
    line_no: usize,
    preview: String,
) -> ParsingError {
    let not_a_name = match used_as {
        NameUse::Call => {
            "neither a registered subprogram nor a valid name, which starts with two letters or underscores \
             (manual 3.15.5) or is an L number (L100)"
        }
        NameUse::Assignment => {
            "neither a declared variable nor a valid name, which starts with two letters or underscores \
             (manual 3.15.5)"
        }
    };
    let hint = if !runs_past_a_din_word(name) {
        format!("It is {not_a_name}.")
    } else if looks_like_mistyped_axis_word(name) && !is_word_run(name) {
        format!(
            "{SEPARATE_HINT} As one word it is {not_a_name}. If it is an axis word with a typo, correct it \
             (Y20 instead of Y2O)."
        )
    } else {
        format!("{SEPARATE_HINT} As one word it is {not_a_name}.")
    };
    ParsingError::UnsupportedStatement {
        line_no,
        preview,
        statement: format!("The word '{word}'"),
        hint,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callable_names_start_with_two_letters_or_underscores() {
        for name in ["AB12C", "MY_SUB", "_PART1", "__X", "L100", "l7", "CYCLE800", "E_ON"] {
            assert!(is_callable_name(name), "{name}");
        }
        for name in ["N10G55", "X10Y20", "Y2O", "R10", "X", "A1B", "L10A", "L", "_1"] {
            assert!(!is_callable_name(name), "{name}");
        }
    }

    #[test]
    fn word_runs_are_told_from_typos() {
        for name in ["N10G55", "N20G1X3", "M3S1000", "X1EX3Y2", "L100P3", "g1x10"] {
            assert!(is_word_run(name), "{name}");
        }
        for name in ["Y2O", "X1Y", "R10", "AB12C3", "X"] {
            assert!(!is_word_run(name), "{name}");
        }
        for name in ["M2X", "M3_", "X10Y", "N10G55", "Y2O"] {
            assert!(runs_past_a_din_word(name), "{name}");
        }
        for name in ["R10", "Q7", "L1", "X", "_1", "AB1C"] {
            assert!(!runs_past_a_din_word(name), "{name}");
        }
        assert!(looks_like_mistyped_axis_word("Y2O"));
        assert!(!looks_like_mistyped_axis_word("R10"));
    }
}
