//! Synchronized actions (NC programming manual 4.18, Synchronized Actions
//! function manual 4.1): `[ID=<n> | IDS=<n>] [WHEN | WHENEVER | FROM | EVERY
//! [<G code>] <condition>] DO [<G code>] <actions> [ELSE [<G code>] <actions>]`.
//! The control runs the actions in the interpolation cycle, next to the
//! blocks that follow, so the interpreter skips the block as a whole, records
//! its text in the row and says so once per run.

use std::collections::HashSet;

/// The words of the actions that move an axis given as their index: POS and
/// POSA (function manual 4.7.8), MOV (4.7.11) and the overlaid movement
/// `$AA_OFF` (4.3.17).
const AXIS_MOVES: &[&str] = &["POS", "POSA", "MOV", "$AA_OFF"];

/// What is wrong with the form of the action, or its actions: the text after `DO`.
pub(crate) fn actions_of<'t>(keyword: &str, after_keyword: &'t str) -> Result<&'t str, &'static str> {
    let actions = if keyword.eq_ignore_ascii_case("DO") {
        after_keyword
    } else {
        let at = Words::new(after_keyword)
            .find(|word| word.depth == 0 && word.text.eq_ignore_ascii_case("DO"))
            .ok_or("without DO")?;
        if after_keyword[..at.start].trim().is_empty() {
            return Err("without a condition");
        }
        &after_keyword[at.start + at.text.len()..]
    };
    if actions.trim().is_empty() {
        return Err("without an action after DO");
    }
    Ok(actions)
}

/// The words in `actions` that move an axis, as written but in upper case:
/// `POS[X]`, `$AA_OFF[E]`, or the name of an axis word.
pub(crate) fn axis_moves(actions: &str, is_axis: impl Fn(&str) -> bool) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for word in Words::new(actions).filter(|word| word.depth == 0 && !word.operand) {
        let name = word.text.to_ascii_uppercase();
        let rest = actions[word.start + word.text.len()..].trim_start();
        let moved = if AXIS_MOVES.contains(&name.as_str()) {
            rest.strip_prefix('[')
                .and_then(|rest| rest.split_once(']'))
                .filter(|(_, rest)| assigns(rest))
                .map(|(axis, _)| format!("{name}[{}]", axis.trim().to_ascii_uppercase()))
        } else if is_axis(&name) {
            (assigns(rest) || rest.starts_with(|c: char| c.is_ascii_digit() || matches!(c, '+' | '-' | '.')))
                .then_some(name)
        } else {
            // `X5`: a one-letter axis and its value.
            let letter = &name[..1];
            (name.len() > 1 && name[1..].bytes().all(|b| b.is_ascii_digit()) && is_axis(letter))
                .then(|| letter.to_string())
        };
        found.extend(moved.filter(|moved| !found.contains(moved)));
    }
    found
}

fn assigns(rest: &str) -> bool {
    rest.trim_start()
        .strip_prefix('=')
        .is_some_and(|rest| !rest.starts_with('='))
}

struct Word<'t> {
    text: &'t str,
    start: usize,
    /// How many brackets are open around the word.
    depth: usize,
    /// The word follows an operator, so it is read.
    operand: bool,
}

/// The names in a text, without those in strings and in numbers (`1EX3`).
struct Words<'t> {
    text: &'t str,
    at: usize,
    depth: usize,
    last: u8,
}

impl<'t> Words<'t> {
    fn new(text: &'t str) -> Self {
        Words {
            text,
            at: 0,
            depth: 0,
            last: b' ',
        }
    }
}

impl<'t> Iterator for Words<'t> {
    type Item = Word<'t>;

    fn next(&mut self) -> Option<Word<'t>> {
        let bytes = self.text.as_bytes();
        while let Some(&byte) = bytes.get(self.at) {
            let start = self.at;
            let before = self.last;
            if !byte.is_ascii_whitespace() {
                self.last = byte;
            }
            match byte {
                b'"' => {
                    let closing = bytes[start + 1..].iter().position(|&b| b == b'"');
                    self.at = closing.map_or(bytes.len(), |length| start + length + 2);
                }
                b'(' | b'[' => {
                    self.depth += 1;
                    self.at += 1;
                }
                b')' | b']' => {
                    self.depth = self.depth.saturating_sub(1);
                    self.at += 1;
                }
                b'$' | b'_' | b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' => {
                    let length = bytes[start..]
                        .iter()
                        .take_while(|b| matches!(b, b'$' | b'_') || b.is_ascii_alphanumeric())
                        .count();
                    self.at += length;
                    if !byte.is_ascii_digit() {
                        return Some(Word {
                            text: &self.text[start..self.at],
                            start,
                            depth: self.depth,
                            operand: matches!(before, b'=' | b'+' | b'-' | b'*' | b'/' | b'<' | b'>' | b','),
                        });
                    }
                }
                _ => self.at += 1,
            }
        }
        None
    }
}

/// The synchronized actions a run skipped, for its one warning.
#[derive(Debug, Clone, Default)]
pub struct SkippedActions {
    /// Each skipped line once, however often it was reached: the subprogram path (empty in the main program) and the line.
    lines: HashSet<(String, usize)>,
    first: Option<Place>,
    /// How many of the lines move an axis, the first of them, and the words that do.
    moving: usize,
    first_moving: Option<Place>,
    moves: Vec<String>,
}

/// A skipped line: the line of the main program, and the subprogram line behind it.
#[derive(Debug, Clone)]
struct Place {
    main_line: usize,
    body: Option<(String, usize)>,
}

impl std::fmt::Display for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match &self.body {
            Some((path, line)) => write!(f, "line {line} of subprogram {path}"),
            None => write!(f, "line {}", self.main_line),
        }
    }
}

impl SkippedActions {
    /// Count the action on `line` of the subprogram `call` names with the line that calls it, or of the main program.
    pub(crate) fn add(&mut self, call: Option<(&str, usize)>, line: usize, moves: impl FnOnce() -> Vec<String>) {
        let path = call.map_or("", |(path, _)| path);
        if !self.lines.insert((path.to_string(), line)) {
            return;
        }
        let place = Place {
            main_line: call.map_or(line, |(_, main_line)| main_line),
            body: call.map(|(path, _)| (path.to_string(), line)),
        };
        let moves = moves();
        if !moves.is_empty() {
            self.moving += 1;
            self.first_moving.get_or_insert_with(|| place.clone());
            for word in moves {
                if !self.moves.contains(&word) {
                    self.moves.push(word);
                }
            }
        }
        self.first.get_or_insert(place);
    }

    /// The warning of the run, or `None` when it skipped no action.
    pub(crate) fn warning(&self) -> Option<String> {
        let first = self.first.as_ref()?;
        let mut text = format!(
            "Warning [line {}]: synchronized actions are not simulated: ",
            first.main_line
        );
        text += &match self.lines.len() {
            1 => format!("1 block is skipped, on {first}"),
            lines => format!("{lines} blocks are skipped, the first on {first}"),
        };
        if let Some(place) = &self.first_moving {
            let moves = self.moves.join(", ");
            text += &match (self.moving, self.lines.len()) {
                (1, 1) => format!(". It moves an axis ({moves})"),
                (1, _) => format!(". 1 of them moves an axis ({moves}), on {place}"),
                (moving, _) => format!(". {moving} of them move an axis ({moves}), the first on {place}"),
            };
            text += ", so the machine can follow another path than the simulation";
        }
        Some(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moves(actions: &str) -> Vec<String> {
        axis_moves(actions, |name| ["X", "Y", "E", "ELX"].contains(&name))
    }

    #[test]
    fn the_actions_follow_do_outside_brackets_and_strings() {
        assert_eq!(actions_of("DO", " M8"), Ok(" M8"));
        assert_eq!(
            actions_of("when", " G710 ($AA_IM[X]>5) AND (R1==1) do M8 ELSE M9"),
            Ok(" M8 ELSE M9")
        );
        assert_eq!(actions_of("EVERY", " NAME==\" DO \" DO M8"), Ok(" M8"));
        assert_eq!(actions_of("WHENEVER", " $R1==1"), Err("without DO"));
        assert_eq!(actions_of("FROM", " DO M8"), Err("without a condition"));
        assert_eq!(actions_of("WHEN", " TRUE DO "), Err("without an action after DO"));
        assert_eq!(actions_of("DO", ""), Err("without an action after DO"));
    }

    #[test]
    fn only_words_that_move_an_axis_are_named() {
        assert_eq!(moves("POS[X]=IC(10) FA[X]=200 POS[u] = 5"), ["POS[X]", "POS[U]"]);
        assert_eq!(moves("$R1=1 ELSE MOV[Y]=-1 POSA[X]=3"), ["MOV[Y]", "POSA[X]"]);
        assert_eq!(moves("$AA_OFF[E]=$AA_OFF[E]+$AA_OFF[X]*1EX3"), ["$AA_OFF[E]"]);
        assert_eq!(moves("G710 X5 Y=3 elx=2 E-1 X6"), ["X", "Y", "ELX", "E"]);
        for none in [
            "$R1=$AA_IM[X] $R2=POT($R1) M3 S1000 M1=3 F200",
            "$A_DBR[4]=$AA_OFF[X] $R1=($AA_OFF[X]==5)",
            "SETAL(65000,\"X=5 POS[X]=5\") ACC[X]=50 $AA_OVR[X]=0",
        ] {
            assert!(moves(none).is_empty(), "{none}: {:?}", moves(none));
        }
    }

    #[test]
    fn the_warning_counts_lines_and_names_moves_apart() {
        let mut skipped = SkippedActions::default();
        assert_eq!(skipped.warning(), None);
        for line in [4, 7, 4] {
            skipped.add(None, line, Vec::new);
        }
        let start =
            "Warning [line 4]: synchronized actions are not simulated: 2 blocks are skipped, the first on line 4";
        assert_eq!(skipped.warning().as_deref(), Some(start));
        skipped.add(Some(("FOO", 9)), 4, || vec!["POS[X]".to_string()]);
        let text = skipped.warning().unwrap();
        assert!(
            text.contains(". 1 of them moves an axis (POS[X]), on line 4 of subprogram FOO, so the machine"),
            "{text}"
        );
    }
}
