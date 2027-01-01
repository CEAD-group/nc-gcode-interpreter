//! Line-level pre-scan of control structures.
//!
//! A PEG parser cannot produce a useful error for an unclosed IF/WHILE/...:
//! it fails at the farthest position it reached — usually the end of the
//! file — with no reference to the opener. Sinumerik NC code is
//! line-oriented and structure keywords can only appear at the start of a
//! block, so a trivial scan can match openers and closers exactly and
//! report the *cause*: "IF on line 2 has no matching ENDIF".
//!
//! The scan is purely a pre-validator run before the real parse; it never
//! accepts anything pest would reject, it only turns the worst class of
//! parse errors into precise ones. It also stays deliberately conservative:
//! keywords are only recognized as the first word of a line (after the
//! optional block number and jump label), which is the only place the
//! grammar allows them.

use crate::errors::ParsingError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Structure {
    If,
    While,
    For,
    Loop,
    Repeat,
}

/// What a structure keyword does to the nesting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StructureWord {
    Open(Structure),
    Else,
    Close(Structure),
}

const ELSE: &str = "ELSE";

impl StructureWord {
    /// The structure keyword `word` (uppercase) is. The openers and closers
    /// of [`Structure`] and `ELSE` are the keywords of this scan; a test
    /// holds them to the keyword rules of the grammar.
    fn of(word: &str) -> Option<Self> {
        if word == ELSE {
            return Some(StructureWord::Else);
        }
        Structure::ALL.into_iter().find_map(|structure| {
            if structure.opener() == word {
                Some(StructureWord::Open(structure))
            } else if structure.closer() == word {
                Some(StructureWord::Close(structure))
            } else {
                None
            }
        })
    }

    /// Whether a line (without its comment) that starts with this keyword
    /// is a structure line. IF with a jump is the one-line conditional jump.
    fn is_structure_line(self, line: &str) -> bool {
        self != StructureWord::Open(Structure::If) || !contains_goto_word(line)
    }
}

impl Structure {
    const ALL: [Structure; 5] = [
        Structure::If,
        Structure::While,
        Structure::For,
        Structure::Loop,
        Structure::Repeat,
    ];

    fn opener(self) -> &'static str {
        match self {
            Structure::If => "IF",
            Structure::While => "WHILE",
            Structure::For => "FOR",
            Structure::Loop => "LOOP",
            Structure::Repeat => "REPEAT",
        }
    }
    fn closer(self) -> &'static str {
        match self {
            Structure::If => "ENDIF",
            Structure::While => "ENDWHILE",
            Structure::For => "ENDFOR",
            Structure::Loop => "ENDLOOP",
            Structure::Repeat => "UNTIL",
        }
    }
}

/// Validate that every IF/WHILE/FOR/LOOP/REPEAT has its matching closer and
/// vice versa. Returns the first structural error with the line that caused
/// it (the opener for a missing closer, the closer for a missing opener).
/// On success, reports whether the program contains any multi-line control
/// structure at all: structure-free programs (all CAM output) qualify for
/// the per-line fast path.
pub fn check_structures(input: &str) -> Result<ProgramShape, ParsingError> {
    // A closer after other content (`X1 ENDIF`) is invisible to the
    // first-word scan, which would blame the opener; name the closer instead.
    // A byte order mark in the code of a line hides a keyword from the scan
    // too, and the opener or closer it leaves unmatched is not the cause.
    scan_structures(input).map_err(|error| {
        byte_order_mark_error(input)
            .or_else(|| misplaced_keyword_error(input))
            .unwrap_or(error)
    })
}

/// The first line of the program with a byte order mark in its code, as a
/// parse error that names the mark.
fn byte_order_mark_error(input: &str) -> Option<ParsingError> {
    input.lines().enumerate().find_map(|(index, line)| {
        let column = crate::interpreter::code_byte_order_mark(line)?;
        Some(ParsingError::ParsingContext {
            line_no: index + 1,
            column: Some(column),
            preview: line.to_string(),
            context: "control structure check".to_string(),
            message: crate::interpreter::byte_order_mark_note(line)?,
        })
    })
}

fn scan_structures(input: &str) -> Result<ProgramShape, ParsingError> {
    let mut stack: Vec<(Structure, usize, String)> = Vec::new();
    let mut has_block_structures = false;

    for (index, raw_line) in input.lines().enumerate() {
        let line_no = index + 1;
        // No comment starts inside the first word or before it, so an ordinary line leaves before the search for one.
        let Some(word) = first_structure_word(raw_line) else {
            continue;
        };
        let line = strip_comment(raw_line);
        if let Some((label, keyword, column)) = labelled_structure_keyword(raw_line) {
            return Err(ParsingError::ParsingContext {
                line_no,
                column: Some(column),
                preview: raw_line.to_string(),
                context: "control structure check".to_string(),
                message: labelled_structure_message(&label, &keyword),
            });
        }
        let Some(keyword) = StructureWord::of(&word).filter(|keyword| keyword.is_structure_line(line)) else {
            continue;
        };
        // Skipping a structure line would change the nesting of the blocks after it.
        if skip_marker_len(line.trim_start()) > 0 {
            return Err(crate::block_check::skipped_structure_error(line_no, raw_line, &word));
        }
        let error = |message: String| {
            Err(ParsingError::UnmatchedStructure {
                line_no,
                preview: raw_line.to_string(),
                message,
            })
        };
        match keyword {
            StructureWord::Open(structure) => {
                has_block_structures = true;
                stack.push((structure, line_no, raw_line.to_string()));
            }
            StructureWord::Else => match stack.last() {
                Some((Structure::If, _, _)) => {}
                Some((open, open_line, _)) => {
                    return error(format!(
                        "ELSE does not belong to an IF: the innermost open structure is {} from line {}",
                        open.opener(),
                        open_line
                    ))
                }
                None => return error("ELSE without a preceding IF".to_string()),
            },
            StructureWord::Close(expected) => match stack.pop() {
                Some((open, _, _)) if open == expected => {}
                Some((open, open_line, _)) => {
                    return error(format!(
                        "{} closes {}, but the innermost open structure is {} from line {} (expected {})",
                        word,
                        expected.opener(),
                        open.opener(),
                        open_line,
                        open.closer()
                    ))
                }
                None => return error(format!("{} without a preceding {}", word, expected.opener())),
            },
        }
    }

    if let Some((open, open_line, open_preview)) = stack.pop() {
        // Report the innermost unclosed structure (the last one opened):
        // with nesting like IF ... WHILE ... <EOF>, the ENDWHILE must come
        // before the ENDIF, so that is the actionable fix.
        return Err(ParsingError::UnmatchedStructure {
            line_no: open_line,
            preview: open_preview,
            message: format!(
                "{} is never closed: no matching {} before the end of the program",
                open.opener(),
                open.closer()
            ),
        });
    }
    Ok(ProgramShape { has_block_structures })
}

/// Result of a successful structure scan.
pub struct ProgramShape {
    /// True when the program contains IF/WHILE/FOR/LOOP/REPEAT blocks
    /// (multi-line structures); false for straight-line programs, which
    /// may still contain labels, jumps and single-line conditional jumps.
    pub has_block_structures: bool,
}

fn strip_comment(line: &str) -> &str {
    match line.find(';') {
        Some(position) => &line[..position],
        None => line,
    }
}

/// The line after the optional block number (N123) and the optional jump
/// label (NAME:), without leading whitespace.
fn skip_block_prefix(line: &str) -> &str {
    split_block_prefix(line).1
}

/// The byte range of the jump label in `line`, if any, and the rest of the
/// line after the block number and label (see skip_block_prefix).
fn split_block_prefix(line: &str) -> (Option<(usize, usize)>, &str) {
    let mut rest = line.trim_start();
    if rest.starts_with('/') {
        rest = rest[skip_marker_len(rest)..].trim_start();
    }

    // optional block number; the grammar's block_number_set is non-atomic,
    // so whitespace may separate the N from its digits ("N 123 IF ...")
    let bytes = rest.as_bytes();
    if bytes.first().is_some_and(|b| *b == b'N' || *b == b'n') {
        let digits_start = 1 + bytes[1..].iter().take_while(|b| b.is_ascii_whitespace()).count();
        let digit_count = bytes[digits_start..].iter().take_while(|b| b.is_ascii_digit()).count();
        if digit_count > 0 {
            rest = rest[digits_start + digit_count..].trim_start();
        }
    }

    // optional jump label: a word directly followed by a colon
    let mut label = None;
    let word_end = word_len(rest);
    if word_end > 0 && rest.as_bytes().get(word_end) == Some(&b':') {
        let start = line.len() - rest.len();
        label = Some((start, start + word_end));
        rest = rest[word_end + 1..].trim_start();
    }
    (label, rest)
}

/// The length of a block skip marker (`/` or `/0` to `/9`) at the start of `text`.
fn skip_marker_len(text: &str) -> usize {
    match text.as_bytes() {
        [b'/', digit, ..] if digit.is_ascii_digit() => 2,
        [b'/', ..] => 1,
        _ => 0,
    }
}

fn word_len(text: &str) -> usize {
    text.bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count()
}

/// The first word of the block, skipping the optional block number (N123)
/// and the optional jump label (NAME:), uppercased. Returns None for lines
/// that cannot start a control structure.
pub(crate) fn first_structure_word(line: &str) -> Option<String> {
    let rest = skip_block_prefix(line);
    let word = &rest[..word_len(rest)];
    // All structure keywords start with I/E/W/F/L/R/U; skip the uppercase
    // allocation for the coordinate-flood lines that dominate real files.
    if !matches!(
        word.as_bytes().first(),
        Some(b'I' | b'i' | b'E' | b'e' | b'W' | b'w' | b'F' | b'f' | b'L' | b'l' | b'R' | b'r' | b'U' | b'u')
    ) {
        return None;
    }
    Some(word.to_uppercase())
}

/// True if the line contains a GOTO-family word (GOTO/GOTOF/GOTOB/GOTOC/
/// GOTOS) as a standalone word: the single-line conditional jump form.
fn contains_goto_word(line: &str) -> bool {
    let upper = line.to_uppercase();
    let bytes = upper.as_bytes();
    let mut search_start = 0;
    while let Some(found) = upper[search_start..].find("GOTO") {
        let start = search_start + found;
        let preceded_ok = start == 0 || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
        let mut end = start + 4;
        // allow the F/B/C/S suffix
        if matches!(bytes.get(end), Some(b'F') | Some(b'B') | Some(b'C') | Some(b'S')) {
            end += 1;
        }
        let followed_ok = !bytes.get(end).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        if preceded_ok && followed_ok {
            return true;
        }
        search_start = start + 4;
    }
    false
}

/// Whether `word` ends a structure body. Such a keyword must start its own
/// block: the grammar rejects one that follows other content on the line (#84).
fn ends_body(word: &str) -> bool {
    matches!(
        StructureWord::of(&word.to_uppercase()),
        Some(StructureWord::Else | StructureWord::Close(_))
    )
}

/// The first ELSE/ENDIF/.../UNTIL word that follows other content in the
/// block, outside strings and the comment, uppercased with its 1-based
/// column. The block number and label may precede it. Error paths only.
pub(crate) fn misplaced_structure_keyword(line: &str) -> Option<(String, usize)> {
    let bytes = line.as_bytes();
    let mut i = line.len() - skip_block_prefix(line).len();
    let mut in_string = false;
    let mut content_seen = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            in_string = b != b'"';
            i += 1;
        } else if b == b';' {
            return None;
        } else if b.is_ascii_alphanumeric() || b == b'_' {
            let start = i;
            i += word_len(&line[i..]);
            let word = &line[start..i];
            if content_seen && ends_body(word) {
                return Some((word.to_uppercase(), start + 1));
            }
            content_seen = true;
        } else {
            in_string = b == b'"';
            content_seen |= !b.is_ascii_whitespace();
            i += 1;
        }
    }
    None
}

/// The label of a block that holds a control-structure keyword (`LB: WHILE
/// R1<3`, `LB: ENDIF`), with the keyword and the label's 1-based column. A
/// conditional jump (`LB: IF R1>0 GOTOB LB`) is no structure and may keep it.
pub(crate) fn labelled_structure_keyword(line: &str) -> Option<(String, String, usize)> {
    let keyword = first_structure_word(line)?;
    StructureWord::of(&keyword).filter(|word| word.is_structure_line(strip_comment(line)))?;
    let (start, end) = split_block_prefix(line).0?;
    Some((line[start..end].to_string(), keyword, start + 1))
}

pub(crate) fn labelled_structure_message(label: &str, keyword: &str) -> String {
    format!(
        "the jump label {label}: is not allowed in a block with {keyword} (a real control raises \
         alarm 12630), so write the label alone in the block before it"
    )
}

pub(crate) fn misplaced_keyword_message(keyword: &str) -> String {
    format!(
        "{keyword} must start its own block: a control-structure keyword cannot follow other \
         content on the same line, so put {keyword} on its own line"
    )
}

/// The first line of the program with a misplaced structure keyword, as a
/// parse error at the keyword's column.
fn misplaced_keyword_error(input: &str) -> Option<ParsingError> {
    input.lines().enumerate().find_map(|(index, line)| {
        misplaced_structure_keyword(line).map(|(keyword, column)| ParsingError::ParsingContext {
            line_no: index + 1,
            column: Some(column),
            preview: line.to_string(),
            context: "control structure check".to_string(),
            message: misplaced_keyword_message(&keyword),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::{first_structure_word, labelled_structure_keyword, misplaced_structure_keyword, Structure, ELSE};

    /// The `^"WORD"` literals of the grammar rule `rule`, up to its closing brace.
    fn grammar_literals(rule: &str) -> Vec<String> {
        let grammar = include_str!("grammar.pest");
        let start = grammar
            .lines()
            .scan(0, |offset, line| {
                let at = *offset;
                *offset += line.len() + 1;
                Some((at, line))
            })
            .find(|(_, line)| {
                line.strip_prefix(rule)
                    .is_some_and(|rest| rest.trim_start().starts_with('='))
            })
            .map(|(at, _)| at)
            .unwrap_or_else(|| panic!("the grammar has no rule {rule}"));
        let body = &grammar[start..];
        let body = &body[..body.find('}').expect("the rule closes")];
        body.split("^\"")
            .skip(1)
            .map(|rest| rest[..rest.find('"').expect("the literal closes")].to_string())
            .collect()
    }

    /// The rules the grammar rule `rule` chooses between.
    fn grammar_choice(rule: &str) -> Vec<String> {
        let grammar = include_str!("grammar.pest");
        let line = grammar
            .lines()
            .find(|line| {
                line.strip_prefix(rule)
                    .is_some_and(|rest| rest.trim_start().starts_with('='))
            })
            .unwrap_or_else(|| panic!("the grammar has no rule {rule}"));
        let body = &line[line.find('{').expect("the rule opens") + 1..line.rfind('}').expect("the rule closes")];
        body.split('|').map(|part| part.trim().to_string()).collect()
    }

    #[test]
    fn the_keywords_of_the_scan_are_those_of_the_grammar() {
        // The grammar, this scan and the line decoder each name the structure keywords.
        let rule_of = |keyword: &str| format!("{}_kw", keyword.to_lowercase());
        let mut heads = Vec::new();
        let mut ends = vec![rule_of(ELSE)];
        assert_eq!(grammar_literals("else_kw"), [ELSE]);
        for structure in Structure::ALL {
            let opener = match structure {
                Structure::If => "if_word".to_string(),
                _ => rule_of(structure.opener()),
            };
            assert_eq!(grammar_literals(&opener), [structure.opener()]);
            assert_eq!(grammar_literals(&rule_of(structure.closer())), [structure.closer()]);
            if structure != Structure::If {
                heads.push(opener);
            }
            ends.push(rule_of(structure.closer()));
        }
        let sorted = |mut names: Vec<String>| {
            names.sort();
            names
        };
        assert_eq!(sorted(grammar_choice("structure_head_kw")), sorted(heads));
        assert_eq!(sorted(grammar_choice("body_end_kw")), sorted(ends));
        assert_eq!(grammar_literals("block_if_kw"), Vec::<String>::new());
        assert_eq!(grammar_literals("if_goto_statement"), Vec::<String>::new());

        let reserved = sorted(grammar_literals("reserved"));
        let decoder = sorted(
            crate::line_driver::RESERVED_WORDS
                .iter()
                .map(|word| word.to_string())
                .collect(),
        );
        assert_eq!(reserved, decoder);
        let keywords = Structure::ALL
            .into_iter()
            .flat_map(|structure| [structure.opener(), structure.closer()])
            .chain([ELSE]);
        for keyword in keywords {
            assert!(reserved.iter().any(|word| word == keyword), "{keyword} is not reserved");
            // The scan skips a line whose first letter starts no keyword.
            assert_eq!(first_structure_word(keyword).as_deref(), Some(keyword));
        }
    }

    #[test]
    fn keyword_after_content_is_misplaced() {
        for (line, keyword, column) in [
            ("X1 ELSE X2", "ELSE", 4),
            ("X1 else", "ELSE", 4),
            ("N10 R1=R1+1 ENDWHILE", "ENDWHILE", 13),
            ("GOTOF LB ENDIF", "ENDIF", 10),
            ("LOOP ENDLOOP", "ENDLOOP", 6),
            ("ELSE ENDIF", "ENDIF", 6),
            ("MSG(\"a\") UNTIL R1>0", "UNTIL", 10),
        ] {
            assert_eq!(
                misplaced_structure_keyword(line),
                Some((keyword.to_string(), column)),
                "{line:?}"
            );
        }
    }

    #[test]
    fn keyword_at_block_start_or_in_text_is_not_misplaced() {
        for line in [
            "ENDIF",
            "  ELSE ; X1 ENDIF",
            "N20 ENDWHILE",
            "N 20 ENDWHILE",
            "LB: ENDIF",
            "N10 LB: ELSE",
            "MSG(\"X1 ELSE\")",
            "X1 ; ELSE",
            "ELSEWHERE=1 ENDIFX=2",
            "WHILE R1<3",
        ] {
            assert_eq!(misplaced_structure_keyword(line), None, "{line:?}");
        }
    }

    #[test]
    fn label_on_structure_line_is_found() {
        for (line, label, keyword, column) in [
            ("LB: WHILE R1<3", "LB", "WHILE", 1),
            ("N10 LB: ENDIF", "LB", "ENDIF", 5),
            ("  Back_1: else ; c", "Back_1", "ELSE", 3),
            ("LB: IF R1>0 ; GOTOF in a comment", "LB", "IF", 1),
        ] {
            assert_eq!(
                labelled_structure_keyword(line),
                Some((label.to_string(), keyword.to_string(), column)),
                "{line:?}"
            );
        }
        for line in [
            "LB: IF R1>0 GOTOB LB",
            "LB: X1",
            "LB:",
            "WHILE R1<3",
            "LB: INDEX(1)",
            "LB: GOTOF ENDE",
        ] {
            assert_eq!(labelled_structure_keyword(line), None, "{line:?}");
        }
    }

    #[test]
    fn first_word_skips_block_number_and_label() {
        assert_eq!(first_structure_word("N10 WHILE R1<3").as_deref(), Some("WHILE"));
        assert_eq!(first_structure_word("n 10 lb: endif").as_deref(), Some("ENDIF"));
        assert_eq!(first_structure_word("UNTIL_X: X1").as_deref(), None);
        assert_eq!(first_structure_word("LB:").as_deref(), None);
        assert_eq!(first_structure_word("X1 ELSE").as_deref(), None);
        // The scan looks for the word before it cuts off the comment.
        for line in [
            "IF;X",
            "N10;IF",
            "N ;1 IF",
            "/;IF",
            "LB;:IF",
            "LB:;IF",
            ";IF",
            "N1 IF R1>0 ; ENDIF",
        ] {
            assert_eq!(
                first_structure_word(line),
                first_structure_word(super::strip_comment(line)),
                "{line}"
            );
        }
    }
}
