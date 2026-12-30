//! The lines of a source and the numbering of blocks across sources (#163),
//! shared by the interpreter (`include_block_ids`) and the source map so both
//! give a line the same `block_id`.

/// The byte ranges of one line: content `start..end` and the start of the
/// next line, after `\n` or `\r\n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineRange {
    pub start: usize,
    pub end: usize,
    pub next: usize,
}

/// The lines of a text, in order. Only `\n` and `\r\n` end a line; text after
/// the last line end is a line only when it is not empty, as `str::lines`
/// counts.
pub struct Lines<'a> {
    bytes: &'a [u8],
    position: usize,
}

/// The lines of `text`. A byte order mark at offset 0 stays outside line 1
/// (#141); anywhere else it is text of its line.
pub fn lines(text: &str) -> Lines<'_> {
    lines_from(text, if text.starts_with('\u{FEFF}') { 3 } else { 0 })
}

/// The lines of `text` from `position` on, which must be the start of a line
/// that [`lines`] yields.
pub fn lines_from(text: &str, position: usize) -> Lines<'_> {
    Lines {
        bytes: text.as_bytes(),
        position,
    }
}

impl Iterator for Lines<'_> {
    type Item = LineRange;

    fn next(&mut self) -> Option<LineRange> {
        let start = self.position;
        if start >= self.bytes.len() {
            return None;
        }
        let range = match self.bytes[start..].iter().position(|&byte| byte == b'\n') {
            Some(offset) => {
                let newline = start + offset;
                let end = if newline > start && self.bytes[newline - 1] == b'\r' {
                    newline - 1
                } else {
                    newline
                };
                LineRange {
                    start,
                    end,
                    next: newline + 1,
                }
            }
            None => LineRange {
                start,
                end: self.bytes.len(),
                next: self.bytes.len(),
            },
        };
        self.position = range.next;
        Some(range)
    }
}

/// The number of lines of `text`.
pub fn line_count(text: &str) -> usize {
    lines(text).count()
}

/// The `block_id` of line 1 of each subprogram, as `(index into subprograms,
/// id)` in id order: the lines of the main program come first, then those of
/// the subprograms by upper-cased name. `subprograms` holds each name with
/// its line count. `None` when the ids do not fit `u32`.
pub fn first_block_ids(main_lines: usize, subprograms: &[(&str, usize)]) -> Option<Vec<(usize, u32)>> {
    let mut order: Vec<(String, usize)> = subprograms
        .iter()
        .enumerate()
        .map(|(index, (name, _))| (name.to_uppercase(), index))
        .collect();
    order.sort();
    let mut next = main_lines;
    let mut first = Vec::with_capacity(order.len());
    for (_, index) in order {
        first.push((index, u32::try_from(next).ok()?));
        next = next.checked_add(subprograms[index].1)?;
    }
    // The last id of the run must fit as well.
    u32::try_from(next).ok()?;
    Some(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranges(text: &str) -> Vec<(usize, usize, usize)> {
        lines(text).map(|r| (r.start, r.end, r.next)).collect()
    }

    #[test]
    fn line_ranges_follow_the_line_ends() {
        assert_eq!(ranges("X1\r\nX2\nX3"), [(0, 2, 4), (4, 6, 7), (7, 9, 9)]);
        assert_eq!(ranges("X1\n\nX2\n"), [(0, 2, 3), (3, 3, 4), (4, 6, 7)]);
        assert_eq!(ranges("X1\r"), [(0, 3, 3)]);
        assert_eq!(ranges(""), []);
    }

    #[test]
    fn a_byte_order_mark_is_skipped_only_at_the_start() {
        assert_eq!(ranges("\u{FEFF}X1\n"), [(3, 5, 6)]);
        assert_eq!(ranges("\u{FEFF}"), []);
        assert_eq!(ranges("\u{FEFF}\n"), [(3, 3, 4)]);
        // Interior and trailing marks are text of their line.
        assert_eq!(ranges("X1\n\u{FEFF}"), [(0, 2, 3), (3, 6, 6)]);
        assert_eq!(ranges("X1\n\u{FEFF}X2\n"), [(0, 2, 3), (3, 8, 9)]);
        assert_eq!(ranges("\u{FEFF}\u{FEFF}X1"), [(3, 8, 8)]);
    }

    #[test]
    fn line_count_is_the_number_of_ranges() {
        // Every text of up to five characters from an alphabet of line ends, a mark and text.
        let alphabet = ["X", "\n", "\r", "\r\n", "\u{FEFF}", " "];
        let mut texts = vec![String::new()];
        for _ in 0..5 {
            let longer: Vec<String> = texts
                .iter()
                .flat_map(|text| alphabet.iter().map(move |piece| format!("{text}{piece}")))
                .collect();
            texts.extend(longer);
            texts.sort();
            texts.dedup();
        }
        for text in &texts {
            let ranges: Vec<LineRange> = lines(text).collect();
            assert_eq!(line_count(text), ranges.len(), "{text:?}");
            // The ranges and their line ends tile the text after a leading mark.
            let mut position = if text.starts_with('\u{FEFF}') { 3 } else { 0 };
            for range in &ranges {
                assert_eq!(range.start, position, "{text:?}");
                assert!(range.start <= range.end && range.end <= range.next, "{text:?}");
                assert!(matches!(&text[range.end..range.next], "" | "\n" | "\r\n"), "{text:?}");
                position = range.next;
            }
            assert_eq!(position, text.len(), "{text:?}");
            // Resuming at any line start gives the same lines.
            for (index, range) in ranges.iter().enumerate() {
                let rest: Vec<LineRange> = lines_from(text, range.start).collect();
                assert_eq!(rest, ranges[index..], "{text:?}");
            }
        }
    }

    #[test]
    fn subprograms_are_numbered_after_the_main_program_by_name() {
        let first = first_block_ids(3, &[("zeta", 3), ("Alpha", 2)]).unwrap();
        assert_eq!(first, [(1, 3), (0, 5)]);
        assert_eq!(first_block_ids(0, &[]).unwrap(), []);
        assert!(first_block_ids(u32::MAX as usize, &[("A", 1)]).is_none());
    }
}
