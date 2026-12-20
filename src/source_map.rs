//! Source map (#163): the byte ranges of every block and word of a program,
//! from a parse without execution.
//!
//! Each line is parsed on its own with the `source_line` rule, so an error
//! stays on its line and large programs are mapped in parallel. The map uses
//! the grammar for every line; the fast line decoder is kept equal to the
//! grammar by the differential tests of `line_driver`, so the words here are
//! the words execution sees.

use crate::types::{NCParser, Rule};
use pest::iterators::Pair;
use pest::Parser;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;

/// Lines per parallel work item.
const CHUNK_LINES: usize = 2048;

/// The byte ranges of one line: content `start..end` and the start of the
/// next line, after `\n` or `\r\n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineRange {
    pub start: usize,
    pub end: usize,
    pub next: usize,
}

/// The lines of `text`. Only `\n` and `\r\n` end a line; text after the last
/// line end is a line only when it is not empty, as `str::lines` counts.
/// A leading byte order mark stays outside line 1 (#141).
pub fn line_ranges(text: &str) -> Vec<LineRange> {
    let bytes = text.as_bytes();
    let mut start = if text.starts_with('\u{FEFF}') { 3 } else { 0 };
    let mut ranges = Vec::new();
    while start < bytes.len() {
        match memchr_newline(&bytes[start..]) {
            Some(offset) => {
                let newline = start + offset;
                let end = if newline > start && bytes[newline - 1] == b'\r' {
                    newline - 1
                } else {
                    newline
                };
                ranges.push(LineRange {
                    start,
                    end,
                    next: newline + 1,
                });
                start = newline + 1;
            }
            None => {
                ranges.push(LineRange {
                    start,
                    end: bytes.len(),
                    next: bytes.len(),
                });
                break;
            }
        }
    }
    ranges
}

fn memchr_newline(bytes: &[u8]) -> Option<usize> {
    bytes.iter().position(|&b| b == b'\n')
}

/// The number of lines of `text`, as [`line_ranges`] counts them.
pub fn line_count(text: &str) -> usize {
    let newlines = text.bytes().filter(|&b| b == b'\n').count();
    let tail = text.rsplit_once('\n').map_or(text, |(_, tail)| tail);
    let bom_only = tail == "\u{FEFF}";
    newlines + usize::from(!tail.is_empty() && !bom_only)
}

/// Where each source's blocks start in the `block_id` numbering: the main
/// program first, then the subprograms by upper-cased name.
#[derive(Clone, Debug, Default)]
pub struct BlockIndex {
    /// Subprogram name, upper-cased, to the id of its line 1.
    pub subprogram_offsets: HashMap<String, u32>,
}

impl BlockIndex {
    /// The index for a main program and its subprograms, with the source
    /// order: `""` for the main program, then the subprogram names as passed.
    pub fn new<'a>(main: &str, subprograms: impl IntoIterator<Item = (&'a str, &'a str)>) -> (Self, Vec<Source<'a>>) {
        let mut sources: Vec<(String, &'a str, &'a str)> = subprograms
            .into_iter()
            .map(|(name, text)| (name.to_uppercase(), name, text))
            .collect();
        sources.sort_by(|a, b| a.0.cmp(&b.0));
        let mut offset = line_count(main) as u32;
        let mut subprogram_offsets = HashMap::new();
        let mut ordered = Vec::with_capacity(sources.len());
        for (upper, name, text) in sources {
            subprogram_offsets.insert(upper, offset);
            ordered.push(Source {
                name,
                text,
                first_block: offset,
            });
            offset += line_count(text) as u32;
        }
        (BlockIndex { subprogram_offsets }, ordered)
    }

    /// The block id of `line` (1-based) of the main program.
    pub fn main_block(&self, line: usize) -> Option<u32> {
        line.checked_sub(1).map(|index| index as u32)
    }

    /// The block id of `line` (1-based) of the innermost subprogram of a call
    /// path (`OUTER/INNER`).
    pub fn subprogram_block(&self, path: &str, line: usize) -> Option<u32> {
        let name = path.rsplit('/').next().unwrap_or(path).to_uppercase();
        let offset = self.subprogram_offsets.get(&name)?;
        Some(offset + line.checked_sub(1)? as u32)
    }
}

/// A subprogram text with the id of its first block.
pub struct Source<'a> {
    pub name: &'a str,
    pub text: &'a str,
    pub first_block: u32,
}

/// Block kinds, by code. The Python package casts the codes to an Enum in this order.
pub const BLOCK_KINDS: [&str; 7] = [
    "statement",
    "comment",
    "blank",
    "structure",
    "definition",
    "proc",
    "unparsed",
];

/// Word kinds, by code. The Python package casts the codes to an Enum in this order.
pub const WORD_KINDS: [&str; 16] = [
    "skip",
    "block_number",
    "label",
    "g_command",
    "m_code",
    "address",
    "assignment",
    "call",
    "frame",
    "definition",
    "declaration",
    "control",
    "jump",
    "jump_target",
    "string",
    "comment",
];

fn code(kinds: &[&str], kind: &str) -> u8 {
    kinds.iter().position(|k| *k == kind).expect("a listed kind") as u8
}

/// Nullable strings in one buffer, laid out as an Arrow large string column.
#[derive(Debug)]
pub struct Strings {
    pub values: String,
    pub offsets: Vec<i64>,
    pub valid: Vec<bool>,
}

impl Default for Strings {
    fn default() -> Self {
        Strings {
            values: String::new(),
            offsets: vec![0],
            valid: Vec::new(),
        }
    }
}

impl Strings {
    fn push(&mut self, value: Option<&str>) {
        self.values.push_str(value.unwrap_or(""));
        self.offsets.push(self.values.len() as i64);
        self.valid.push(value.is_some());
    }

    fn append(&mut self, other: Strings) {
        let shift = self.values.len() as i64;
        self.values.push_str(&other.values);
        self.offsets.extend(other.offsets[1..].iter().map(|o| o + shift));
        self.valid.extend(other.valid);
    }
}

/// The blocks table, one entry per mapped line.
#[derive(Default, Debug)]
pub struct Blocks {
    pub block_id: Vec<u32>,
    /// Index into [`SourceMap::sources`].
    pub source: Vec<u32>,
    pub line: Vec<u32>,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    pub next: Vec<u64>,
    /// Index into [`BLOCK_KINDS`].
    pub kind: Vec<u8>,
    pub diagnostic: Vec<Option<String>>,
}

/// The words table, in block order and within a block in source order.
#[derive(Default, Debug)]
pub struct Words {
    pub block_id: Vec<u32>,
    pub word: Vec<u32>,
    pub parent: Vec<Option<u32>>,
    /// Index into [`WORD_KINDS`].
    pub kind: Vec<u8>,
    pub address: Strings,
    pub group: Vec<Option<&'static str>>,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    pub name_start: Vec<Option<u64>>,
    pub name_end: Vec<Option<u64>>,
    pub index_start: Vec<Option<u64>>,
    pub index_end: Vec<Option<u64>>,
    pub value_start: Vec<Option<u64>>,
    pub value_end: Vec<Option<u64>>,
}

#[derive(Default, Debug)]
pub struct SourceMap {
    /// Source names: `""` for the main program, then the subprograms as passed.
    pub sources: Vec<String>,
    pub blocks: Blocks,
    pub words: Words,
}

impl SourceMap {
    /// Append a map of later blocks of the same sources.
    fn append(&mut self, other: SourceMap) {
        let (b, o) = (&mut self.blocks, other.blocks);
        b.block_id.extend(o.block_id);
        b.source.extend(o.source);
        b.line.extend(o.line);
        b.start.extend(o.start);
        b.end.extend(o.end);
        b.next.extend(o.next);
        b.kind.extend(o.kind);
        b.diagnostic.extend(o.diagnostic);
        let (w, o) = (&mut self.words, other.words);
        w.block_id.extend(o.block_id);
        w.word.extend(o.word);
        w.parent.extend(o.parent);
        w.kind.extend(o.kind);
        w.address.append(o.address);
        w.group.extend(o.group);
        w.start.extend(o.start);
        w.end.extend(o.end);
        w.name_start.extend(o.name_start);
        w.name_end.extend(o.name_end);
        w.index_start.extend(o.index_start);
        w.index_end.extend(o.index_end);
        w.value_start.extend(o.value_start);
        w.value_end.extend(o.value_end);
    }
}

/// Map the main program and its subprograms. With `lines` (1-based,
/// inclusive) only those main-program lines are mapped, with the ids a full
/// map gives them.
pub fn source_map(main: &str, subprograms: &[(String, String)], lines: Option<(usize, usize)>) -> SourceMap {
    let (_, sources) = BlockIndex::new(main, subprograms.iter().map(|(n, t)| (n.as_str(), t.as_str())));
    let mut map = SourceMap {
        sources: std::iter::once(String::new())
            .chain(sources.iter().map(|s| s.name.to_string()))
            .collect(),
        ..Default::default()
    };
    let main_lines = line_ranges(main);
    let selected: Range<usize> = match lines {
        Some((first, last)) => {
            let first = first.max(1) - 1;
            let last = last.min(main_lines.len());
            first.min(last)..last
        }
        None => 0..main_lines.len(),
    };
    map_source(&mut map, 0, main, &main_lines[selected.clone()], selected.start, 0);
    if lines.is_none() {
        for (index, source) in sources.iter().enumerate() {
            let ranges = line_ranges(source.text);
            map_source(&mut map, index as u32 + 1, source.text, &ranges, 0, source.first_block);
        }
    }
    map
}

/// Map `ranges`, whose first entry is the 0-based line `first_line` of
/// source `source`, whose line 1 has the id `first_block`.
fn map_source(map: &mut SourceMap, source: u32, text: &str, ranges: &[LineRange], first_line: usize, first_block: u32) {
    let map_chunk = |(chunk_index, chunk): (usize, &[LineRange])| -> SourceMap {
        let mut part = SourceMap::default();
        for (offset, range) in chunk.iter().enumerate() {
            let line_index = first_line + chunk_index * CHUNK_LINES + offset;
            let mapped = map_line(&text[range.start..range.end]);
            push_line(
                &mut part,
                text,
                source,
                first_block + line_index as u32,
                line_index + 1,
                range,
                mapped,
            );
        }
        part
    };
    let parts: Vec<SourceMap> = if ranges.len() > CHUNK_LINES {
        ranges.par_chunks(CHUNK_LINES).enumerate().map(map_chunk).collect()
    } else {
        vec![map_chunk((0, ranges))]
    };
    for part in parts {
        map.append(part);
    }
}

fn push_line(
    map: &mut SourceMap,
    text: &str,
    source: u32,
    block_id: u32,
    line: usize,
    range: &LineRange,
    mapped: MappedLine,
) {
    let blocks = &mut map.blocks;
    blocks.block_id.push(block_id);
    blocks.source.push(source);
    blocks.line.push(line as u32);
    blocks.start.push(range.start as u64);
    blocks.end.push(range.end as u64);
    blocks.next.push(range.next as u64);
    blocks.kind.push(code(&BLOCK_KINDS, mapped.kind));
    blocks.diagnostic.push(mapped.diagnostic);
    let base = range.start;
    let at = |r: &Option<Range<usize>>| r.as_ref().map(|r| ((base + r.start) as u64, (base + r.end) as u64));
    let words = &mut map.words;
    for (index, word) in mapped.words.into_iter().enumerate() {
        words.block_id.push(block_id);
        words.word.push(index as u32);
        words.parent.push(word.parent);
        words.kind.push(code(&WORD_KINDS, word.kind));
        words
            .address
            .push(word.name.as_ref().map(|r| &text[base + r.start..base + r.end]));
        words.group.push(word.group);
        words.start.push((base + word.span.start) as u64);
        words.end.push((base + word.span.end) as u64);
        let (name, index, value) = (at(&word.name), at(&word.index), at(&word.value));
        words.name_start.push(name.map(|r| r.0));
        words.name_end.push(name.map(|r| r.1));
        words.index_start.push(index.map(|r| r.0));
        words.index_end.push(index.map(|r| r.1));
        words.value_start.push(value.map(|r| r.0));
        words.value_end.push(value.map(|r| r.1));
    }
}

/// A word of one line, with ranges relative to the line start.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub parent: Option<u32>,
    pub kind: &'static str,
    pub group: Option<&'static str>,
    pub span: Range<usize>,
    pub name: Option<Range<usize>>,
    pub index: Option<Range<usize>>,
    pub value: Option<Range<usize>>,
}

/// One mapped line.
#[derive(Debug, Clone, PartialEq)]
pub struct MappedLine {
    pub kind: &'static str,
    pub diagnostic: Option<String>,
    pub words: Vec<Word>,
}

/// Map one line (without its terminator).
pub fn map_line(line: &str) -> MappedLine {
    if line.trim_matches([' ', '\t']).is_empty() {
        return MappedLine {
            kind: "blank",
            diagnostic: None,
            words: Vec::new(),
        };
    }
    let parsed = match NCParser::parse(Rule::source_line, line) {
        Ok(mut pairs) => pairs.next().expect("source_line"),
        Err(error) => return unparsed(crate::interpreter::describe_parse_error(&error)),
    };
    let mut walker = Walker {
        line,
        words: Vec::new(),
        kind: "statement",
        refused: None,
    };
    let mut skipped = false;
    for pair in parsed.into_inner() {
        match pair.as_rule() {
            Rule::skip_marker => {
                skipped = true;
                let span = pair_range(&pair);
                let value = (span.len() > 1).then(|| span.start + 1..span.end);
                walker.push(
                    None,
                    "skip",
                    span.clone(),
                    Some(span.start..span.start + 1),
                    None,
                    value,
                );
            }
            Rule::structure_line => {
                walker.kind = "structure";
                walker.structure_line(pair);
            }
            Rule::block => walker.block(pair),
            _ => {}
        }
    }
    if let Some(diagnostic) = walker.refused {
        return unparsed(diagnostic);
    }
    let kind = if walker.words.iter().all(|w| w.kind == "comment" || w.kind == "skip") && walker.kind == "statement" {
        "comment"
    } else {
        walker.kind
    };
    MappedLine {
        kind,
        diagnostic: skipped.then(|| crate::interpreter::SKIP_MARKER_MESSAGE.to_string()),
        words: walker.words,
    }
}

fn unparsed(diagnostic: String) -> MappedLine {
    MappedLine {
        kind: "unparsed",
        diagnostic: Some(diagnostic),
        words: Vec::new(),
    }
}

/// A pair's byte range, without the trailing whitespace pest keeps when an
/// optional element after it was tried.
fn pair_range(pair: &Pair<Rule>) -> Range<usize> {
    let span = pair.as_span();
    let trimmed = span.as_str().trim_end_matches([' ', '\t']);
    span.start()..span.start() + trimmed.len()
}

struct Walker<'l> {
    line: &'l str,
    words: Vec<Word>,
    kind: &'static str,
    /// Why the interpreter refuses the line, when the grammar accepts it.
    refused: Option<String>,
}

impl Walker<'_> {
    /// Append a word and return its index.
    fn push(
        &mut self,
        parent: Option<u32>,
        kind: &'static str,
        span: Range<usize>,
        name: Option<Range<usize>>,
        index: Option<Range<usize>>,
        value: Option<Range<usize>>,
    ) -> u32 {
        self.words.push(Word {
            parent,
            kind,
            group: None,
            span,
            name,
            index,
            value,
        });
        (self.words.len() - 1) as u32
    }

    fn block(&mut self, block: Pair<Rule>) {
        for pair in block.into_inner() {
            match pair.as_rule() {
                Rule::block_number => self.block_number(&pair),
                Rule::label_def => {
                    let name = pair.clone().into_inner().next().map(|p| pair_range(&p));
                    self.push(None, "label", pair_range(&pair), name, None, None);
                }
                Rule::comment => self.comment(&pair),
                Rule::statement => {
                    if let Some(inner) = pair.into_inner().next() {
                        self.statement(inner, None);
                    }
                }
                Rule::frame_op => self.frame(pair),
                Rule::definition => {
                    self.kind = "definition";
                    self.definition(pair);
                }
                Rule::proc_header | Rule::extern_decl | Rule::redef_decl => {
                    self.kind = if pair.as_rule() == Rule::proc_header {
                        "proc"
                    } else {
                        "definition"
                    };
                    let span = pair_range(&pair);
                    let mut inner = pair.into_inner();
                    let keyword = inner.next().map(|p| pair_range(&p));
                    let value = keyword
                        .as_ref()
                        .and_then(|k| self.rest_after(k.end, span.end))
                        .filter(|v| !v.is_empty());
                    self.push(None, "definition", span, keyword, None, value);
                }
                Rule::control => {
                    for inner in pair.into_inner() {
                        self.control(inner, None);
                    }
                }
                _ => {}
            }
        }
    }

    /// `start..end` without leading whitespace, or None when only whitespace.
    fn rest_after(&self, start: usize, end: usize) -> Option<Range<usize>> {
        let text = &self.line[start..end];
        let skipped = text.len() - text.trim_start_matches([' ', '\t']).len();
        (start + skipped < end).then_some(start + skipped..end)
    }

    fn block_number(&mut self, pair: &Pair<Rule>) {
        let digits = pair_range(pair);
        // The N precedes the digits, possibly with whitespace between.
        let n = self.line[..digits.start].rfind('N').unwrap_or(digits.start);
        self.push(None, "block_number", n..digits.end, Some(n..n + 1), None, Some(digits));
    }

    fn comment(&mut self, pair: &Pair<Rule>) {
        let span = pair.as_span();
        let range = span.start()..span.end();
        self.push(
            None,
            "comment",
            range.clone(),
            Some(range.start..range.start + 1),
            None,
            Some(range.start + 1..range.end),
        );
    }

    fn statement(&mut self, pair: Pair<Rule>, parent: Option<u32>) {
        match pair.as_rule() {
            Rule::axis_word => self.address_word(pair, parent),
            Rule::g_command_numbered => {
                if let Some(inner) = pair.into_inner().next() {
                    self.g_command(&inner, parent);
                }
            }
            Rule::g_command => self.g_command(&pair, parent),
            Rule::m_command => {
                let span = pair_range(&pair);
                let digits = self.line[span.clone()]
                    .find(|c: char| c.is_ascii_digit())
                    .map(|d| span.start + d);
                self.push(
                    parent,
                    "m_code",
                    span.clone(),
                    Some(span.start..span.start + 1),
                    None,
                    digits.map(|d| d..span.end),
                );
            }
            Rule::tool_selection => {
                let span = pair_range(&pair);
                let value = pair.clone().into_inner().next().map(|p| pair_range(&p));
                let index = self.push(
                    parent,
                    "assignment",
                    span.clone(),
                    Some(span.start..span.start + 1),
                    None,
                    value,
                );
                self.strings(pair, index);
            }
            Rule::assignment | Rule::assignment_multi => self.assignment(pair, parent),
            Rule::non_returning_function_call => self.call(pair, parent),
            _ => {}
        }
    }

    /// `X10`: an address letter and its value.
    fn address_word(&mut self, pair: Pair<Rule>, parent: Option<u32>) {
        let span = pair_range(&pair);
        let mut inner = pair.into_inner();
        let name = inner.next().map(|p| pair_range(&p));
        let value = inner.next().map(|p| pair_range(&p));
        self.push(parent, "address", span, name, None, value);
    }

    fn g_command(&mut self, pair: &Pair<Rule>, parent: Option<u32>) {
        let span = pair_range(pair);
        let text = &self.line[span.clone()];
        let (name, index, value) = if text.len() > 6 && text[..6].eq_ignore_ascii_case("GFRAME") {
            let open = span.start + 7;
            let close = span.end - 1;
            (span.start..span.start + 6, Some(open..close), None)
        } else {
            (span.start..span.start + 1, None, Some(span.start + 1..span.end))
        };
        let word = self.push(parent, "g_command", span, Some(name), index, value);
        self.words[word as usize].group = g_group(text);
    }

    fn assignment(&mut self, pair: Pair<Rule>, parent: Option<u32>) {
        let span = pair_range(&pair);
        let mut inner = pair.clone().into_inner();
        let Some(target) = inner.next() else { return };
        if target.as_rule() == Rule::variable_single_char {
            // `X10` inside a frame instruction or a definition.
            let value = inner.next().map(|p| pair_range(&p));
            self.push(parent, "address", span, Some(pair_range(&target)), None, value);
            return;
        }
        let (name, index) = self.target(&target);
        let value = inner.next().map(|p| pair_range(&p));
        let word = self.push(parent, "assignment", span, Some(name), index, value);
        self.strings(pair, word);
    }

    /// The name and index ranges of an assignment target.
    fn target(&self, target: &Pair<Rule>) -> (Range<usize>, Option<Range<usize>>) {
        match target.as_rule() {
            Rule::variable_array => {
                let mut parts = target.clone().into_inner();
                let name = parts
                    .next()
                    .map(|p| pair_range(&p))
                    .unwrap_or_else(|| pair_range(target));
                let index = parts.next().map(|p| pair_range(&p));
                (name, index)
            }
            _ => (pair_range(target), None),
        }
    }

    fn call(&mut self, pair: Pair<Rule>, parent: Option<u32>) {
        let span = pair_range(&pair);
        let mut name = None;
        let mut value = None;
        let mut decorated = false;
        for part in pair.clone().into_inner() {
            match part.as_rule() {
                Rule::pcall_kw | Rule::call_repetitions => decorated = true,
                Rule::call_target => {
                    let target = pair_range(&part);
                    let identifier = part.clone().into_inner().next().map(|p| pair_range(&p));
                    if let Some(identifier) = &identifier {
                        if let Some(open) = self.line[identifier.end..target.end].find('(') {
                            value = Some(identifier.end + open..target.end);
                        }
                    }
                    name = identifier;
                }
                _ => {}
            }
        }
        let Some(name) = name else { return };
        let written = &self.line[name.clone()];
        if value.is_none() && !decorated {
            let upper = written.to_uppercase();
            if let Some((group, _)) = crate::modal_groups::classify_g_command(&upper) {
                let word = self.push(parent, "g_command", span, Some(name), None, None);
                self.words[word as usize].group = Some(group);
                return;
            }
        }
        if value.is_none() && crate::interpret_rules::looks_like_axis_word_typo(written) {
            self.refused = Some(refusal(crate::interpret_rules::unseparated_words_error(
                written,
                0,
                String::new(),
            )));
        }
        let word = self.push(parent, "call", span, Some(name), None, value);
        self.strings(pair, word);
    }

    fn frame(&mut self, pair: Pair<Rule>) {
        let span = pair_range(&pair);
        let mut inner = pair.into_inner();
        let keyword = inner.next().map(|p| pair_range(&p));
        let word = self.push(None, "frame", span, keyword, None, None);
        for argument in inner {
            if argument.as_rule() == Rule::assignment {
                self.assignment(argument, Some(word));
            }
        }
    }

    fn definition(&mut self, pair: Pair<Rule>) {
        let span = pair_range(&pair);
        let def = span.start..span.start + 3;
        let word = self.push(None, "definition", span, Some(def), None, None);
        for item in pair.into_inner() {
            match item.as_rule() {
                Rule::assignment | Rule::assignment_multi => self.assignment(item, Some(word)),
                Rule::variable | Rule::variable_array => {
                    let (name, index) = self.target(&item);
                    self.push(Some(word), "declaration", pair_range(&item), Some(name), index, None);
                }
                _ => {}
            }
        }
    }

    fn control(&mut self, pair: Pair<Rule>, parent: Option<u32>) {
        match pair.as_rule() {
            Rule::goto_statement => self.jump(pair, parent),
            Rule::gotos_statement => {
                let span = pair_range(&pair);
                self.push(parent, "jump", span.clone(), Some(span), None, None);
            }
            Rule::return_statement => {
                let span = pair_range(&pair);
                let keyword = pair.into_inner().next().map(|p| pair_range(&p));
                let value = keyword.as_ref().and_then(|k| self.rest_after(k.end, span.end));
                self.push(parent, "jump", span, keyword, None, value);
            }
            Rule::if_goto_statement => {
                let span = pair_range(&pair);
                let mut inner = pair.into_inner();
                let condition = inner.next().map(|p| pair_range(&p));
                let word = self.push(
                    parent,
                    "control",
                    span.clone(),
                    Some(span.start..span.start + 2),
                    None,
                    condition,
                );
                for jump in inner {
                    self.jump(jump, Some(word));
                }
            }
            Rule::case_statement => {
                let span = pair_range(&pair);
                let mut keyword = None;
                let mut expression = None;
                let mut arms = Vec::new();
                for part in pair.into_inner() {
                    match part.as_rule() {
                        Rule::case_kw => keyword = Some(pair_range(&part)),
                        Rule::expression => expression = Some(pair_range(&part)),
                        Rule::case_arm | Rule::case_default => {
                            arms.extend(part.into_inner().filter(|p| p.as_rule() == Rule::goto_statement))
                        }
                        _ => {}
                    }
                }
                let word = self.push(parent, "control", span, keyword, None, expression);
                for arm in arms {
                    self.jump(arm, Some(word));
                }
            }
            _ => {}
        }
    }

    fn jump(&mut self, pair: Pair<Rule>, parent: Option<u32>) {
        let span = pair_range(&pair);
        let mut inner = pair.into_inner();
        let keyword = inner.next().map(|p| pair_range(&p));
        let target = inner.next().map(|p| pair_range(&p));
        let word = self.push(parent, "jump", span, keyword, None, target.clone());
        if let Some(target) = target {
            self.push(Some(word), "jump_target", target.clone(), None, None, Some(target));
        }
    }

    fn structure_line(&mut self, pair: Pair<Rule>) {
        for part in pair.into_inner() {
            match part.as_rule() {
                Rule::block_number => self.block_number(&part),
                Rule::comment => self.comment(&part),
                Rule::structure_word => {
                    let span = pair_range(&part);
                    self.push(None, "control", span.clone(), Some(span), None, None);
                }
                Rule::if_head | Rule::while_head | Rule::until_line | Rule::for_head => {
                    let span = pair_range(&part);
                    let mut inner = part.into_inner();
                    let keyword = inner.next().map(|p| pair_range(&p));
                    let value = keyword.as_ref().and_then(|k| self.rest_after(k.end, span.end));
                    self.push(None, "control", span, keyword, None, value);
                }
                _ => {}
            }
        }
    }

    /// Child `string` words for the quoted strings inside `pair`.
    fn strings(&mut self, pair: Pair<Rule>, parent: u32) {
        for inner in pair.into_inner().flatten() {
            if inner.as_rule() == Rule::string_value {
                let span = inner.as_span();
                let range = span.start()..span.end();
                let content = range.start + 1..range.end - 1;
                self.push(Some(parent), "string", range, None, None, Some(content));
            }
        }
    }
}

/// The G group of a G word as written (`G01`, `g1`, `GFRAME[2]`).
fn g_group(text: &str) -> Option<&'static str> {
    crate::modal_groups::classify_g_command(&crate::modal_groups::normalize_g_command(text)).map(|(group, _)| group)
}

/// The details of an interpreter error, without its line header.
fn refusal(error: crate::errors::ParsingError) -> String {
    match error {
        crate::errors::ParsingError::UnsupportedStatement { statement, hint, .. } => {
            format!("{statement} is not supported by this interpreter. {hint}")
        }
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(kind, whole, name, index, value)` as text, for every word of `line`.
    fn words(line: &str) -> Vec<(&'static str, String, Option<String>, Option<String>, Option<String>)> {
        let text = |r: &Option<Range<usize>>| r.as_ref().map(|r| line[r.clone()].to_string());
        map_line(line)
            .words
            .iter()
            .map(|w| {
                (
                    w.kind,
                    line[w.span.clone()].to_string(),
                    text(&w.name),
                    text(&w.index),
                    text(&w.value),
                )
            })
            .collect()
    }

    type Text = Option<String>;

    fn t(text: &str) -> Text {
        Some(text.to_string())
    }

    #[test]
    fn names_indices_and_values() {
        let cases: &[(&str, &[(&str, &str, Text, Text, Text)])] = &[
            ("X10.5", &[("address", "X10.5", t("X"), None, t("10.5"))]),
            (
                "JERKLIM[RA1]=100 + 50",
                &[(
                    "assignment",
                    "JERKLIM[RA1]=100 + 50",
                    t("JERKLIM"),
                    t("RA1"),
                    t("100 + 50"),
                )],
            ),
            (
                "$MA_X[AX1]=2",
                &[("assignment", "$MA_X[AX1]=2", t("$MA_X"), t("AX1"), t("2"))],
            ),
            ("R1=R2*2", &[("assignment", "R1=R2*2", t("R1"), None, t("R2*2"))]),
            (
                "E=IC(1+2*3)",
                &[("assignment", "E=IC(1+2*3)", t("E"), None, t("IC(1+2*3)"))],
            ),
            ("F=R1*2", &[("assignment", "F=R1*2", t("F"), None, t("R1*2"))]),
            (
                "N10 G01 M30 ; done",
                &[
                    ("block_number", "N10", t("N"), None, t("10")),
                    ("g_command", "G01", t("G"), None, t("01")),
                    ("m_code", "M30", t("M"), None, t("30")),
                    ("comment", "; done", t(";"), None, t(" done")),
                ],
            ),
            (
                "MSG(\"M30 F100\")",
                &[
                    ("call", "MSG(\"M30 F100\")", t("MSG"), None, t("(\"M30 F100\")")),
                    ("string", "\"M30 F100\"", None, None, t("M30 F100")),
                ],
            ),
            (
                "GOTOF LBL1",
                &[
                    ("jump", "GOTOF LBL1", t("GOTOF"), None, t("LBL1")),
                    ("jump_target", "LBL1", None, None, t("LBL1")),
                ],
            ),
            ("IF R1 > 2", &[("control", "IF R1 > 2", t("IF"), None, t("R1 > 2"))]),
            (
                "ATRANS X10 Y=R1",
                &[
                    ("frame", "ATRANS X10 Y=R1", t("ATRANS"), None, None),
                    ("address", "X10", t("X"), None, t("10")),
                    ("assignment", "Y=R1", t("Y"), None, t("R1")),
                ],
            ),
            ("GFRAME[2]", &[("g_command", "GFRAME[2]", t("GFRAME"), t("2"), None)]),
            (
                "DEF REAL A=1, B[3]",
                &[
                    ("definition", "DEF REAL A=1, B[3]", t("DEF"), None, None),
                    ("assignment", "A=1", t("A"), None, t("1")),
                    ("declaration", "B[3]", t("B"), t("3"), None),
                ],
            ),
        ];
        for (line, expected) in cases {
            let got: Vec<_> = words(line);
            let expected: Vec<_> = expected
                .iter()
                .map(|(k, w, n, i, v)| (*k, w.to_string(), n.clone(), i.clone(), v.clone()))
                .collect();
            assert_eq!(got, expected, "{line:?}");
        }
    }

    #[test]
    fn parents_and_groups() {
        let mapped = map_line("IF R1 > 2 GOTOF LBL1");
        let parents: Vec<_> = mapped.words.iter().map(|w| (w.kind, w.parent)).collect();
        assert_eq!(
            parents,
            [("control", None), ("jump", Some(0)), ("jump_target", Some(1))]
        );
        let groups: Vec<_> = map_line("G1 BSPLINE G54 GFRAME[2]")
            .words
            .iter()
            .map(|w| w.group)
            .collect();
        assert_eq!(
            groups,
            [
                Some("gg01_motion"),
                Some("gg01_motion"),
                Some("gg08_work_offset"),
                Some("gg64_grinding_frames")
            ]
        );
    }

    #[test]
    fn line_kinds_and_diagnostics() {
        for (line, kind) in [
            ("", "blank"),
            ("  \t", "blank"),
            ("; only", "comment"),
            ("N10 X1", "statement"),
            ("WHILE R1<3 ; loop", "structure"),
            ("ENDWHILE", "structure"),
            ("FOR R1=1 TO 10", "structure"),
            ("UNTIL R1>3", "structure"),
            ("DEF REAL A", "definition"),
            ("PROC MOVE(INT A) SAVE", "proc"),
            ("X1 ELSE", "unparsed"),
            ("N10G55", "unparsed"),
            ("LBL: WHILE R1<3", "unparsed"),
        ] {
            assert_eq!(map_line(line).kind, kind, "{line:?}");
        }
        let refused = map_line("N20G1X3 Y0 Z0");
        assert!(refused.diagnostic.unwrap().contains("The word 'N20G1X3'"));
        let skipped = map_line("/1 N10 G1 X1");
        assert_eq!(skipped.kind, "statement");
        assert_eq!(
            skipped.diagnostic.as_deref(),
            Some(crate::interpreter::SKIP_MARKER_MESSAGE)
        );
        assert_eq!(skipped.words[0].kind, "skip");
    }

    #[test]
    fn line_ranges_follow_the_line_ends() {
        let ranges = |text: &str| -> Vec<(usize, usize, usize)> {
            line_ranges(text).iter().map(|r| (r.start, r.end, r.next)).collect()
        };
        assert_eq!(ranges("X1\r\nX2\nX3"), [(0, 2, 4), (4, 6, 7), (7, 9, 9)]);
        assert_eq!(ranges("X1\n\nX2\n"), [(0, 2, 3), (3, 3, 4), (4, 6, 7)]);
        assert_eq!(ranges("\u{FEFF}X1\n"), [(3, 5, 6)]);
        assert_eq!(ranges("X1\r"), [(0, 3, 3)]);
        assert_eq!(ranges(""), []);
        for text in [
            "",
            "\u{FEFF}",
            "\u{FEFF}\n",
            "X1",
            "X1\n",
            "X1\n\n",
            "\n",
            "X1\r\nX2",
            "a\rb\n",
        ] {
            assert_eq!(line_count(text), line_ranges(text).len(), "{text:?}");
        }
    }

    #[test]
    fn block_ids_number_the_main_program_then_the_subprograms_by_name() {
        let subprograms = vec![
            ("zeta".to_string(), "PROC ZETA\nX1\nM17\n".to_string()),
            ("Alpha".to_string(), "PROC ALPHA\nM17".to_string()),
        ];
        let map = source_map("X1\nALPHA\nZETA\n", &subprograms, None);
        let rows: Vec<_> = (0..map.blocks.block_id.len())
            .map(|i| {
                (
                    map.blocks.block_id[i],
                    map.sources[map.blocks.source[i] as usize].as_str(),
                    map.blocks.line[i],
                )
            })
            .collect();
        assert_eq!(
            rows,
            [
                (0, "", 1),
                (1, "", 2),
                (2, "", 3),
                (3, "Alpha", 1),
                (4, "Alpha", 2),
                (5, "zeta", 1),
                (6, "zeta", 2),
                (7, "zeta", 3)
            ]
        );
        let (index, _) = BlockIndex::new(
            "X1\nALPHA\nZETA\n",
            subprograms.iter().map(|(n, t)| (n.as_str(), t.as_str())),
        );
        assert_eq!(index.main_block(2), Some(1));
        assert_eq!(index.subprogram_block("ALPHA", 2), Some(4));
        assert_eq!(index.subprogram_block("ALPHA/ZETA", 3), Some(7));

        let part = source_map("X1\nALPHA\nZETA\n", &subprograms, Some((2, 3)));
        assert_eq!(part.blocks.block_id, [1, 2]);
        assert_eq!(part.blocks.line, [2, 3]);
    }
}
