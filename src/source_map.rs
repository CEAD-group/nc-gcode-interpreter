//! Source map (#163): the byte ranges of every block and word of a program,
//! from a parse without execution.
//!
//! Each line is parsed on its own with the `source_line` rule, so an error
//! stays on its line and chunks of lines are mapped in parallel. The grammar
//! reads every line; the fast line decoder is kept equal to it by the
//! differential tests of `line_driver`. A block's diagnostic is what the
//! interpreter raises for it before any value is evaluated: the parse error,
//! the error of the structure scan, or the refusal of the static block check
//! with the same subprogram names.
//!
//! A chunk holds its columns in the Arrow memory layout (value buffers,
//! validity bitmaps, string offsets), so the Python bindings hand the
//! buffers over without a copy. This module itself does not use Arrow.

use crate::block_check::Registry;
use crate::block_ids::{lines, lines_from, LineRange};
use crate::types::{NCParser, Rule};
use pest::iterators::Pair;
use pest::Parser;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// Declares a kind enum whose discriminant is the code in the tables.
macro_rules! kinds {
    ($(#[$meta:meta])* $name:ident { $($variant:ident => $text:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name {
            $($variant),+
        }

        impl $name {
            /// Every kind, in code order.
            pub const ALL: &'static [$name] = &[$($name::$variant),+];

            /// The name the tables show.
            pub const fn name(self) -> &'static str {
                match self {
                    $($name::$variant => $text),+
                }
            }
        }
    };
}

kinds! {
    /// What a line is.
    BlockKind {
        Statement => "statement",
        Comment => "comment",
        Blank => "blank",
        Structure => "structure",
        Definition => "definition",
        Proc => "proc",
        Unparsed => "unparsed",
    }
}

kinds! {
    /// What a word is.
    WordKind {
        Skip => "skip",
        BlockNumber => "block_number",
        Label => "label",
        GCommand => "g_command",
        MCode => "m_code",
        Address => "address",
        Assignment => "assignment",
        Call => "call",
        Frame => "frame",
        Definition => "definition",
        Declaration => "declaration",
        Control => "control",
        Jump => "jump",
        JumpTarget => "jump_target",
        String => "string",
        Comment => "comment",
        Path => "path",
        Repetitions => "repetitions",
        AxisSetting => "axis_setting",
        UnseparatedWords => "unseparated_words",
        SynchronizedAction => "synchronized_action",
    }
}

/// Validity bits, least significant bit first, as Arrow lays them out.
#[derive(Default, Debug)]
pub struct Bitmap {
    pub bytes: Vec<u8>,
    pub len: usize,
    pub nulls: usize,
}

impl Bitmap {
    fn with_capacity(bits: usize) -> Self {
        Bitmap {
            bytes: Vec::with_capacity(bits.div_ceil(8)),
            len: 0,
            nulls: 0,
        }
    }

    fn push(&mut self, valid: bool) {
        if self.len % 8 == 0 {
            self.bytes.push(0);
        }
        if valid {
            *self.bytes.last_mut().expect("a byte was pushed") |= 1 << (self.len % 8);
        } else {
            self.nulls += 1;
        }
        self.len += 1;
    }

    /// Whether entry `index` is valid.
    pub fn get(&self, index: usize) -> bool {
        self.bytes[index / 8] & (1 << (index % 8)) != 0
    }
}

/// Strings in one buffer with 64-bit offsets, so no column overflows at 2 GB.
#[derive(Debug)]
pub struct Texts {
    pub bytes: Vec<u8>,
    pub offsets: Vec<i64>,
}

impl Default for Texts {
    fn default() -> Self {
        Texts {
            bytes: Vec::new(),
            offsets: vec![0],
        }
    }
}

impl<'a> FromIterator<&'a str> for Texts {
    fn from_iter<I: IntoIterator<Item = &'a str>>(texts: I) -> Self {
        let mut column = Texts::default();
        for text in texts {
            column.push(text);
        }
        column
    }
}

impl Texts {
    fn push(&mut self, text: &str) {
        self.bytes.extend_from_slice(text.as_bytes());
        self.offsets.push(self.bytes.len() as i64);
    }

    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn get(&self, index: usize) -> &str {
        let range = self.offsets[index] as usize..self.offsets[index + 1] as usize;
        std::str::from_utf8(&self.bytes[range]).expect("pushed as str")
    }
}

/// A nullable string column.
#[derive(Default, Debug)]
pub struct Strings {
    pub texts: Texts,
    pub valid: Bitmap,
}

impl Strings {
    fn push(&mut self, text: Option<&str>) {
        self.texts.push(text.unwrap_or(""));
        self.valid.push(text.is_some());
    }

    pub fn get(&self, index: usize) -> Option<&str> {
        self.valid.get(index).then(|| self.texts.get(index))
    }
}

/// A nullable string column as keys into the distinct `values` of its chunk.
#[derive(Default, Debug)]
pub struct Dictionary {
    pub keys: Vec<u32>,
    pub valid: Bitmap,
    pub values: Texts,
}

impl Dictionary {
    pub fn get(&self, index: usize) -> Option<&str> {
        self.valid
            .get(index)
            .then(|| self.values.get(self.keys[index] as usize))
    }
}

/// The keys handed out for the strings of one chunk.
struct Interner<'t> {
    /// Key plus one of each one-byte ASCII string, zero when not seen: most
    /// words have a one-letter address.
    single: [u32; 128],
    longer: FxHashMap<&'t str, u32>,
}

impl<'t> Interner<'t> {
    fn new() -> Self {
        Interner {
            single: [0; 128],
            longer: FxHashMap::default(),
        }
    }

    fn push(&mut self, column: &mut Dictionary, text: Option<&'t str>) {
        let Some(text) = text else {
            column.keys.push(0);
            column.valid.push(false);
            return;
        };
        let new_key = column.values.len() as u32;
        let key = match text.as_bytes() {
            [byte] if byte.is_ascii() => {
                let slot = &mut self.single[*byte as usize];
                if *slot == 0 {
                    *slot = new_key + 1;
                }
                *slot - 1
            }
            _ => *self.longer.entry(text).or_insert(new_key),
        };
        if key == new_key {
            column.values.push(text);
        }
        column.keys.push(key);
        column.valid.push(true);
    }
}

/// The blocks of one chunk, one entry per line.
#[derive(Default, Debug)]
pub struct Blocks {
    pub block_id: Vec<u32>,
    /// Index into [`SourceMapper::source_names`].
    pub source: Vec<u32>,
    /// 1-based line number within the source.
    pub line: Vec<u32>,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    pub next: Vec<u64>,
    /// A [`BlockKind`] code.
    pub kind: Vec<u8>,
    pub diagnostic: Strings,
}

/// A nullable pair of range columns; a null entry holds zeros.
#[derive(Default, Debug)]
pub struct Ranges {
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    pub valid: Bitmap,
}

impl Ranges {
    fn with_capacity(entries: usize) -> Self {
        Ranges {
            start: Vec::with_capacity(entries),
            end: Vec::with_capacity(entries),
            valid: Bitmap::with_capacity(entries),
        }
    }

    fn push(&mut self, base: usize, range: &Option<Range<usize>>) {
        let (start, end) = range
            .as_ref()
            .map_or((0, 0), |r| ((base + r.start) as u64, (base + r.end) as u64));
        self.start.push(start);
        self.end.push(end);
        self.valid.push(range.is_some());
    }

    pub fn get(&self, index: usize) -> Option<Range<u64>> {
        self.valid.get(index).then(|| self.start[index]..self.end[index])
    }

    fn shrink(&mut self) {
        self.start.shrink_to_fit();
        self.end.shrink_to_fit();
        self.valid.bytes.shrink_to_fit();
    }
}

/// The words of one chunk, in block order and within a block by start, a
/// parent before its children.
#[derive(Default, Debug)]
pub struct Words {
    pub block_id: Vec<u32>,
    /// Index of the word within its block.
    pub word: Vec<u32>,
    /// The `word` of the enclosing word; a null entry holds zero.
    pub parent: Vec<u32>,
    pub parent_valid: Bitmap,
    /// A [`WordKind`] code.
    pub kind: Vec<u8>,
    pub address: Dictionary,
    pub group: Dictionary,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    pub name: Ranges,
    pub index: Ranges,
    pub value: Ranges,
}

/// The tables of a run of consecutive blocks.
#[derive(Default, Debug)]
pub struct Chunk {
    pub blocks: Blocks,
    pub words: Words,
}

/// Words per line the word columns reserve room for; real CAM output has about eight.
const WORDS_PER_LINE: usize = 8;

struct ChunkBuilder<'t> {
    chunk: Chunk,
    address: Interner<'t>,
    group: Interner<'static>,
}

impl<'t> ChunkBuilder<'t> {
    fn new(blocks: usize) -> Self {
        let words = blocks * WORDS_PER_LINE;
        ChunkBuilder {
            chunk: Chunk {
                blocks: Blocks {
                    block_id: Vec::with_capacity(blocks),
                    source: Vec::with_capacity(blocks),
                    line: Vec::with_capacity(blocks),
                    start: Vec::with_capacity(blocks),
                    end: Vec::with_capacity(blocks),
                    next: Vec::with_capacity(blocks),
                    kind: Vec::with_capacity(blocks),
                    diagnostic: Strings {
                        texts: Texts {
                            bytes: Vec::new(),
                            offsets: {
                                let mut offsets = Vec::with_capacity(blocks + 1);
                                offsets.push(0);
                                offsets
                            },
                        },
                        valid: Bitmap::with_capacity(blocks),
                    },
                },
                words: Words {
                    block_id: Vec::with_capacity(words),
                    word: Vec::with_capacity(words),
                    parent: Vec::with_capacity(words),
                    parent_valid: Bitmap::with_capacity(words),
                    kind: Vec::with_capacity(words),
                    address: Dictionary {
                        keys: Vec::with_capacity(words),
                        valid: Bitmap::with_capacity(words),
                        values: Texts::default(),
                    },
                    group: Dictionary {
                        keys: Vec::with_capacity(words),
                        valid: Bitmap::with_capacity(words),
                        values: Texts::default(),
                    },
                    start: Vec::with_capacity(words),
                    end: Vec::with_capacity(words),
                    name: Ranges::with_capacity(words),
                    index: Ranges::with_capacity(words),
                    value: Ranges::with_capacity(words),
                },
            },
            address: Interner::new(),
            group: Interner::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_line(
        &mut self,
        text: &'t str,
        source: u32,
        block_id: u32,
        line: u32,
        range: LineRange,
        kind: BlockKind,
        diagnostic: Option<&str>,
        line_words: &[Word],
    ) {
        let blocks = &mut self.chunk.blocks;
        blocks.block_id.push(block_id);
        blocks.source.push(source);
        blocks.line.push(line);
        blocks.start.push(range.start as u64);
        blocks.end.push(range.end as u64);
        blocks.next.push(range.next as u64);
        blocks.kind.push(kind as u8);
        blocks.diagnostic.push(diagnostic);
        let base = range.start;
        let words = &mut self.chunk.words;
        for (index, word) in line_words.iter().enumerate() {
            words.block_id.push(block_id);
            words.word.push(index as u32);
            words.parent.push(word.parent.unwrap_or(0));
            words.parent_valid.push(word.parent.is_some());
            words.kind.push(word.kind as u8);
            let name = word.name.as_ref().map(|r| &text[base + r.start..base + r.end]);
            self.address.push(&mut words.address, name);
            self.group.push(&mut words.group, word.group);
            words.start.push((base + word.span.start) as u64);
            words.end.push((base + word.span.end) as u64);
            words.name.push(base, &word.name);
            words.index.push(base, &word.index);
            words.value.push(base, &word.value);
        }
    }

    /// The chunk, with the room its word columns did not need given back.
    fn finish(self) -> Chunk {
        let mut chunk = self.chunk;
        let words = &mut chunk.words;
        words.block_id.shrink_to_fit();
        words.word.shrink_to_fit();
        words.parent.shrink_to_fit();
        words.parent_valid.bytes.shrink_to_fit();
        words.kind.shrink_to_fit();
        words.address.keys.shrink_to_fit();
        words.address.valid.bytes.shrink_to_fit();
        words.group.keys.shrink_to_fit();
        words.group.valid.bytes.shrink_to_fit();
        words.start.shrink_to_fit();
        words.end.shrink_to_fit();
        words.name.shrink();
        words.index.shrink();
        words.value.shrink();
        chunk
    }
}

/// Why a map cannot be made.
#[derive(Debug, PartialEq, Eq)]
pub enum MapError {
    /// A name given to the map cannot be used: the input and the reason, as the run words them.
    Names { field: &'static str, message: String },
    /// More lines than a `block_id` can number.
    TooManyBlocks,
}

impl std::fmt::Display for MapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MapError::Names { field, message } => write!(f, "Invalid {field}: {message}"),
            MapError::TooManyBlocks => {
                write!(
                    f,
                    "the program and its subprograms have more lines than a block id can number"
                )
            }
        }
    }
}

/// Lines between two entries of a source's line index.
const INDEX_STEP: usize = 1024;

/// Lines per chunk of [`SourceMapper::map_all`].
pub const MAP_CHUNK_BLOCKS: usize = 65_536;

struct Source<T> {
    text: T,
    /// The `block_id` of line 1.
    first_block: u32,
    /// The lines to map, 0-based.
    selected: Range<usize>,
    /// The byte offset of every [`INDEX_STEP`]th line.
    line_index: Vec<usize>,
    /// The line the structure scan stops at (1-based) and its message.
    structure_error: Option<(usize, String)>,
}

/// Consecutive lines of one source, 0-based.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub source: usize,
    pub lines: Range<usize>,
}

/// The blocks of one chunk, in block order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkSpec {
    pub segments: Vec<Segment>,
    /// The chunk is the last of its batch.
    pub ends_batch: bool,
}

impl ChunkSpec {
    pub fn blocks(&self) -> usize {
        self.segments.iter().map(|segment| segment.lines.len()).sum()
    }
}

/// Where the plan of a map stands. It makes each chunk when asked, so many
/// small batches hold no list of the chunks to come.
#[derive(Clone, Debug)]
pub struct PlanCursor {
    batch_blocks: usize,
    chunk_blocks: usize,
    /// The source the next chunk starts in.
    source: usize,
    /// The next line of that source, `None` before its first selected line.
    line: Option<usize>,
    /// The blocks of the current batch that earlier chunks hold.
    in_batch: usize,
}

impl PlanCursor {
    /// A plan of batches of `batch_blocks` blocks, each cut into chunks of at most `chunk_blocks`.
    pub fn new(batch_blocks: usize, chunk_blocks: usize) -> Self {
        Self {
            batch_blocks: batch_blocks.max(1),
            chunk_blocks: chunk_blocks.max(1),
            source: 0,
            line: None,
            in_batch: 0,
        }
    }

    /// The next chunk of `mapper` in block order, `None` after the last.
    pub fn next_spec<T>(&mut self, mapper: &SourceMapper<T>) -> Option<ChunkSpec> {
        let mut segments = Vec::new();
        let mut in_chunk = 0;
        while in_chunk < self.chunk_blocks && self.in_batch < self.batch_blocks {
            let Some(source) = mapper.sources.get(self.source) else {
                break;
            };
            let line = self.line.unwrap_or(source.selected.start);
            if line >= source.selected.end {
                self.source += 1;
                self.line = None;
                continue;
            }
            let room = (self.chunk_blocks - in_chunk).min(self.batch_blocks - self.in_batch);
            let end = source.selected.end.min(line.saturating_add(room));
            segments.push(Segment {
                source: self.source,
                lines: line..end,
            });
            in_chunk += end - line;
            self.in_batch += end - line;
            self.line = Some(end);
        }
        if segments.is_empty() {
            return None;
        }
        let ends_batch = self.in_batch == self.batch_blocks || !self.has_blocks_left(mapper);
        self.in_batch %= self.batch_blocks;
        Some(ChunkSpec { segments, ends_batch })
    }

    fn has_blocks_left<T>(&self, mapper: &SourceMapper<T>) -> bool {
        let in_source = mapper
            .sources
            .get(self.source)
            .is_some_and(|source| self.line.unwrap_or(source.selected.start) < source.selected.end);
        in_source
            || mapper
                .sources
                .iter()
                .skip(self.source + 1)
                .any(|source| !source.selected.is_empty())
    }
}

/// A main program and its subprograms, scanned once and ready to be mapped
/// in chunks. `T` owns or borrows a source text.
pub struct SourceMapper<T> {
    /// The main program, then the subprograms by upper-cased name.
    sources: Vec<Source<T>>,
    /// `""` for the main program, then the subprogram names as passed.
    source_names: Vec<String>,
    /// The subprogram names, upper-cased.
    registry: HashSet<String>,
    names: RunNames,
    /// The sources that only a replacement can reach: mapped to an M function
    /// and named in no source, so no M function is replaced in them.
    only_replaced: Vec<bool>,
}

/// The names of a run besides its subprograms that the block check reads.
/// A map made with the names of a run has the diagnostics of that run.
#[derive(Default, Debug, Clone)]
pub struct RunNames {
    /// Names that must be supplied when a block calls them.
    pub required_subprograms: Vec<String>,
    /// M function number to the subprogram that replaces it.
    pub m_function_subprograms: HashMap<u32, String>,
    /// The variables the external provider serves.
    pub external_variables: Vec<String>,
}

/// Whether `name` occurs as a name in `text`, comments and strings included,
/// so that a call is never missed.
fn mentions(text: &str, name: &str) -> bool {
    let is_name = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if !is_name(bytes[index]) {
            index += 1;
            continue;
        }
        let start = index;
        while index < bytes.len() && is_name(bytes[index]) {
            index += 1;
        }
        if text[start..index].eq_ignore_ascii_case(name) {
            return true;
        }
    }
    false
}

impl<T: AsRef<str> + Sync> SourceMapper<T> {
    /// Scan the sources. With `lines` (1-based, inclusive) only those lines
    /// of the main program are mapped, with the ids a full map gives them.
    pub fn new(main: T, subprograms: Vec<(String, T)>, lines: Option<(usize, usize)>) -> Result<Self, MapError> {
        let none = std::iter::empty::<&String>;
        if let Some((field, message)) =
            crate::subprogram::names_error(subprograms.iter().map(|(name, _)| name), none(), none(), none())
        {
            return Err(MapError::Names { field, message });
        }
        let registry: HashSet<String> = subprograms.iter().map(|(name, _)| name.to_uppercase()).collect();
        let (mut names, mut texts): (Vec<String>, Vec<T>) = subprograms.into_iter().unzip();
        names.insert(0, String::new());
        texts.insert(0, main);
        let scans: Vec<SourceScan> = texts.par_iter().map(|text| SourceScan::new(text.as_ref())).collect();
        let counts: Vec<(&str, usize)> = names[1..]
            .iter()
            .zip(&scans[1..])
            .map(|(name, scan)| (name.as_str(), scan.line_count))
            .collect();
        let numbered =
            crate::block_ids::first_block_ids(scans[0].line_count, &counts).ok_or(MapError::TooManyBlocks)?;
        // Input position of each source, in id order: the main program first.
        let order: Vec<(usize, u32)> = std::iter::once((0, 0))
            .chain(numbered.into_iter().map(|(index, first)| (index + 1, first)))
            .collect();
        let mut texts: Vec<Option<T>> = texts.into_iter().map(Some).collect();
        let mut scans: Vec<Option<SourceScan>> = scans.into_iter().map(Some).collect();
        let mut sources = Vec::with_capacity(order.len());
        let mut ordered_names = Vec::with_capacity(order.len());
        for (position, first_block) in order {
            let scan = scans[position].take().expect("each source is placed once");
            let selected = match (position, lines) {
                (0, Some((first, last))) => {
                    let last = last.min(scan.line_count);
                    (first.max(1) - 1).min(last)..last
                }
                (_, Some(_)) => 0..0,
                (_, None) => 0..scan.line_count,
            };
            sources.push(Source {
                text: texts[position].take().expect("each source is placed once"),
                first_block,
                selected,
                line_index: scan.line_index,
                structure_error: scan.structure_error,
            });
            ordered_names.push(std::mem::take(&mut names[position]));
        }
        Ok(SourceMapper {
            sources,
            source_names: ordered_names,
            registry,
            names: RunNames::default(),
            only_replaced: Vec::new(),
        })
    }

    /// Map with the names of a run, which are refused as the run refuses
    /// them. They match without regard to case.
    pub fn with_names(mut self, names: RunNames) -> Result<Self, MapError> {
        if let Some((field, message)) = crate::subprogram::names_error(
            std::iter::empty::<&String>(),
            &names.required_subprograms,
            names.m_function_subprograms.values(),
            &names.external_variables,
        ) {
            return Err(MapError::Names { field, message });
        }
        let upper = |names: Vec<String>| names.iter().map(|name| name.to_uppercase()).collect();
        self.names = RunNames {
            required_subprograms: upper(names.required_subprograms),
            m_function_subprograms: names
                .m_function_subprograms
                .into_iter()
                .map(|(number, name)| (number, name.to_uppercase()))
                .collect(),
            external_variables: upper(names.external_variables),
        };
        let replacements: HashSet<&str> = self.names.m_function_subprograms.values().map(String::as_str).collect();
        // A source naming itself (its PROC line, a recursive call) is reached from its own level.
        let named_elsewhere = |name: &str| {
            self.sources
                .iter()
                .zip(&self.source_names)
                .any(|(source, source_name)| {
                    !source_name.eq_ignore_ascii_case(name) && mentions(source.text.as_ref(), name)
                })
        };
        self.only_replaced = self
            .source_names
            .iter()
            .map(|name| {
                let name = name.to_uppercase();
                replacements.contains(name.as_str()) && !named_elsewhere(&name)
            })
            .collect();
        Ok(self)
    }

    /// The source names in id order: `""` for the main program, then the
    /// subprogram names as passed.
    pub fn source_names(&self) -> &[String] {
        &self.source_names
    }

    /// The byte length of each source, in id order.
    pub fn source_lengths(&self) -> Vec<usize> {
        self.sources.iter().map(|source| source.text.as_ref().len()).collect()
    }

    /// The number of mapped blocks of each source, in id order.
    pub fn block_counts(&self) -> Vec<usize> {
        self.sources.iter().map(|source| source.selected.len()).collect()
    }

    /// The chunks of the map in block order: batches of `batch_blocks`
    /// blocks, each cut into chunks of at most `chunk_blocks`.
    pub fn plan(&self, batch_blocks: usize, chunk_blocks: usize) -> impl Iterator<Item = ChunkSpec> + '_ {
        let mut cursor = PlanCursor::new(batch_blocks, chunk_blocks);
        std::iter::from_fn(move || cursor.next_spec(self))
    }

    /// Map the blocks of one chunk.
    pub fn map_chunk(&self, spec: &ChunkSpec) -> Chunk {
        let mut builder = ChunkBuilder::new(spec.blocks());
        let mut words = Vec::new();
        for segment in &spec.segments {
            let source = &self.sources[segment.source];
            // In a source that only a replacement reaches, no M function is replaced. Elsewhere
            // the text does not say whether a replacement opened the level, so the map reads
            // M functions as replaced and never misses an error of the run.
            let replacements = &self.names.m_function_subprograms;
            let in_replacement = self.only_replaced.get(segment.source).copied().unwrap_or(false);
            let replacement = |number: u32| replacements.get(&number).filter(|_| !in_replacement);
            let registry = &Registry {
                is_subprogram: &|name| self.registry.contains(name),
                is_required: &|name| self.names.required_subprograms.iter().any(|required| required == name),
                missing_m_function: &|number| {
                    let name = replacement(number)?;
                    (!self.registry.contains(name)).then(|| name.clone())
                },
                replaces_m_function: &|number| replacement(number).is_some(),
                is_external: &|name| self.names.external_variables.iter().any(|served| served == name),
                // The main program is the first source.
                main_program: segment.source == 0,
            };
            let text = source.text.as_ref();
            let ranges = lines_from(text, source.line_start(segment.lines.start)).take(segment.lines.len());
            for (line_index, range) in segment.lines.clone().zip(ranges) {
                let structure_error = source
                    .structure_error
                    .as_ref()
                    .filter(|(line, _)| *line == line_index + 1)
                    .map(|(_, message)| message.as_str());
                let (kind, diagnostic) = map_line_into(
                    &text[range.start..range.end],
                    line_index + 1,
                    registry,
                    structure_error,
                    &mut words,
                );
                builder.push_line(
                    text,
                    segment.source as u32,
                    source.first_block + line_index as u32,
                    line_index as u32 + 1,
                    range,
                    kind,
                    diagnostic.as_deref(),
                    &words,
                );
            }
        }
        builder.finish()
    }

    /// The whole map in chunks of `chunk_blocks` blocks, mapped in parallel.
    pub fn map_all(&self, chunk_blocks: usize) -> Vec<Chunk> {
        let specs: Vec<ChunkSpec> = self.plan(usize::MAX, chunk_blocks).collect();
        specs.par_iter().map(|spec| self.map_chunk(spec)).collect()
    }
}

impl<T: AsRef<str>> Source<T> {
    /// The byte offset of the 0-based `line`.
    fn line_start(&self, line: usize) -> usize {
        let text = self.text.as_ref();
        let Some(&indexed) = self.line_index.get(line / INDEX_STEP) else {
            return text.len();
        };
        lines_from(text, indexed)
            .nth(line % INDEX_STEP)
            .map_or(text.len(), |range| range.start)
    }
}

/// What one pass over a source finds.
struct SourceScan {
    line_count: usize,
    line_index: Vec<usize>,
    structure_error: Option<(usize, String)>,
}

impl SourceScan {
    fn new(text: &str) -> Self {
        let mut line_index = Vec::new();
        let mut line_count = 0;
        for range in lines(text) {
            if line_count % INDEX_STEP == 0 {
                line_index.push(range.start);
            }
            line_count += 1;
        }
        // The interpreter scans the text without its byte order mark; line numbers agree.
        let program = crate::interpreter::without_byte_order_mark(text);
        let structure_error = crate::structure_scan::check_structures(program)
            .err()
            .and_then(|error| Some((error.location()?.line, error.details())));
        SourceScan {
            line_count,
            line_index,
            structure_error,
        }
    }
}

/// A word of one line, with ranges relative to the line start.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub parent: Option<u32>,
    pub kind: WordKind,
    pub group: Option<&'static str>,
    pub span: Range<usize>,
    pub name: Option<Range<usize>>,
    pub index: Option<Range<usize>>,
    pub value: Option<Range<usize>>,
}

/// One mapped line.
#[derive(Debug, Clone, PartialEq)]
pub struct MappedLine {
    pub kind: BlockKind,
    pub diagnostic: Option<String>,
    pub words: Vec<Word>,
}

/// Map one line (without its terminator) of a main program that is given
/// no names and has no structure error.
pub fn map_line(line: &str) -> MappedLine {
    let mut words = Vec::new();
    let registry = Registry {
        is_subprogram: &|_| false,
        is_required: &|_| false,
        missing_m_function: &|_| None,
        replaces_m_function: &|_| false,
        is_external: &|_| false,
        main_program: true,
    };
    let (kind, diagnostic) = map_line_into(line, 1, &registry, None, &mut words);
    MappedLine {
        kind,
        diagnostic,
        words,
    }
}

/// Map `line`, the 1-based `line_no` of its source, into `words`. A block
/// keeps the kind and words the grammar gives it; `unparsed` is a line the
/// grammar does not read. The diagnostic is the structure scan's error when
/// it names this line, else the parse error, else the block check's refusal.
fn map_line_into(
    line: &str,
    line_no: usize,
    registry: &Registry,
    structure_error: Option<&str>,
    words: &mut Vec<Word>,
) -> (BlockKind, Option<String>) {
    words.clear();
    let structure_error = structure_error.map(str::to_string);
    if line.trim_matches([' ', '\t']).is_empty() {
        return (BlockKind::Blank, structure_error);
    }
    let parsed = match NCParser::parse(Rule::source_line, line) {
        Ok(mut pairs) => pairs.next().expect("source_line"),
        Err(error) => {
            let diagnostic = structure_error.unwrap_or_else(|| crate::interpreter::describe_line_error(line, &error));
            return (BlockKind::Unparsed, Some(diagnostic));
        }
    };
    let mut walker = Walker {
        line,
        words: std::mem::take(words),
        kind: BlockKind::Statement,
        registry,
    };
    let mut refusal = None;
    let locate: crate::block_check::Locate = &|_| (line_no, String::new());
    for pair in parsed.into_inner() {
        match pair.as_rule() {
            Rule::structure_line => {
                if structure_error.is_none() {
                    let head = crate::types::Pair::from(pair.clone());
                    refusal = crate::block_check::check_structure_line(&head, registry, locate)
                        .err()
                        .map(|error| error.details());
                }
                walker.kind = BlockKind::Structure;
                walker.structure_line(pair);
            }
            Rule::block => {
                if structure_error.is_none() {
                    let block = crate::types::Pair::from(pair.clone());
                    refusal = crate::block_check::check_block(&block, registry, locate)
                        .err()
                        .map(|error| error.details());
                }
                walker.block(pair);
            }
            Rule::EOI => {}
            rule => unreachable!("source_line holds no {rule:?}"),
        }
    }
    *words = walker.words;
    (walker.kind, structure_error.or(refusal))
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
    kind: BlockKind,
    /// The names of the run, which decide what a call word is.
    registry: &'l Registry<'l>,
}

impl Walker<'_> {
    /// Append a word and return its index.
    fn push(
        &mut self,
        parent: Option<u32>,
        kind: WordKind,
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
        let first_word = self.words.len();
        for pair in block.into_inner() {
            match pair.as_rule() {
                Rule::skip_marker => self.skip_marker(&pair),
                Rule::block_number => self.block_number(&pair),
                Rule::label_def => {
                    let name = pair.clone().into_inner().next().map(|p| pair_range(&p));
                    self.push(None, WordKind::Label, pair_range(&pair), name, None, None);
                }
                Rule::comment => self.comment(&pair),
                Rule::synchronized_action => self.synchronized_action(pair),
                Rule::statement => {
                    let inner = pair.into_inner().next().expect("a statement holds one word");
                    self.statement(inner);
                }
                Rule::frame_op => self.frame(pair),
                Rule::definition => {
                    self.kind = BlockKind::Definition;
                    self.definition(pair);
                }
                Rule::proc_header | Rule::extern_decl | Rule::redef_decl => {
                    self.kind = if pair.as_rule() == Rule::proc_header {
                        BlockKind::Proc
                    } else {
                        BlockKind::Definition
                    };
                    self.declaration_line(pair);
                }
                Rule::control => {
                    for inner in pair.into_inner() {
                        self.control(inner);
                    }
                }
                rule => unreachable!("a block holds no {rule:?}"),
            }
        }
        let only_comments = self.words[first_word..]
            .iter()
            .all(|word| word.kind == WordKind::Comment);
        if self.kind == BlockKind::Statement && only_comments {
            self.kind = BlockKind::Comment;
        }
    }

    /// `start..end` without leading whitespace, or None when only whitespace.
    fn rest_after(&self, start: usize, end: usize) -> Option<Range<usize>> {
        let text = &self.line[start..end];
        let skipped = text.len() - text.trim_start_matches([' ', '\t']).len();
        (start + skipped < end).then_some(start + skipped..end)
    }

    fn skip_marker(&mut self, pair: &Pair<Rule>) {
        let span = pair_range(pair);
        let value = (span.len() > 1).then(|| span.start + 1..span.end);
        self.push(
            None,
            WordKind::Skip,
            span.clone(),
            Some(span.start..span.start + 1),
            None,
            value,
        );
    }

    fn block_number(&mut self, pair: &Pair<Rule>) {
        let digits = pair_range(pair);
        // block_number_set is `"N" ~ block_number`: the N is the last character before the digits.
        let n = self.line[..digits.start].trim_end_matches([' ', '\t']).len() - 1;
        debug_assert_eq!(&self.line[n..n + 1], "N");
        self.push(
            None,
            WordKind::BlockNumber,
            n..digits.end,
            Some(n..n + 1),
            None,
            Some(digits),
        );
    }

    fn comment(&mut self, pair: &Pair<Rule>) {
        let span = pair.as_span();
        let range = span.start()..span.end();
        self.push(
            None,
            WordKind::Comment,
            range.clone(),
            Some(range.start..range.start + 1),
            None,
            Some(range.start + 1..range.end),
        );
    }

    fn statement(&mut self, pair: Pair<Rule>) {
        match pair.as_rule() {
            Rule::axis_word => {
                let span = pair_range(&pair);
                let mut inner = pair.into_inner();
                let name = inner.next().map(|p| pair_range(&p));
                let value = inner.next().map(|p| pair_range(&p));
                self.push(None, WordKind::Address, span, name, None, value);
            }
            Rule::g_command_numbered => {
                let inner = pair.into_inner().next().expect("g_command_numbered holds a g_command");
                self.g_command(&inner);
            }
            Rule::g_command => self.g_command(&pair),
            Rule::m_command => {
                let span = pair_range(&pair);
                let digits = self.line[span.clone()]
                    .find(|c: char| c.is_ascii_digit())
                    .map(|d| span.start + d);
                self.push(
                    None,
                    WordKind::MCode,
                    span.clone(),
                    Some(span.start..span.start + 1),
                    None,
                    digits.map(|d| d..span.end),
                );
            }
            Rule::tool_selection => {
                let span = pair_range(&pair);
                let value = pair.clone().into_inner().next().map(|p| pair_range(&p));
                let word = self.push(
                    None,
                    WordKind::Assignment,
                    span.clone(),
                    Some(span.start..span.start + 1),
                    None,
                    value,
                );
                self.strings(pair, word);
            }
            Rule::assignment | Rule::assignment_multi => self.assignment(pair, None),
            Rule::non_returning_function_call => self.call(pair),
            Rule::unseparated_words => self.unseparated_words(&pair, None),
            rule => unreachable!("a statement holds no {rule:?}"),
        }
    }

    fn g_command(&mut self, pair: &Pair<Rule>) {
        let span = pair_range(pair);
        let text = &self.line[span.clone()];
        let (name, index, value) = if text.len() > 6 && text[..6].eq_ignore_ascii_case("GFRAME") {
            let open = span.start + 7;
            let close = span.end - 1;
            (span.start..span.start + 6, Some(open..close), None)
        } else {
            (span.start..span.start + 1, None, Some(span.start + 1..span.end))
        };
        let word = self.push(None, WordKind::GCommand, span, Some(name), index, value);
        self.words[word as usize].group = g_group(text);
    }

    /// A synchronized action: the number of its `ID=` or `IDS=`, its first keyword and the rest of the block.
    fn synchronized_action(&mut self, pair: Pair<Rule>) {
        let span = pair_range(&pair);
        let (mut number, mut keyword) = (None, None);
        for part in pair.into_inner() {
            match part.as_rule() {
                Rule::sync_id => number = part.into_inner().next().map(|p| pair_range(&p)),
                _ => keyword = Some(pair_range(&part)),
            }
        }
        let value = keyword
            .as_ref()
            .and_then(|keyword| self.rest_after(keyword.end, span.end));
        self.push(None, WordKind::SynchronizedAction, span, keyword, number, value);
    }

    /// Words written without a blank between them, which the grammar spans as one.
    fn unseparated_words(&mut self, pair: &Pair<Rule>, parent: Option<u32>) {
        let span = pair_range(pair);
        self.push(parent, WordKind::UnseparatedWords, span.clone(), None, None, Some(span));
    }

    /// An assignment as a statement, a frame argument or a definition item.
    fn assignment(&mut self, pair: Pair<Rule>, parent: Option<u32>) {
        let span = pair_range(&pair);
        let mut inner = pair.clone().into_inner();
        let target = inner.next().expect("an assignment has a target");
        if target.as_rule() == Rule::variable_single_char {
            // `X10` inside a frame instruction or a definition.
            let value = inner.next().map(|p| pair_range(&p));
            self.push(parent, WordKind::Address, span, Some(pair_range(&target)), None, value);
            return;
        }
        let (name, index) = self.target(&target);
        let value = inner.next().map(|p| pair_range(&p));
        // `ACC[X]=50` sets a modal value of the axis and is no variable.
        let setting =
            index.is_some() && crate::axis_settings::AxisSetting::from_command(&self.line[name.clone()]).is_some();
        let kind = if setting {
            WordKind::AxisSetting
        } else {
            WordKind::Assignment
        };
        let word = self.push(parent, kind, span, Some(name), index, value);
        self.strings(pair, word);
    }

    /// The name and index ranges of an assignment target.
    fn target(&self, target: &Pair<Rule>) -> (Range<usize>, Option<Range<usize>>) {
        match target.as_rule() {
            Rule::variable_array => {
                let mut parts = target.clone().into_inner();
                let name = parts.next().map(|p| pair_range(&p)).expect("an array has a name");
                let index = parts.next().map(|p| pair_range(&p));
                (name, index)
            }
            Rule::variable => (pair_range(target), None),
            rule => unreachable!("an assignment target is no {rule:?}"),
        }
    }

    fn call(&mut self, pair: Pair<Rule>) {
        let span = pair_range(&pair);
        // The kind follows the refusal of the check, which reads the same call.
        if crate::block_check::is_unseparated_words(&crate::types::Pair::from(pair.clone()), self.registry) {
            return self.unseparated_words(&pair, None);
        }
        let (mut path, mut target, mut repetitions) = (None, None, None);
        let mut pcall = false;
        for part in pair.into_inner() {
            match part.as_rule() {
                Rule::pcall_kw => pcall = true,
                Rule::call_path => path = Some(part),
                Rule::call_target => target = Some(part),
                Rule::call_repetitions => repetitions = Some(part),
                rule => unreachable!("a call holds no {rule:?}"),
            }
        }
        let target = target.expect("a call has a call_target");
        let target_range = pair_range(&target);
        let name = pair_range(&target.clone().into_inner().next().expect("a call_target has a name"));
        let value = self.line[name.end..target_range.end]
            .find('(')
            .map(|open| name.end + open..target_range.end);
        if value.is_none() && !pcall && repetitions.is_none() {
            let upper = self.line[name.clone()].to_uppercase();
            if let Some((group, _)) = crate::modal_groups::classify_g_command(&upper) {
                let word = self.push(None, WordKind::GCommand, span, Some(name), None, None);
                self.words[word as usize].group = Some(group);
                return;
            }
        }
        let word = self.push(None, WordKind::Call, span, Some(name), None, value);
        if let Some(path) = path {
            let range = pair_range(&path);
            self.push(Some(word), WordKind::Path, range.clone(), None, None, Some(range));
        }
        self.strings(target, word);
        if let Some(repetitions) = repetitions {
            let range = pair_range(&repetitions);
            let count = repetitions.clone().into_inner().next().expect("a repeat count");
            let value = match count.as_rule() {
                Rule::call_repetitions_literal => range.start + 1..range.end,
                Rule::expression => pair_range(&count),
                rule => unreachable!("a repeat count is no {rule:?}"),
            };
            let name = Some(range.start..range.start + 1);
            let child = self.push(Some(word), WordKind::Repetitions, range, name, None, Some(value));
            self.strings(repetitions, child);
        }
    }

    fn frame(&mut self, pair: Pair<Rule>) {
        let span = pair_range(&pair);
        let mut inner = pair.into_inner();
        let keyword = inner.next().map(|p| pair_range(&p));
        let word = self.push(None, WordKind::Frame, span, keyword, None, None);
        for argument in inner {
            match argument.as_rule() {
                Rule::assignment => self.assignment(argument, Some(word)),
                Rule::unseparated_words => self.unseparated_words(&argument, Some(word)),
                rule => unreachable!("a frame instruction holds no {rule:?}"),
            }
        }
    }

    fn definition(&mut self, pair: Pair<Rule>) {
        let span = pair_range(&pair);
        let def = span.start..span.start + 3;
        let word = self.push(None, WordKind::Definition, span, Some(def), None, None);
        for item in pair.into_inner() {
            match item.as_rule() {
                Rule::assignment | Rule::assignment_multi => self.assignment(item, Some(word)),
                Rule::variable | Rule::variable_array => {
                    let (name, index) = self.target(&item);
                    self.push(
                        Some(word),
                        WordKind::Declaration,
                        pair_range(&item),
                        Some(name),
                        index,
                        None,
                    );
                }
                // The type and the attributes lie inside the definition word.
                Rule::data_type | Rule::def_attr => {}
                rule => unreachable!("a definition holds no {rule:?}"),
            }
        }
    }

    /// PROC, EXTERN or REDEF: one word, the keyword as its name and the rest as its value.
    fn declaration_line(&mut self, pair: Pair<Rule>) {
        let span = pair_range(&pair);
        let keyword = pair_range(
            &pair
                .clone()
                .into_inner()
                .next()
                .expect("a declaration starts with its keyword"),
        );
        let value = self.rest_after(keyword.end, span.end);
        let word = self.push(None, WordKind::Definition, span, Some(keyword), None, value);
        self.strings(pair, word);
    }

    fn control(&mut self, pair: Pair<Rule>) {
        match pair.as_rule() {
            Rule::goto_statement => self.jump(pair, None),
            Rule::gotos_statement => {
                let span = pair_range(&pair);
                self.push(None, WordKind::Jump, span.clone(), Some(span), None, None);
            }
            Rule::return_statement => {
                let span = pair_range(&pair);
                let keyword = pair_range(&pair.clone().into_inner().next().expect("RET starts with its keyword"));
                let value = self.rest_after(keyword.end, span.end);
                let word = self.push(None, WordKind::Jump, span, Some(keyword), None, value);
                self.strings(pair, word);
            }
            Rule::if_goto_statement => {
                let span = pair_range(&pair);
                let mut inner = pair.into_inner();
                let condition = inner.next().expect("IF has a condition");
                // The rule spells IF as a literal, so it has no pair of its own.
                let name = span.start..span.start + 2;
                let value = Some(pair_range(&condition));
                let word = self.push(None, WordKind::Control, span, Some(name), None, value);
                self.strings(condition, word);
                for jump in inner {
                    self.jump(jump, Some(word));
                }
            }
            Rule::case_statement => {
                let span = pair_range(&pair);
                let mut parts = pair.into_inner();
                let keyword = pair_range(&parts.next().expect("CASE starts with its keyword"));
                let expression = parts.next().expect("CASE has an expression");
                let value = Some(pair_range(&expression));
                let word = self.push(None, WordKind::Control, span, Some(keyword), None, value);
                self.strings(expression, word);
                for part in parts {
                    match part.as_rule() {
                        Rule::of_kw => {}
                        Rule::case_arm | Rule::case_default => {
                            for inner in part.into_inner() {
                                match inner.as_rule() {
                                    Rule::goto_statement => self.jump(inner, Some(word)),
                                    // The constant and DEFAULT lie inside the CASE word.
                                    Rule::value | Rule::based_integer | Rule::default_kw => {}
                                    rule => unreachable!("a CASE arm holds no {rule:?}"),
                                }
                            }
                        }
                        rule => unreachable!("CASE holds no {rule:?}"),
                    }
                }
            }
            // A structure statement spans lines; a head or closer alone is a structure_line.
            rule => unreachable!("one line holds no {rule:?}"),
        }
    }

    fn jump(&mut self, pair: Pair<Rule>, parent: Option<u32>) {
        let span = pair_range(&pair);
        let mut inner = pair.into_inner();
        let keyword = pair_range(&inner.next().expect("a jump starts with its keyword"));
        let target = pair_range(&inner.next().expect("a jump has a target"));
        let word = self.push(parent, WordKind::Jump, span, Some(keyword), None, Some(target.clone()));
        self.push(
            Some(word),
            WordKind::JumpTarget,
            target.clone(),
            None,
            None,
            Some(target),
        );
    }

    fn structure_line(&mut self, pair: Pair<Rule>) {
        for part in pair.into_inner() {
            match part.as_rule() {
                Rule::skip_marker => self.skip_marker(&part),
                Rule::block_number => self.block_number(&part),
                Rule::comment => self.comment(&part),
                Rule::synchronized_action => self.synchronized_action(part),
                Rule::structure_word => {
                    let span = pair_range(&part);
                    self.push(None, WordKind::Control, span.clone(), Some(span), None, None);
                }
                Rule::if_head | Rule::while_head | Rule::until_line | Rule::for_head => {
                    let span = pair_range(&part);
                    let keyword = pair_range(
                        &part
                            .clone()
                            .into_inner()
                            .next()
                            .expect("a head starts with its keyword"),
                    );
                    let value = self.rest_after(keyword.end, span.end);
                    let word = self.push(None, WordKind::Control, span, Some(keyword), None, value);
                    self.strings(part, word);
                }
                rule => unreachable!("a structure line holds no {rule:?}"),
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
                self.push(Some(parent), WordKind::String, range, None, None, Some(content));
            }
        }
    }
}

/// The G group of a G word as written (`G01`, `g1`, `GFRAME[2]`).
fn g_group(text: &str) -> Option<&'static str> {
    crate::modal_groups::classify_g_command(&crate::modal_groups::normalize_g_command(text)).map(|(group, _)| group)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    type Text = Option<String>;

    fn t(text: &str) -> Text {
        Some(text.to_string())
    }

    /// `(kind, whole, name, index, value)` as text, for every word of `line`.
    fn words(line: &str) -> Vec<(&'static str, String, Text, Text, Text)> {
        let text = |r: &Option<Range<usize>>| r.as_ref().map(|r| line[r.clone()].to_string());
        map_line(line)
            .words
            .iter()
            .map(|w| {
                (
                    w.kind.name(),
                    line[w.span.clone()].to_string(),
                    text(&w.name),
                    text(&w.index),
                    text(&w.value),
                )
            })
            .collect()
    }

    fn assert_words(cases: &[(&str, &[(&str, &str, Text, Text, Text)])]) {
        for (line, expected) in cases {
            let expected: Vec<_> = expected
                .iter()
                .map(|(k, w, n, i, v)| (*k, w.to_string(), n.clone(), i.clone(), v.clone()))
                .collect();
            assert_eq!(words(line), expected, "{line:?}");
        }
    }

    #[test]
    fn names_indices_and_values() {
        assert_words(&[
            ("X10.5", &[("address", "X10.5", t("X"), None, t("10.5"))]),
            (
                "JERKLIM[RA1]=100 + 50",
                &[(
                    "axis_setting",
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
            (
                "/1 N 20 X1",
                &[
                    ("skip", "/1", t("/"), None, t("1")),
                    ("block_number", "N 20", t("N"), None, t("20")),
                    ("address", "X1", t("X"), None, t("1")),
                ],
            ),
        ]);
    }

    #[test]
    fn strings_in_conditions_and_returns_are_words() {
        assert_words(&[
            (
                "IF S1==\"M30\" GOTOF EE",
                &[
                    ("control", "IF S1==\"M30\" GOTOF EE", t("IF"), None, t("S1==\"M30\"")),
                    ("string", "\"M30\"", None, None, t("M30")),
                    ("jump", "GOTOF EE", t("GOTOF"), None, t("EE")),
                    ("jump_target", "EE", None, None, t("EE")),
                ],
            ),
            (
                "WHILE S1<>\"x\"",
                &[
                    ("control", "WHILE S1<>\"x\"", t("WHILE"), None, t("S1<>\"x\"")),
                    ("string", "\"x\"", None, None, t("x")),
                ],
            ),
            (
                "UNTIL S1==\"G1 X5\" ; c",
                &[
                    ("control", "UNTIL S1==\"G1 X5\"", t("UNTIL"), None, t("S1==\"G1 X5\"")),
                    ("string", "\"G1 X5\"", None, None, t("G1 X5")),
                    ("comment", "; c", t(";"), None, t(" c")),
                ],
            ),
            (
                "IF S1==\"a\"",
                &[
                    ("control", "IF S1==\"a\"", t("IF"), None, t("S1==\"a\"")),
                    ("string", "\"a\"", None, None, t("a")),
                ],
            ),
            (
                "CASE (S1==\"M30\") OF 1 GOTOF AA DEFAULT GOTOF BB",
                &[
                    (
                        "control",
                        "CASE (S1==\"M30\") OF 1 GOTOF AA DEFAULT GOTOF BB",
                        t("CASE"),
                        None,
                        t("(S1==\"M30\")"),
                    ),
                    ("string", "\"M30\"", None, None, t("M30")),
                    ("jump", "GOTOF AA", t("GOTOF"), None, t("AA")),
                    ("jump_target", "AA", None, None, t("AA")),
                    ("jump", "GOTOF BB", t("GOTOF"), None, t("BB")),
                    ("jump_target", "BB", None, None, t("BB")),
                ],
            ),
            (
                "RET(\"LBL\", 1)",
                &[
                    ("jump", "RET(\"LBL\", 1)", t("RET"), None, t("(\"LBL\", 1)")),
                    ("string", "\"LBL\"", None, None, t("LBL")),
                ],
            ),
        ]);
    }

    #[test]
    fn repeat_counts_and_call_paths_are_child_words() {
        assert_words(&[
            (
                "FOO P3",
                &[
                    ("call", "FOO P3", t("FOO"), None, None),
                    ("repetitions", "P3", t("P"), None, t("3")),
                ],
            ),
            (
                "PCALL /_N_WKS_DIR/FOO(1, \"a\") P=R1+1",
                &[
                    (
                        "call",
                        "PCALL /_N_WKS_DIR/FOO(1, \"a\") P=R1+1",
                        t("FOO"),
                        None,
                        t("(1, \"a\")"),
                    ),
                    ("path", "/_N_WKS_DIR/", None, None, t("/_N_WKS_DIR/")),
                    ("string", "\"a\"", None, None, t("a")),
                    ("repetitions", "P=R1+1", t("P"), None, t("R1+1")),
                ],
            ),
        ]);
        let parents: Vec<_> = map_line("PCALL /A/FOO P2").words.iter().map(|w| w.parent).collect();
        assert_eq!(parents, [None, Some(0), Some(0)]);
    }

    #[test]
    fn parents_and_groups() {
        let mapped = map_line("IF R1 > 2 GOTOF LBL1");
        let parents: Vec<_> = mapped.words.iter().map(|w| (w.kind, w.parent)).collect();
        assert_eq!(
            parents,
            [
                (WordKind::Control, None),
                (WordKind::Jump, Some(0)),
                (WordKind::JumpTarget, Some(1))
            ]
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
    fn line_kinds() {
        for (line, kind) in [
            ("", BlockKind::Blank),
            ("  \t", BlockKind::Blank),
            ("; only", BlockKind::Comment),
            ("N10 X1", BlockKind::Statement),
            ("LBL:", BlockKind::Statement),
            ("WHILE R1<3 ; loop", BlockKind::Structure),
            ("ENDWHILE", BlockKind::Structure),
            ("FOR R1=1 TO 10", BlockKind::Structure),
            ("FOR R1=1 TO3", BlockKind::Structure),
            ("UNTIL R1>3", BlockKind::Structure),
            ("DEF REAL A", BlockKind::Definition),
            ("EXTERN FOO(INT)", BlockKind::Definition),
            ("PROC MOVE(INT A) SAVE", BlockKind::Proc),
            ("X1 ELSE", BlockKind::Unparsed),
            ("LBL: WHILE R1<3", BlockKind::Unparsed),
            ("/N10 G1 X1 (bad", BlockKind::Unparsed),
            ("/10 X1", BlockKind::Unparsed),
            // A refused block keeps the kind and words the grammar gives it.
            ("N10G55", BlockKind::Statement),
            ("/", BlockKind::Statement),
            ("/9", BlockKind::Statement),
            ("/1 N10 G1 X1", BlockKind::Statement),
            ("/ ; note", BlockKind::Statement),
        ] {
            assert_eq!(map_line(line).kind, kind, "{line:?}");
        }
        assert!(map_line("X1 ELSE").words.is_empty());
    }

    /// The diagnostic of `line` as line 1 of a program with the subprograms `names`.
    fn diagnostic(line: &str, names: &[&str]) -> Option<String> {
        let subprograms = names.iter().map(|name| (name.to_string(), "M17\n")).collect();
        let mapper = SourceMapper::new(line, subprograms, None).unwrap();
        let chunks = mapper.map_all(MAP_CHUNK_BLOCKS);
        chunks[0].blocks.diagnostic.get(0).map(str::to_string)
    }

    #[test]
    fn diagnostics_are_the_refusals_of_the_block_check() {
        for (line, part) in [
            ("G1 MIRROR X0", "The frame instruction MIRROR after another statement"),
            ("G0 X1 TRANS X5", "The frame instruction TRANS after another statement"),
            ("CALL FOO", "FOO follows the call CALL"),
            ("DEFINE XX AS Y", "XX follows the call DEFINE"),
            ("DEFINE X AS Y", "The word 'X' is not supported"),
            (
                "X1 WHEN TRUE DO M3",
                "A synchronized action in a block with other words",
            ),
            ("ID=1 EVERY $AA_IM[X]>5", "A synchronized action without DO"),
            ("N10G55", "The words of a block must be separated by a space"),
            ("TRANS X1Y2", "The word 'X1Y2' is not supported"),
            ("ACC=50", "ACC without an axis index"),
            ("R1=VELOLIM", "VELOLIM without an axis index"),
            ("R1=ACC[X]", "ACC can be set but not read back"),
            ("ACCLIMA[X]=50", "couplings are not modelled"),
            ("JERKLIM[SPI(1)]=50", "JERKLIM has no spindle form"),
            ("ACC[S]=50", "ACC[S] for a spindle"),
            ("ACC[X]=SET(1,2)", "SET or REP on ACC"),
            ("DEF REAL JERKLIM", "names the per-axis setting JERKLIM"),
            ("REPEATB LBL1", "LBL1 follows the call REPEATB"),
            ("P3 FOO", "P3 before the call FOO"),
            ("P=3 FOO", "P=3 before the call FOO"),
            ("TOFRAME", "The frame rotation TOFRAME"),
            ("G999 X1", "'G999' is not a G code"),
            ("X1 G58", "G58 after another statement"),
            ("RET(\"LBL\", 1)", "RET with arguments"),
            ("M1 M2 M3 M4 M5 M6", "Too many M commands"),
            ("N20G1X3 Y0 Z0", "The word 'N20G1X3'"),
            ("FOO P0", "repetitions must be an integer from 1 to 9999"),
            ("PCALL SOFT", "SOFT is a G command, not a subprogram"),
            ("PCALL G64", "The word 'G64' is not supported"),
            ("PRESETON(X, 1) Y2", "PRESETON must be alone in the block"),
            ("PRESETON(X)", "PRESETON takes one to eight pairs"),
            ("FGROUP(X) P2", "FGROUP is a predefined procedure"),
            ("/1 N10 G1 X1", "The block skip marker '/1'"),
            ("/", "The block skip marker '/'"),
            ("ENDIF", "ENDIF without a preceding IF"),
            ("IF R1>2", "IF is never closed"),
            ("/ ENDIF", "A block skip marker on the ENDIF line"),
            ("X1 ELSE", "ELSE must start its own block"),
        ] {
            let found = diagnostic(line, &[]);
            assert!(
                found.as_deref().is_some_and(|text| text.contains(part)),
                "{line:?} gave {found:?}"
            );
        }
        for line in [
            "G1 X1 M3 M4 M5 M8 M9",
            "FOO P3",
            "PCALL /A/FOO(1) P=2",
            "L10",
            "TRANS X1",
            "MSG(\"N10G55\")",
            "IF R1>2 GOTOF AA",
            "RET",
        ] {
            assert_eq!(diagnostic(line, &[]), None, "{line:?}");
        }
    }

    #[test]
    fn a_supplied_subprogram_name_is_a_call() {
        assert!(diagnostic("A1B", &[]).unwrap().contains("The word 'A1B'"));
        assert_eq!(diagnostic("A1B", &["a1b"]), None);
        assert_eq!(diagnostic("N10 A1B ; call", &["A1B"]), None);
        // Another name does not excuse the word.
        assert!(diagnostic("A1B", &["OTHER"]).is_some());
    }

    #[test]
    fn a_structure_error_is_on_the_block_the_scan_names() {
        let program = "G0 X1\nIF R1>2\nX2\nWHILE R1<3\nX3\nENDIF\n";
        let mapper = SourceMapper::new(program, Vec::new(), None).unwrap();
        let chunks = mapper.map_all(MAP_CHUNK_BLOCKS);
        let diagnostics: Vec<Option<&str>> = (0..6).map(|i| chunks[0].blocks.diagnostic.get(i)).collect();
        let expected = crate::structure_scan::check_structures(program).err().unwrap();
        assert_eq!(expected.location().unwrap().line, 6);
        assert_eq!(diagnostics[5], Some(expected.details().as_str()));
        assert!(diagnostics[..5].iter().all(Option::is_none), "{diagnostics:?}");
        // A subprogram is scanned on its own.
        let mapper = SourceMapper::new("X1\n", vec![("SUB".to_string(), "X1\nENDLOOP\n")], None).unwrap();
        let chunks = mapper.map_all(MAP_CHUNK_BLOCKS);
        assert_eq!(chunks[0].blocks.diagnostic.get(0), None);
        assert!(chunks[0].blocks.diagnostic.get(2).unwrap().contains("ENDLOOP without"));
    }

    /// Lines of every construct the grammar reads, and some it does not.
    pub(crate) fn fixture_lines() -> Vec<&'static str> {
        vec![
            "",
            "   ",
            "; comment",
            "N10 G1 X1.5 Y-2 Z.5 F100 ; move",
            "N 20 X1",
            "LBL1: X1",
            "LBL1:",
            "x100 g1 m3",
            "G01 X=R1+1 Y=IC(2) Z=(R2*2)",
            "JERKLIM[RA1]=100 + 50",
            "ACC[X]=50 JERKLIM[Y]=120 VELOLIM[Z]=80 FGREF[X]=57.296",
            "ACC[X]=0",
            "ACC=50",
            "R1=ACC",
            "R1=ACC[X]+1",
            "ACCLIMA[X]=50",
            "R1=JERKLIMA[X]",
            "ACC[S1]=50",
            "ACC[SPI(1)]=50",
            "JERKLIM[S]=50",
            "VELOLIM[X]=SET(1,2)",
            "VELOLIMA[X]=REP(1)",
            "DEF REAL ACC",
            "DEF REAL VELOLIM[3]",
            "DEF REAL JERKLIM=5",
            "DEF INT ACCLIMA[2]=SET(1,2)",
            "FOR ACC[X]=1 TO 2",
            "FOR ACC=1 TO 2",
            "FOR PW=1 TO 2",
            "FOR X=1 TO 2",
            "WHEN $AA_IM[X]>5 DO M8",
            "ID=1 WHENEVER R1>1 DO R2=1",
            "G1 X1 DO M3 ; action",
            "DO",
            "G54 N10G55",
            "M3S1000",
            "G1 F1000 X10 Y2O",
            "X1 Y",
            "Q7(1)",
            "_1",
            "X=(5)N10",
            "M30B=-2",
            "Q7=5",
            "M3ACC[X]=50",
            "TRANS X1Y2",
            "ROT X10Y20",
            "G1 F100 Z=IC(-10)E=IC(2)",
            "T=\"A\"M6",
            "P3",
            "P3 Y2O",
            "Y2O FOO",
            "A1B A1B S1000 IC(2) IC(2)",
            "N10 \u{FEFF}G1 X1",
            "$MA_X[AX1]=2",
            "R1=R2*2 R3=SIN(30)",
            "T=\"TOOL 1\" D1",
            "T1 M6",
            "ARR[1]=SET(1,2,3)",
            "ARR[0]=REP(0)",
            "MSG(\"M30 F100\")",
            "MSG(\"a\"<<R1<<\"b\")",
            "CYCLE800(1,\"TC\",0,57)",
            "FOO",
            "FOO P3",
            "FOO(1) P=2",
            "PCALL /A/B/FOO(1, \"x\") P=R1",
            "L10 P2",
            "BSPLINE X1 PW=2",
            "GFRAME[2] G54",
            "TRANS X10 Y=R1",
            "ATRANS",
            "ROT RPL=45",
            "G58 X1",
            "DEF REAL A=1, B[3]",
            "DEF STRING[10] S=\"abc\"",
            "DEF NCK INT COUNT",
            "PROC MOVE(INT A, VAR REAL B, STRING[5] S=\"x\") SAVE",
            "EXTERN FOO(INT)",
            "REDEF $MA_X APWP 2",
            "GOTOF LBL1",
            "GOTOB N10",
            "GOTOS",
            "RET",
            "RET(\"LBL\", 1)",
            "IF R1>2 GOTOF AA",
            "IF R1>2 GOTOF AA IF R1<0 GOTOB BB",
            "IF S1==\"M30\" GOTOF EE",
            "CASE R1 OF 1 GOTOF AA 2 GOTOF BB DEFAULT GOTOF CC",
            "IF R1>2",
            "IF R1>2 ; why",
            "N10 IF (R1>2) AND (R2<1)",
            "ELSE",
            "ELSE ; c",
            "ENDIF",
            "N10 ENDIF",
            "WHILE R1<3",
            "WHILE S1<>\"x\" ; c",
            "ENDWHILE",
            "FOR R1=1 TO 10",
            "FOR R1=1 TO3",
            "ENDFOR",
            "LOOP",
            "ENDLOOP",
            "REPEAT",
            "UNTIL R1>3",
            "UNTIL R1>3 ; c",
            "/ X1",
            "/1 N10 G1 X1",
            "/",
            "/9 ; c",
            "/ IF R1>2",
            "/ ENDIF",
            "/N10 G1 X1 (bad",
            "/10 X1",
            "N10G55",
            "N20G1X3 Y0 Z0",
            "X10Y20",
            "G1 MIRROR X0",
            "CALL FOO",
            "P3 FOO",
            "TOFRAME",
            "G999 X1",
            "M1 M2 M3 M4 M5 M6",
            "X1 ELSE",
            "X1 ENDIF",
            "LBL: WHILE R1<3",
            "LBL: ENDIF",
            "WHILE R1<3 X1",
            "LOOP X1",
            "ENDIF X1",
            "REPEAT LBL1 LBL2 P=2",
            "IFR1>2",
            "WHILER1<3",
            "FORR1=1 TO 3",
            "ELSEX",
            "MSG(1",
            "S1=100",
            "X=",
            "\u{FEFF}X1",
            "; Ø 12 mm",
            "MSG(\"Hinweis: Düse 🙂\")",
        ]
    }

    /// Token soup: random words with and without spaces between them.
    pub(crate) fn soup_lines(count: usize, seed: u64) -> Vec<String> {
        let tokens = [
            "N10",
            "N",
            "10",
            "X5",
            "X",
            "Y1",
            "=",
            "5",
            "-3",
            "2.5",
            ".5",
            "AND",
            "OR",
            "TRANS",
            "ROT",
            "DEF",
            "REAL",
            "IC(2)",
            "(3*R1)",
            "(",
            ")",
            "*",
            "+",
            "/",
            "/1",
            "LBL:",
            ";c",
            ";Ø",
            "G1",
            "G58",
            "G999",
            "M3",
            "M30",
            "R1",
            "_V",
            "SIN(30)",
            "E",
            "F100",
            "IF",
            "ELSE",
            "ENDIF",
            "WHILE",
            "ENDWHILE",
            "FOR",
            "TO",
            "TO3",
            "ENDFOR",
            "LOOP",
            "ENDLOOP",
            "REPEAT",
            "UNTIL",
            "GOTOF",
            "GOTOB",
            "CASE",
            "OF",
            "DEFAULT",
            "RET",
            "T",
            "\"s\"",
            "[",
            "]",
            ",",
            "<",
            "==",
            "x5",
            "n10",
            "G01",
            "M03",
            "BSPLINE",
            "CALLED",
            "N10G55",
            "P2",
            "P=2",
            "PCALL",
            "MSG(\"a\")",
            "FOO(1)",
            "PROC",
            "EXTERN",
            "TOFRAME",
            "MIRROR",
            "\t",
            "R1=1",
            "R1>2",
            "<<",
            "ROTS",
            "AROT",
            "SCALE",
            "RPL=10",
            "Y20",
            "Z3",
            "G25",
            "FGREF[X]",
            "SIN(1,2)",
            "BAR(1)",
            "SUBSTR(\"a\")",
            "A[1,2,3,4]",
            "CTRANS(X,1)",
            "$AA_IW[X]",
            "$PI",
            "$PI[1]",
            "$PI=3",
            "TRUE=5",
            "R1='H7F'",
            "'B1'",
            "false[1]",
            "M6",
            "M07",
            "COOL",
            "TC",
            "BAR",
            "PLC",
            "PLC=IC(1)",
            "PLC=\"s\"",
            "FOO(\"abc\",1)",
            "FOO(\"a,,b\",1)",
            "FOO(,1)",
            "MSG(\"a\"<<AXNAME(\"X\"))",
            "BAR(GETT(\"T\",1))",
            "CYCLE(1,,3)",
            "SIN(\"a\")",
            "SIN(,1)",
            "STRING[5]",
            "STR1=1",
            "VAR1=\"x\"",
            "PW",
            "$P_X[1]=\"c\"",
            "PLC=<<R1",
            "PLC[1]=R1<<R1",
            "PLC=SUBSTR(\"abc\",1,1)",
            "PLC=(SUBSTR(\"abc\",1,1))",
            "R1=FGREF[X]",
            "X=1+fgref[x]",
            "R1=WW[1,2,3,4]",
            "VV[0]=R1",
            "R1=R1+SIN(0)*2",
            "R1=SIN(R1<<R1)",
            "R1=CTRANS(X,1)",
            "$AA_IW[X]=1",
            "R1=1+\"abc\"",
            "MSG(\"A",
            "B\")",
            // #140: words without a blank, and names that are no call or no variable.
            "M3S1000",
            "X10Y20",
            "X10.5Y20.5",
            "X-10Y-20",
            "X=10Y=20",
            "Y2O",
            "X1Y",
            "X1MSG(1)",
            "R10",
            "Q7(1)",
            "_1",
            "A1B",
            "M3M8",
            "M30B=-2",
            "X10Y=20",
            "Q7=5",
            "Q7=\"a\"",
            "R1=M30B",
            "M3ACC[X]=50",
            "Z=IC(-10)E=IC(2)",
            "T=\"A\"M6",
            "X1EX3",
            // #168: the per-axis settings and their refusals.
            "ACC[X]=50",
            "ACC[X]=0",
            "JERKLIM[Y]=150.5",
            "VELOLIM[X]=101",
            "jerklim[x]=R1",
            "ACC=50",
            "ACC",
            "VELOLIM",
            "R1=ACC",
            "R1=JERKLIM[X]",
            "ACCLIMA[X]=50",
            "R1=VELOLIMA[X]",
            "ACC[S1]=50",
            "ACC[S]=50",
            "VELOLIM[SPI(1)]=50",
            "JERKLIM[SPI(1)]=5",
            "ACC[X]=SET(1,2)",
            "FGREF[X]=REP(1)",
            "ACC[Q]=5",
            "ACC[X]=\"a\"",
            "ACC[X]=1",
            "PW=1",
            "X=1",
            // Synchronized actions.
            "WHEN",
            "WHENEVER",
            "EVERY",
            "FROM",
            "DO",
            "ID=1",
            "IDS=2",
            "$AA_IM[X]>5",
            // #141: a byte order mark inside the text.
            "\u{FEFF}",
        ];
        let mut seed = seed;
        let mut next = |bound: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % bound as u64) as usize
        };
        (0..count)
            .map(|_| {
                let mut line = String::new();
                for _ in 0..1 + next(6) {
                    line.push_str(tokens[next(tokens.len())]);
                    if next(4) != 0 {
                        line.push(' ');
                    }
                }
                line
            })
            .collect()
    }

    /// Whether the execution grammar reads `line` as one line of a program:
    /// as a block, or as a head or closer of a structure completed around it.
    fn execution_grammar_accepts(line: &str) -> bool {
        let parses = |rule: Rule, text: &str| NCParser::parse(rule, text).is_ok();
        if parses(Rule::single_line, line) {
            return true;
        }
        // A line break inside the text would let it close a wrapper and open another.
        if line.contains(['\n', '\r']) {
            return false;
        }
        [
            format!("{line}\nENDIF"),
            format!("{line}\nENDWHILE"),
            format!("{line}\nENDFOR"),
            format!("{line}\nENDLOOP"),
            format!("{line}\nUNTIL 1"),
            format!("IF 1\n{line}"),
            format!("IF 1\n{line}\nENDIF"),
            format!("WHILE 1\n{line}"),
            format!("FOR R1=1 TO 2\n{line}"),
            format!("LOOP\n{line}"),
            format!("REPEAT\n{line}"),
        ]
        .iter()
        .any(|program| parses(Rule::file, program))
    }

    /// The block check leaves a text unread when its characters show that no
    /// rule can refuse it. Reading every text must give the same diagnostics.
    #[test]
    fn a_text_the_check_leaves_unread_holds_no_refusal() {
        let soup = soup_lines(30_000, 0x94D0_49BB_1331_11EB);
        let served = Registry {
            is_subprogram: &|name| name == "FOO",
            is_required: &|_| false,
            missing_m_function: &|_| None,
            replaces_m_function: &|_| false,
            is_external: &|name| name == "PLC",
            main_program: true,
        };
        let plain = Registry {
            is_subprogram: &|_| false,
            is_external: &|_| false,
            ..served
        };
        let mut words = Vec::new();
        let mut refusals = std::collections::BTreeSet::new();
        for line in fixture_lines().into_iter().chain(soup.iter().map(String::as_str)) {
            for registry in [&served, &plain] {
                let skipping = map_line_into(line, 1, registry, None, &mut words).1;
                crate::block_check::READ_EVERYTHING.with(|flag| flag.set(true));
                let reading = map_line_into(line, 1, registry, None, &mut words).1;
                crate::block_check::READ_EVERYTHING.with(|flag| flag.set(false));
                assert_eq!(skipping, reading, "{line:?}");
                refusals.extend(reading);
            }
        }
        // The lines hold what each skipped rule refuses.
        for rule in [
            "a string cannot be assigned to it",
            "only a plain expression can be assigned to it",
            "a frame value can only be assigned",
            "single-character write is only allowed",
            "is a read-only actual position",
            "$PI is a constant (3.1415927); it cannot be assigned",
            "$PI is a constant; it takes no index",
            "TRUE is a constant (1); it cannot be assigned",
            "FALSE is a constant; it takes no index",
            "FGREF can be set but not read back",
            "without an axis index",
            "couplings are not modelled",
            "for a spindle",
            "SET or REP on",
            "Invalid number of indices",
            "cannot be used as a number",
            "expected a number but got the string",
            "does not take omitted arguments",
            "argument(s), but received",
        ] {
            assert!(refusals.iter().any(|refusal| refusal.contains(rule)), "{rule}");
        }
    }

    #[test]
    fn source_line_accepts_what_the_execution_grammar_accepts() {
        let soup = soup_lines(30_000, 0x9E37_79B9_7F4A_7C15);
        let lines = fixture_lines().into_iter().chain(soup.iter().map(String::as_str));
        let (mut accepted, mut refused) = (0, 0);
        for line in lines {
            if line.trim_matches([' ', '\t']).is_empty() {
                continue;
            }
            let map = NCParser::parse(Rule::source_line, line).is_ok();
            assert_eq!(map, execution_grammar_accepts(line), "{line:?}");
            if map {
                accepted += 1;
            } else {
                refused += 1;
            }
        }
        assert!(
            accepted > 1_000 && refused > 1_000,
            "{accepted} accepted, {refused} refused"
        );
    }

    #[test]
    fn every_byte_of_a_parsed_line_is_in_a_top_level_word() {
        let soup = soup_lines(30_000, 0x2545_F491_4F6C_DD1D);
        let lines = fixture_lines().into_iter().chain(soup.iter().map(String::as_str));
        let mut parsed = 0;
        for line in lines {
            let mapped = map_line(line);
            if matches!(mapped.kind, BlockKind::Unparsed | BlockKind::Blank) {
                assert!(mapped.words.is_empty(), "{line:?}");
                continue;
            }
            parsed += 1;
            let mut covered = vec![false; line.len()];
            let mut previous_start = 0;
            let mut top_level_end = 0;
            for (index, word) in mapped.words.iter().enumerate() {
                assert!(
                    word.span.start < word.span.end && word.span.end <= line.len(),
                    "{line:?}"
                );
                // Words are in source order, a parent before its children.
                assert!(word.span.start >= previous_start, "{line:?}: {:?}", mapped.words);
                previous_start = word.span.start;
                for part in [&word.name, &word.index, &word.value].into_iter().flatten() {
                    assert!(
                        word.span.start <= part.start && part.end <= word.span.end,
                        "{line:?}: {word:?}"
                    );
                }
                match word.parent {
                    None => {
                        // Top-level words do not overlap.
                        assert!(word.span.start >= top_level_end, "{line:?}: {:?}", mapped.words);
                        top_level_end = word.span.end;
                        covered[word.span.clone()].fill(true);
                    }
                    Some(parent) => {
                        let parent = &mapped.words[parent as usize];
                        assert!((parent as *const Word) < (&mapped.words[index] as *const Word));
                        assert!(
                            parent.span.start <= word.span.start && word.span.end <= parent.span.end,
                            "{line:?}: {word:?} outside {parent:?}"
                        );
                    }
                }
            }
            // No separator stands between words: only spaces and tabs are outside them.
            for (offset, byte) in line.bytes().enumerate() {
                assert!(
                    covered[offset] || byte == b' ' || byte == b'\t',
                    "{line:?}: byte {offset} is in no word: {:?}",
                    mapped.words
                );
            }
        }
        assert!(parsed > 1_000, "{parsed} lines parsed");
    }

    /// Every block row of `chunks` as `(id, source, line, start, end, next, kind, diagnostic)`.
    type BlockRow = (u32, u32, u32, u64, u64, u64, u8, Option<String>);
    /// Every word row, with its ranges and the two dictionary columns as text.
    type WordRow = (
        u32,
        u32,
        Option<u32>,
        u8,
        Option<String>,
        Option<String>,
        Range<u64>,
        [Option<Range<u64>>; 3],
    );

    fn rows(chunks: &[Chunk]) -> (Vec<BlockRow>, Vec<WordRow>) {
        let (mut blocks, mut words) = (Vec::new(), Vec::new());
        for chunk in chunks {
            let b = &chunk.blocks;
            for i in 0..b.block_id.len() {
                blocks.push((
                    b.block_id[i],
                    b.source[i],
                    b.line[i],
                    b.start[i],
                    b.end[i],
                    b.next[i],
                    b.kind[i],
                    b.diagnostic.get(i).map(str::to_string),
                ));
            }
            let w = &chunk.words;
            for i in 0..w.block_id.len() {
                words.push((
                    w.block_id[i],
                    w.word[i],
                    w.parent_valid.get(i).then(|| w.parent[i]),
                    w.kind[i],
                    w.address.get(i).map(str::to_string),
                    w.group.get(i).map(str::to_string),
                    w.start[i]..w.end[i],
                    [w.name.get(i), w.index.get(i), w.value.get(i)],
                ));
            }
        }
        (blocks, words)
    }

    /// A program of every fixture line and soup, with mixed line ends.
    fn mixed_program(soup: usize) -> String {
        let soup = soup_lines(soup, 0xD1B5_4A32_D192_ED03);
        let mut program = String::from("\u{FEFF}");
        let lines = fixture_lines().into_iter().chain(soup.iter().map(String::as_str));
        for (index, line) in lines.enumerate() {
            program.push_str(line.trim_start_matches('\u{FEFF}'));
            program.push_str(if index % 3 == 0 { "\r\n" } else { "\n" });
        }
        program.push_str("M30");
        program
    }

    #[test]
    fn chunked_maps_equal_the_map_in_one_chunk() {
        let program = mixed_program(1200);
        let subprograms = || {
            vec![
                ("zeta".to_string(), "PROC ZETA\nX1\nA1B\nM17\n"),
                ("A1B".to_string(), "X1\r\n\r\nIF R1\nM17"),
            ]
        };
        let mapper = SourceMapper::new(program.as_str(), subprograms(), None).unwrap();
        let whole = rows(&mapper.map_all(usize::MAX));
        let total = whole.0.len();
        assert_eq!(total, crate::block_ids::line_count(&program) + 8);
        // Ids are the row numbers, and every block and line end tiles its source.
        for (row, block) in whole.0.iter().enumerate() {
            assert_eq!(block.0 as usize, row);
        }
        for chunk_blocks in [1, 7, 64, 1000] {
            let chunks = mapper.map_all(chunk_blocks);
            assert_eq!(chunks.len(), total.div_ceil(chunk_blocks));
            assert_eq!(rows(&chunks), whole, "chunks of {chunk_blocks}");
        }
        // Batches cut the same rows, each chunk within one batch.
        for (batch_blocks, chunk_blocks) in [(10, 4), (10, 64), (333, 100)] {
            let plan: Vec<ChunkSpec> = mapper.plan(batch_blocks, chunk_blocks).collect();
            let mut in_batch = 0;
            for spec in &plan[..plan.len() - 1] {
                in_batch += spec.blocks();
                assert!(spec.blocks() <= chunk_blocks && in_batch <= batch_blocks);
                assert_eq!(spec.ends_batch, in_batch == batch_blocks);
                in_batch %= batch_blocks;
            }
            assert!(plan.last().unwrap().ends_batch);
            let chunks: Vec<Chunk> = plan.iter().map(|spec| mapper.map_chunk(spec)).collect();
            assert_eq!(rows(&chunks), whole, "batches of {batch_blocks}");
        }
        // A region has the rows of the full map, with their ids.
        let main_lines = crate::block_ids::line_count(&program);
        for (first, last) in [
            (1, 1),
            (2, 9),
            (INDEX_STEP - 1, INDEX_STEP + 2),
            (main_lines - 3, main_lines + 50),
        ] {
            let region = SourceMapper::new(program.as_str(), subprograms(), Some((first, last))).unwrap();
            let (blocks, words) = rows(&region.map_all(5));
            let range = first - 1..last.min(main_lines);
            assert_eq!(blocks, whole.0[range.clone()], "lines {first} to {last}");
            let expected: Vec<&WordRow> = whole.1.iter().filter(|w| range.contains(&(w.0 as usize))).collect();
            assert_eq!(words.iter().collect::<Vec<_>>(), expected, "lines {first} to {last}");
            assert_eq!(region.block_counts(), [range.len(), 0, 0]);
        }
        assert!(main_lines > INDEX_STEP + 2);
    }

    #[test]
    fn block_ids_number_the_main_program_then_the_subprograms_by_name() {
        let subprograms = vec![
            ("zeta".to_string(), "PROC ZETA\nX1\nM17\n"),
            ("Alpha".to_string(), "PROC ALPHA\nM17"),
        ];
        let mapper = SourceMapper::new("X1\nALPHA\nZETA\n", subprograms, None).unwrap();
        assert_eq!(mapper.source_names(), ["", "Alpha", "zeta"]);
        assert_eq!(mapper.block_counts(), [3, 2, 3]);
        let (blocks, _) = rows(&mapper.map_all(MAP_CHUNK_BLOCKS));
        let placed: Vec<_> = blocks.iter().map(|b| (b.0, b.1, b.2)).collect();
        assert_eq!(
            placed,
            [
                (0, 0, 1),
                (1, 0, 2),
                (2, 0, 3),
                (3, 1, 1),
                (4, 1, 2),
                (5, 2, 1),
                (6, 2, 2),
                (7, 2, 3)
            ]
        );
        let duplicate = SourceMapper::new("X1", vec![("a".to_string(), ""), ("A".to_string(), "")], None);
        assert_eq!(
            duplicate.err().map(|error| error.to_string()).as_deref(),
            Some("Invalid subprograms: more than one entry for A (names are not case-sensitive)")
        );
        let unnamed = SourceMapper::new("X1", vec![(" ".to_string(), "")], None);
        assert_eq!(
            unnamed.err().map(|error| error.to_string()).as_deref(),
            Some("Invalid subprograms: an entry with an empty name")
        );
    }

    #[test]
    fn a_byte_order_mark_counts_only_at_the_start_of_a_source() {
        // A trailing mark is a line of its own, so the subprogram ids follow it.
        let mapper = SourceMapper::new("G0 X1\n\u{FEFF}", vec![("SUB".to_string(), "\u{FEFF}X1\n")], None).unwrap();
        let (blocks, _) = rows(&mapper.map_all(MAP_CHUNK_BLOCKS));
        let placed: Vec<_> = blocks.iter().map(|b| (b.0, b.1, b.3, b.4, b.6)).collect();
        assert_eq!(
            placed,
            [
                (0, 0, 0, 5, BlockKind::Statement as u8),
                (1, 0, 6, 9, BlockKind::Unparsed as u8),
                (2, 1, 3, 5, BlockKind::Statement as u8)
            ]
        );
    }

    #[test]
    fn kind_codes_are_the_positions_in_all() {
        for (code, kind) in BlockKind::ALL.iter().enumerate() {
            assert_eq!(*kind as usize, code);
        }
        for (code, kind) in WordKind::ALL.iter().enumerate() {
            assert_eq!(*kind as usize, code);
        }
        // Python names the kinds by position, so no two may share a name.
        let mut names: Vec<&str> = BlockKind::ALL.iter().map(|kind| kind.name()).collect();
        assert_eq!((names[0], names[6]), ("statement", "unparsed"));
        names.dedup();
        assert_eq!(names.len(), BlockKind::ALL.len());
    }
}
