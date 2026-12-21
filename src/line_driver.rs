//! Stage-1 line triage: the per-line fast path for structure-free programs.
//!
//! Real CAM output is >99.9% lines of the shape
//! `N38 X-45.414 Y-8.835 Z49. A=0.0 ELX=3083.63 ; comment` — no
//! expressions, no definitions, no control flow. Parsing such a line with
//! the full grammar costs microseconds and ~40 parse-tree pairs; a byte
//! scanner decodes it in nanoseconds. This module claims exactly those
//! trivial lines and hands every other line to pest. Jump-free programs
//! validate and execute with one line's parse state at a time; programs with
//! jumps retain the indexed, sparse-parse path.
//!
//! Scope: only programs without multi-line control structures
//! (IF/WHILE/FOR/LOOP/REPEAT blocks) take this path — the structure scan
//! decides. Labels, block numbers and the whole GOTO family remain
//! supported: jump statements are line-scoped, parse via pest, and resolve
//! against the line index built here.
//!
//! Correctness policy: the decoder is conservative (any unexpected byte
//! rejects the line to pest) and must replicate the interpreter's effects
//! exactly for the lines it claims; the differential test mode in
//! python/tests/test_stage1.py re-runs programs with the fast path
//! disabled and asserts identical output.

use crate::errors::{Cause, ParsingError, RunError};
use crate::interpret_rules::{
    canonical_block_number, insert_m_key, interpret_block, is_end_of_program_m_code, resolve_jump, scan_jump_targets,
    BlockFlow,
};
use crate::modal_groups::{classify_g_command, normalize_g_command};
use crate::state::{ColKind, State};
use crate::types::{NCParser, Pair, Rule, Value};
use pest::Parser;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;

#[cfg(feature = "bench-experiments")]
#[allow(dead_code)] // The CLI also compiles this private module; helpers are used via the library.
pub mod experiments;

/// Below this many bytes the parallel decode's thread hand-off and per-chunk
/// stitching cost more than the sequential scan saves, so small programs (all
/// of the test suite, most hand-written files) stay single-threaded.
const PARALLEL_MIN_BYTES: usize = 4 << 20; // 4 MiB

/// Below this many bytes the indexed driver runs jump-free programs. The
/// streaming driver decodes on a second thread, so it is as fast from about
/// 1 MiB up and within 0.3 ms below, and it retains no per-line state: every
/// jump-free program streams. NC_STREAM_MIN_BYTES overrides it (a huge value
/// pins the indexed driver).
const STREAMING_MIN_BYTES: usize = 0;

/// Below this many bytes the streaming driver's preflight and decode stay on
/// the calling thread; the thread hand-off costs more than it saves there.
const STREAM_PARALLEL_MIN_BYTES: usize = 64 << 10; // 64 KiB

type Output = crate::output::OutputRows;

/// One word of a decoded trivial line, in source order.
///
/// Every string field borrows a `&'a str` span of the program buffer, so pass
/// 1 does no per-word allocation. Keys are stored exactly as written; the
/// axis/block-address case normalization (`normalize_reserved_case`) is applied
/// at execution time (`normalize_key`), which keeps the pass-1 decode free of
/// the `to_uppercase` allocations `State::is_axis`/`is_block_address` perform.
///
/// Every field is `Copy` (`&str`, `f64`, `bool`), so `Word` is `Copy` and the
/// parallel decode can concatenate per-chunk arenas with a plain memcpy.
#[derive(Clone, Copy)]
enum Word<'a> {
    /// `X12.5` or `AXIS=12.5`: routed to axis / block address / variable
    /// exactly like `interpret_assignment` would.
    Assign(&'a str, f64),
    /// `KEY=IC(IDENT*NUMBER)` / `KEY=IC(NUMBER*IDENT)` / `KEY=IC(NUMBER)`
    /// (incremental), or the same product forms in plain parentheses,
    /// `KEY=(IDENT*NUMBER)` etc. (absolute): a deferred word. The value is
    /// `value(ident) * factor` (or just `factor` when there is no ident),
    /// evaluated at execution time so a mid-program reassignment of `ident`
    /// is honored; incremental words then apply IC() semantics exactly like
    /// `interpret_axis_increment`. CAM extrusion output is full of
    /// `E=IC(E_MULTIPLIER*0.02166)` and `F=(F_MULTI*1314)`; claiming these
    /// keeps assignment-heavy programs on the fast path.
    AssignDynamic {
        key: &'a str,
        ident: Option<&'a str>,
        factor: f64,
        incremental: bool,
    },
    /// An identifier that is neither a vocabulary command, a frame or
    /// reserved keyword, nor a word operator: a subprogram call with optional
    /// numeric arguments, stored like the grammar path's call value.
    /// `value` preserves the trailing whitespace that pest's span includes.
    Call { value: &'a str },
    /// A vocabulary-known keyword or `G<digits>` command: (group, as written).
    GCommand(&'static str, &'a str),
    /// An M code, as written.
    MCode(&'a str),
}

/// A decoded trivial line. `words` is a half-open range into this line's chunk
/// arena (the chunk is recorded on the `LineExec`), not an owned `Vec`, so a
/// line adds no heap allocation of its own.
#[derive(Clone)]
struct DecodedLine<'a> {
    line_no: usize,
    n: Option<&'a str>,
    comment: Option<&'a str>,
    words: Range<usize>,
    /// The line defines a jump label (recorded in the target index only).
    has_content: bool,
    /// The line holds only a comment.
    comment_only: bool,
}

enum LineExec<'a, 'i> {
    /// A decoded trivial line plus the index of the chunk arena its `words`
    /// range indexes into.
    Decoded(DecodedLine<'a>, usize),
    /// A pest-parsed block, borrowed from the sparse copy of the program
    /// (`sparse_source`), so its positions are whole-file coordinates.
    Parsed(Pair<'i, Rule>),
    Blank,
}

/// A numeric tool selection (`T2`, `T=3`) goes to the row's `T` column, like `T="name"`.
fn record_tool_number(key: &str, value: f64, output: &mut Output) {
    if key == "T" {
        let last = output.last_mut().expect("row was just pushed");
        last.insert("T", Value::Str(crate::output::tool_number_text(value)));
    }
}

/// One type per name (mirrors `interpret_assignment`): assigning a number to
/// an existing STRING variable is a hard error, also on the fast path.
fn reject_string_variable(key: &str, state: &State, line_no: usize) -> Result<(), RunError> {
    if state.string_table.contains_key(key) {
        let preview = state.get_line(line_no).unwrap_or("").to_string();
        return Err(ParsingError::with_context(
            line_no,
            preview,
            "assignment".to_string(),
            format!("'{key}' is a STRING variable; it cannot be assigned a number"),
        )
        .at_run(Cause::Type));
    }
    Ok(())
}

/// Interpret a structure-free program line by line. Mirrors
/// `interpret_blocks` for a flat block list: jumps resolve against the
/// line index; an unresolved jump propagates to the caller.
pub fn interpret_lines(input: &str, output: &mut Output, state: &mut State) -> Result<BlockFlow, RunError> {
    if input.len() >= streaming_min_bytes() && preflight_streaming(input, state)? {
        return interpret_streaming(input, output, state);
    }

    // Pass 1: decode every line. Words borrow `&str` spans of `input` and are
    // appended to per-chunk arenas; each decoded line only records its
    // half-open range into its chunk's arena, so pass 1 does no per-line/
    // per-word heap allocation. Decode is a pure function of the line text (no
    // shared state), so large programs decode their line chunks in parallel;
    // the chunks are never merged (see `decode_all_lines`).
    let stats = std::env::var("NC_STAGE1_STATS").is_ok();
    let t_pass1 = std::time::Instant::now();
    let lines: Vec<&str> = input.lines().collect();
    let (chunk_arenas, decode_results) = decode_all_lines(&lines, input.len());

    // No ratio guard: the sparse parse hands pest exactly the grammar-bound
    // lines, so a program that is 100% grammar-bound costs the same as the
    // whole-file parse (measured equal at 100k and 400k lines) while the
    // trivial lines, however few, still skip the tree walker.
    let non_blank = decode_results
        .iter()
        .flatten()
        .filter(|r| !matches!(r, DecodeResult::Blank))
        .count();
    let needs_grammar = decode_results
        .iter()
        .flatten()
        .filter(|r| matches!(r, DecodeResult::NeedsGrammar))
        .count();

    // Debug hook: NC_STAGE1_STATS=1 reports how much of the program the
    // byte decoder claims (used to diagnose fast-path pessimizations on
    // real CAM files).
    if stats {
        let words: usize = chunk_arenas.iter().map(|a| a.len()).sum();
        eprintln!(
            "STAGE1_STATS non_blank={} needs_grammar={} total_lines={} pass1_decode={:.3}s words={} nchunks={}",
            non_blank,
            needs_grammar,
            lines.len(),
            t_pass1.elapsed().as_secs_f64(),
            words,
            chunk_arenas.len()
        );
    }

    // Pass 2a: parse every grammar-bound line in one pest run over a sparse
    // copy of the program, in which only those lines keep their text and every
    // other line is reduced to its newline. Positions, and therefore the line
    // and column numbers in errors and output, come out in whole-file
    // coordinates exactly as in the whole-file parse, at O(input) bytes however
    // many lines need the grammar and wherever they sit. (Padding each grammar
    // line with its own newline prefix, the previous scheme, cost O(line index)
    // bytes per line and declined whole programs once a few hundred late lines
    // needed the grammar: #69.) `sparse` must outlive `execs`, which borrows it.
    let (sparse, has_jumps) = sparse_source(&lines, &decode_results, input.len());
    let mut blocks = parse_grammar_lines(&sparse, state)?;

    // Pass 2b: build the jump-target index and the executable list. The index
    // is only consulted by jumps, and only a grammar-bound line can carry one
    // (the decoder never claims a GOTO), so a program whose grammar lines
    // contain no GOTO skips allocating one `N:` key per block number.
    let mut targets: HashMap<String, Vec<usize>> = HashMap::new();
    let mut execs: Vec<LineExec> = Vec::with_capacity(lines.len());
    // Iterate chunk by chunk so each decoded line carries the index of the
    // chunk arena its `words` range points into; `index` stays the global line
    // number (chunks are contiguous and in order).
    let mut index = 0usize;
    for (chunk_idx, chunk) in decode_results.into_iter().enumerate() {
        for result in chunk {
            match result {
                DecodeResult::Trivial(decoded, label) => {
                    if has_jumps {
                        if let Some(n) = decoded.n {
                            targets
                                .entry(format!("N:{}", canonical_block_number(n)))
                                .or_default()
                                .push(index);
                        }
                        if let Some(label) = label {
                            targets.entry(format!("LABEL:{}", label)).or_default().push(index);
                        }
                    }
                    execs.push(LineExec::Decoded(decoded, chunk_idx));
                }
                DecodeResult::Blank => execs.push(LineExec::Blank),
                DecodeResult::NeedsGrammar => {
                    // The sparse grammar yields exactly one block per grammar-bound
                    // line, in order; verify the position so a grammar change can
                    // never silently shift output onto the wrong line.
                    let block = blocks
                        .next()
                        .filter(|block| block.line_col().0 == index + 1)
                        .ok_or_else(|| {
                            ParsingError::ParseError {
                                message: format!("Line {} produced no block in the sparse parse", index + 1),
                            }
                            .at_run(Cause::Internal)
                        })?;
                    let block = block.into();
                    if has_jumps {
                        for key in scan_jump_targets(std::slice::from_ref(&block)).into_keys() {
                            targets.entry(key).or_default().push(index);
                        }
                    }
                    execs.push(LineExec::Parsed(block));
                }
            }
            index += 1;
        }
    }

    state.seen_jump_targets.extend(targets.keys().cloned());
    state.jump_scopes.push(targets.keys().cloned().collect());
    if stats {
        eprintln!(
            "STAGE1_STATS pass2_setup_done={:.3}s (pass1+pass2, before execution)",
            t_pass1.elapsed().as_secs_f64()
        );
    }
    let result = run_lines(&lines, &execs, &chunk_arenas, &targets, output, state);
    state.jump_scopes.pop();
    result
}

/// Validate syntax before emitting rows (including source after M30), preserving
/// the existing parse-before-execute error ordering. Each worker retains only
/// one line's words/tree. The structure scan has already excluded multi-line
/// controls, so a remaining control node is a jump and needs the indexed driver.
/// Byte chunks are scanned in parallel; the lowest line that fails to parse or
/// holds a jump decides, exactly as a sequential scan would.
fn preflight_streaming(input: &str, state: &State) -> Result<bool, RunError> {
    let threads = rayon::current_num_threads().max(1);
    let parts = if input.len() < STREAM_PARALLEL_MIN_BYTES || threads <= 1 {
        1
    } else {
        threads * 8
    };
    preflight_streaming_in(input, state, parts)
}

/// First decisive line of a chunk, as an index local to the chunk.
enum PreflightVerdict {
    ParseError(usize),
    Jump,
}

#[derive(Default)]
struct PreflightScan {
    lines: usize,
    non_blank: usize,
    needs_grammar: usize,
    verdict: Option<PreflightVerdict>,
}

fn preflight_streaming_in(input: &str, state: &State, parts: usize) -> Result<bool, RunError> {
    let stats = std::env::var("NC_STAGE1_STATS").is_ok();
    let start = std::time::Instant::now();
    let chunks = chunk_at_newlines(input, parts);
    let scans: Vec<PreflightScan> = chunks
        .par_iter()
        .map(|range| preflight_chunk(&input[range.clone()]))
        .collect();
    let (mut total, mut non_blank, mut needs_grammar) = (0, 0, 0);
    for (range, scan) in chunks.iter().zip(&scans) {
        match scan.verdict {
            None => {}
            Some(PreflightVerdict::Jump) => return Ok(false),
            Some(PreflightVerdict::ParseError(local)) => {
                let line = input[range.clone()].lines().nth(local).expect("preflight error line");
                // Parse again here so the error carries the preview from `state`.
                parse_single_line(line, total + local, state)?;
                return Err(ParsingError::ParseError {
                    message: format!("Line {} failed to parse in the preflight scan", total + local + 1),
                }
                .at_run(Cause::Internal));
            }
        }
        total += scan.lines;
        non_blank += scan.non_blank;
        needs_grammar += scan.needs_grammar;
    }
    if stats {
        eprintln!(
            "STAGE1_STATS mode=streaming non_blank={non_blank} needs_grammar={needs_grammar} total_lines={total} preflight={:.3}s",
            start.elapsed().as_secs_f64()
        );
    }
    Ok(true)
}

/// Scan one chunk of whole lines; stops at the first line that decides.
fn preflight_chunk(chunk: &str) -> PreflightScan {
    let mut scan = PreflightScan::default();
    let mut arena = Vec::new();
    for (index, line) in chunk.lines().enumerate() {
        scan.lines += 1;
        arena.clear();
        // The line number only matters for execution, which this scan discards.
        let decoded = decode_line(line, index + 1, &mut arena);
        scan.non_blank += usize::from(!matches!(decoded, DecodeResult::Blank));
        if !matches!(decoded, DecodeResult::NeedsGrammar) {
            continue;
        }
        scan.needs_grammar += 1;
        let Ok(mut parsed) = NCParser::parse(Rule::single_line, line) else {
            scan.verdict = Some(PreflightVerdict::ParseError(index));
            break;
        };
        let block = parsed
            .next()
            .expect("single_line entry")
            .into_inner()
            .next()
            .expect("single_line block");
        if block.into_inner().any(|pair| pair.as_rule() == Rule::control) {
            scan.verdict = Some(PreflightVerdict::Jump);
            break;
        }
    }
    scan
}

/// Split `input` into at most `parts` byte ranges that end right after a
/// newline, so every range holds whole lines and the ranges concatenate to the
/// input. Line counts per range are not known up front; callers sum them.
fn chunk_at_newlines(input: &str, parts: usize) -> Vec<Range<usize>> {
    let bytes = input.as_bytes();
    let mut ranges = Vec::with_capacity(parts);
    let mut start = 0;
    for part in 1..parts {
        let target = bytes.len() / parts * part;
        if target <= start {
            continue;
        }
        let Some(newline) = bytes[target..].iter().position(|&b| b == b'\n') else {
            break;
        };
        let end = target + newline + 1;
        ranges.push(start..end);
        start = end;
    }
    if start < bytes.len() {
        ranges.push(start..bytes.len());
    }
    ranges
}

/// O(chunk) decoding/parse storage, independent of the number of lines.
/// Input ownership, diagnostic line offsets and the selected output sink are
/// separate: collecting output still necessarily grows with the program.
fn interpret_streaming(input: &str, output: &mut Output, state: &mut State) -> Result<BlockFlow, RunError> {
    if input.len() < STREAM_PARALLEL_MIN_BYTES || rayon::current_num_threads() <= 1 {
        let mut arena = Vec::new();
        for (index, line) in input.lines().enumerate() {
            arena.clear();
            let decoded = decode_line(line, index + 1, &mut arena);
            let flow = execute_streamed(&decoded, line, index, &arena, output, state)?;
            if !matches!(flow, BlockFlow::Continue) {
                return Ok(flow);
            }
        }
        return Ok(BlockFlow::Continue);
    }
    // Decode on a second thread, a few chunks ahead, so execution does not pay
    // for the decode the indexed driver runs in parallel.
    std::thread::scope(|scope| {
        let (sender, receiver) = std::sync::mpsc::sync_channel::<DecodedChunk>(2);
        // Executed chunks go back to the decode thread, which refills their
        // buffers instead of allocating and freeing three per chunk.
        let (spent_sender, spent) = std::sync::mpsc::channel::<DecodedChunk>();
        scope.spawn(move || decode_chunks(input, sender, spent));
        // Returning early drops `receiver`, which stops the decode thread.
        for chunk in receiver {
            for (offset, (decoded, line)) in chunk.results.iter().zip(&chunk.lines).enumerate() {
                let flow = execute_streamed(decoded, line, chunk.first_line + offset, &chunk.arena, output, state)?;
                if !matches!(flow, BlockFlow::Continue) {
                    return Ok(flow);
                }
            }
            let _ = spent_sender.send(chunk);
        }
        Ok(BlockFlow::Continue)
    })
}

/// Lines per chunk the streaming decode thread hands to execution.
const STREAM_CHUNK_LINES: usize = 4096;

/// A run of consecutive decoded lines; `first_line` is the 0-based index of
/// the first one, and `results` index into `arena` like the indexed driver's.
struct DecodedChunk<'a> {
    first_line: usize,
    lines: Vec<&'a str>,
    results: Vec<DecodeResult<'a>>,
    arena: Vec<Word<'a>>,
}

fn decode_chunks<'a>(
    input: &'a str,
    sender: std::sync::mpsc::SyncSender<DecodedChunk<'a>>,
    spent: std::sync::mpsc::Receiver<DecodedChunk<'a>>,
) {
    let mut lines = input.lines().peekable();
    let mut first_line = 0;
    while lines.peek().is_some() {
        let mut chunk = match spent.try_recv() {
            Ok(mut chunk) => {
                chunk.lines.clear();
                chunk.results.clear();
                chunk.arena.clear();
                chunk
            }
            Err(_) => DecodedChunk {
                first_line: 0,
                lines: Vec::with_capacity(STREAM_CHUNK_LINES),
                results: Vec::with_capacity(STREAM_CHUNK_LINES),
                arena: Vec::with_capacity(STREAM_CHUNK_LINES * 4),
            },
        };
        chunk.first_line = first_line;
        chunk.lines.extend(lines.by_ref().take(STREAM_CHUNK_LINES));
        for (offset, line) in chunk.lines.iter().enumerate() {
            chunk
                .results
                .push(decode_line(line, first_line + offset + 1, &mut chunk.arena));
        }
        first_line += chunk.lines.len();
        if sender.send(chunk).is_err() {
            return;
        }
    }
}

/// Execute one streamed line (0-based `index`) from its decode result.
fn execute_streamed(
    decoded: &DecodeResult,
    line: &str,
    index: usize,
    arena: &[Word],
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, RunError> {
    match decoded {
        DecodeResult::Blank => Ok(BlockFlow::Continue),
        DecodeResult::Trivial(decoded, _) if !needs_extension(decoded, arena, state) => {
            execute_decoded(decoded, arena, output, state)
        }
        DecodeResult::Trivial(..) | DecodeResult::NeedsGrammar => {
            interpret_block(parse_single_line(line, index, state)?, output, state)
        }
    }
}

fn parse_single_line<'i>(line: &'i str, offset: usize, state: &State) -> Result<Pair<'i, Rule>, RunError> {
    let mut parsed = NCParser::parse(Rule::single_line, line).map_err(|e| {
        let (local_line, column) = match e.line_col {
            pest::error::LineColLocation::Pos(pos) => pos,
            pest::error::LineColLocation::Span(start, _) => start,
        };
        let line_no = offset + local_line;
        ParsingError::ParsingContext {
            line_no,
            column: Some(column),
            preview: state
                .get_line(line_no)
                .unwrap_or("(could not retrieve line)")
                .to_string(),
            context: "line parsing".to_string(),
            message: crate::interpreter::line_parse_message(state.get_line(line_no).unwrap_or_default(), &e),
        }
        .in_text()
    })?;
    let block = parsed
        .next()
        .expect("single_line entry")
        .into_inner()
        .next()
        .expect("single_line block");
    Ok(Pair::at_line_offset(block, offset))
}

/// Decode every line into per-chunk word arenas and per-chunk result lists.
/// Dispatches to the parallel path for large programs. Each chunk keeps its own
/// arena (no global merge - that copy is pure memory-bandwidth cost and would
/// eat the parallel decode's gains); a decoded line's word range is local to
/// its chunk, and `LineExec::Decoded` records which chunk to slice at run time.
/// Chunks keep source order (rayon's indexed `par_chunks`/`collect`), so the
/// flattened result stream is byte-for-byte what the sequential decode
/// produces. The sequential path is just the single-chunk case.
fn decode_all_lines<'a>(lines: &[&'a str], input_bytes: usize) -> (Vec<Vec<Word<'a>>>, Vec<Vec<DecodeResult<'a>>>) {
    if input_bytes < PARALLEL_MIN_BYTES || rayon::current_num_threads() <= 1 {
        let mut arena: Vec<Word> = Vec::new();
        let mut results: Vec<DecodeResult> = Vec::with_capacity(lines.len());
        for (index, line) in lines.iter().enumerate() {
            results.push(decode_line(line, index + 1, &mut arena));
        }
        (vec![arena], vec![results])
    } else {
        let threads = rayon::current_num_threads().max(1);
        let chunk_size = (lines.len() / (threads * 8)).max(4096);
        lines
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(ordinal, chunk)| {
                // `enumerate` gives the chunk ordinal, so the first global line
                // index in this chunk is `ordinal * chunk_size` (only the last
                // chunk is short). Reserve the chunk arena up front (CAM output
                // averages ~4 words per line): one allocation instead of ~20
                // doublings keeps the workers off the global allocator lock,
                // which otherwise serializes the parallel decode.
                let base_line = ordinal * chunk_size;
                let mut arena: Vec<Word> = Vec::with_capacity(chunk.len() * 4);
                let mut results: Vec<DecodeResult> = Vec::with_capacity(chunk.len());
                for (j, line) in chunk.iter().enumerate() {
                    results.push(decode_line(line, base_line + j + 1, &mut arena));
                }
                (arena, results)
            })
            .unzip()
    }
}

fn run_lines(
    lines: &[&str],
    execs: &[LineExec],
    chunk_arenas: &[Vec<Word>],
    targets: &HashMap<String, Vec<usize>>,
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, RunError> {
    let mut index = 0;
    let mut jumps_taken = 0;
    while index < execs.len() {
        let flow = match &execs[index] {
            LineExec::Blank => BlockFlow::Continue,
            LineExec::Decoded(line, chunk_idx) if needs_extension(line, &chunk_arenas[*chunk_idx], state) => {
                interpret_block(parse_single_line(lines[index], index, state)?, output, state)?
            }
            LineExec::Decoded(line, chunk_idx) => execute_decoded(line, &chunk_arenas[*chunk_idx], output, state)?,
            LineExec::Parsed(block) => interpret_block(block.clone(), output, state)?,
        };
        match flow {
            BlockFlow::Continue => index += 1,
            BlockFlow::EndProgram => return Ok(BlockFlow::EndProgram),
            BlockFlow::Jump(request) => match resolve_jump(targets, index, &request) {
                Some(destination) => {
                    // Only backward jumps can form cycles; bound them like
                    // the loop statements (same >= threshold). Forward jumps
                    // strictly advance and are fine in any number.
                    if destination <= index {
                        jumps_taken += 1;
                        if jumps_taken >= state.iteration_limit {
                            return Err(ParsingError::LoopLimit {
                                limit: state.iteration_limit.to_string(),
                            }
                            .at_run(Cause::Flow));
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

/// Whether a decoded line touches a caller extension (a call, an M function
/// mapped to a subprogram, a variable the provider serves); such a line runs
/// through the grammar path, which dispatches them.
fn needs_extension(line: &DecodedLine, arena: &[Word], state: &State) -> bool {
    if !state.ext.active() {
        return false;
    }
    let external = |name: &str| state.ext.has_external() && state.ext.is_external(&name.to_uppercase());
    arena[line.words.clone()].iter().any(|word| match word {
        Word::Call { .. } => true,
        Word::MCode(code) => code[1..]
            .parse::<u32>()
            .is_ok_and(|number| state.ext.m_functions.contains_key(&number)),
        Word::Assign(key, _) => external(key),
        Word::AssignDynamic { key, ident, .. } => external(key) || ident.is_some_and(external),
        Word::GCommand(..) => false,
    })
}

/// Execute a decoded trivial line: the exact effects of `interpret_block`
/// on the same line, without the parse tree.
fn execute_decoded(
    line: &DecodedLine,
    arena: &[Word],
    output: &mut Output,
    state: &mut State,
) -> Result<BlockFlow, RunError> {
    if !line.has_content || (line.comment_only && state.ext.omit_comment_rows) {
        return Ok(BlockFlow::Continue);
    }
    output.start_row(line.line_no)?;
    let mut flow = BlockFlow::Continue;
    let suppressed = if state.ext.work_offsets.is_some() {
        state.begin_offset_block(
            arena[line.words.clone()].iter().filter_map(|word| match word {
                Word::GCommand(_, raw) => Some(*raw),
                _ => None,
            }),
            line.line_no,
        )?
    } else {
        None
    };
    // Split borrows: row insertion vs axis-state updates.
    for word in &arena[line.words.clone()] {
        match word {
            Word::Assign(key, value) => {
                match state.resolve_output_key(key) {
                    Some((ColKind::Axis, skey)) => {
                        state.update_axis(skey, *value)?;
                        let last = output.last_mut().expect("row was just pushed");
                        state.insert_machine_axis(skey, *value, last);
                    }
                    Some((ColKind::Block | ColKind::Modal, skey)) => {
                        let last = output.last_mut().expect("row was just pushed");
                        last.insert(skey, Value::Float(*value));
                    }
                    None => {
                        state.warn_unsupported_address(key, line.line_no);
                        // User variable: identifiers are case-insensitive, so
                        // the symbol key is the uppercased name (manual 3.3.2),
                        // and every name has exactly one type - a STRING
                        // variable must not silently become numeric.
                        let key = key.to_uppercase();
                        reject_string_variable(&key, state, line.line_no)?;
                        output.record_variable_change(&key, *value);
                        record_tool_number(&key, *value, output);
                        state.note_assignment(&key, line.line_no, None);
                        state.symbol_table.insert(key, *value);
                    }
                }
            }
            Word::AssignDynamic {
                key,
                ident,
                factor,
                incremental,
            } => {
                // Evaluate `value(ident) * factor` with the exact lookup and
                // undefined-variable behavior of interpret_primary.
                let value = match *ident {
                    Some(name) => {
                        // Case-insensitive lookup: same normalization as the
                        // grammar path (interpret_variable uppercases). Symbol
                        // keys are uppercase, so the typical all-uppercase CAM
                        // name borrows; only mixed-case names allocate.
                        let name: std::borrow::Cow<str> = if name.bytes().any(|b| b.is_ascii_lowercase()) {
                            std::borrow::Cow::Owned(name.to_uppercase())
                        } else {
                            std::borrow::Cow::Borrowed(name)
                        };
                        let ident_value = match state.symbol_table.get(name.as_ref()).copied() {
                            Some(v) => {
                                state.note_read(name.as_ref());
                                v
                            }
                            None if state.allow_undefined_variables => {
                                crate::state::emit_warning(format_args!(
                                    "Warning: Variable '{}' is undefined, initializing to 0.0",
                                    name
                                ));
                                state.note_undefined_read(name.as_ref(), line.line_no);
                                state.symbol_table.insert(name.clone().into_owned(), 0.0);
                                0.0
                            }
                            None => {
                                let preview = state
                                    .get_line(line.line_no)
                                    .unwrap_or("(could not retrieve line)")
                                    .to_string();
                                return Err(ParsingError::UndefinedVariable {
                                    line_no: line.line_no,
                                    preview,
                                    name: name.into_owned(),
                                }
                                .at_run(Cause::Value));
                            }
                        };
                        ident_value * *factor
                    }
                    None => *factor,
                };
                // IC(): new LOCAL coordinate = current local + increment (or the
                // bare increment, with a warning, if never set) - exactly
                // interpret_axis_increment. The lookup name is the resolved key
                // (uppercased interned name for axes/blocks, as-written for
                // variables), matching the pre-interning normalize_key behavior.
                let increment_local = |state: &mut State, name: &str, value: f64| -> f64 {
                    if !*incremental {
                        return value;
                    }
                    match state.get_axis_local(name) {
                        Some(local) => local + value,
                        None => {
                            crate::state::emit_warning(format_args!(
                                "Warning: axis '{}' is incremented with IC() before any absolute position was set; assuming it starts at 0 (a real control would start from the actual axis position).",
                                name
                            ));
                            // The flattener ramps the axis from the same assumed start.
                            if matches!(state.resolve_output_key(name), Some((ColKind::Axis, _))) {
                                let start = state.get_translation(name);
                                state.assumed_starts.push((name.to_string(), start));
                            }
                            value
                        }
                    }
                };
                match state.resolve_output_key(key) {
                    Some((ColKind::Axis, skey)) => {
                        let local_value = increment_local(state, skey, value);
                        state.update_axis(skey, local_value)?;
                        let last = output.last_mut().expect("row was just pushed");
                        state.insert_machine_axis(skey, local_value, last);
                    }
                    Some((ColKind::Block | ColKind::Modal, skey)) => {
                        let local_value = increment_local(state, skey, value);
                        let last = output.last_mut().expect("row was just pushed");
                        last.insert(skey, Value::Float(local_value));
                    }
                    None => {
                        state.warn_unsupported_address(key, line.line_no);
                        let key = key.to_uppercase();
                        reject_string_variable(&key, state, line.line_no)?;
                        let local_value = increment_local(state, &key, value);
                        output.record_variable_change(&key, local_value);
                        record_tool_number(&key, local_value, output);
                        state.note_assignment(&key, line.line_no, None);
                        state.symbol_table.insert(key, local_value);
                    }
                }
            }
            Word::Call { value } => {
                let last = output.last_mut().expect("row was just pushed");
                if let Some(transformation) = crate::output::transformation_value(value) {
                    last.insert(crate::output::TRANSFORMATION_COLUMN, Value::Str(transformation));
                }
                last.insert("non_returning_function_call", Value::Str(value.to_string()));
            }
            Word::GCommand(group, as_written) => {
                // Canonical spelling like the grammar path: g02 IS G2.
                let code = normalize_g_command(as_written);
                // The plane feeds the frame model, exactly as interpret_g_command does.
                if *group == "gg06_plane_select" {
                    state.set_plane(&code);
                }
                // A PROC with SAVE restores these, as interpret_g_command records them.
                if state.ext.active() && classify_g_command(&code).is_some_and(|(_, modal)| modal) {
                    state.ext.modal_g.insert(group, code.clone());
                }
                let last = output.last_mut().expect("row was just pushed");
                last.insert(group, Value::Str(code));
            }
            Word::MCode(code) => {
                let last = output.last_mut().expect("row was just pushed");
                let preview = state.get_line(line.line_no).unwrap_or("").to_string();
                insert_m_key(last, code, line.line_no, preview)?;
                if is_end_of_program_m_code(code) {
                    flow = BlockFlow::EndProgram;
                }
            }
        }
    }
    output.finish_block_frame(state, line.line_no)?;
    output.seed_assumed_starts(&mut state.assumed_starts);
    output.note_frame_change(state);
    state.end_offset_block(suppressed)?;
    let last = output.last_mut().expect("row was just pushed");
    if let Some(n) = line.n {
        last.insert("N", Value::Str(n.to_string()));
    }
    if let Some(comment) = line.comment {
        last.insert("comment", Value::Str(comment.to_string()));
    }
    Ok(flow)
}

/// The sparse copy of the program handed to the grammar: grammar-bound lines
/// verbatim at their original line, every other line empty. `str::lines`
/// strips a `\r`, so a CRLF program comes out LF-only with unchanged columns.
/// Also reports whether any grammar-bound line mentions GOTO (conservative:
/// a GOTO inside a comment merely builds an unused jump index).
fn sparse_source(lines: &[&str], decode_results: &[Vec<DecodeResult>], input_bytes: usize) -> (String, bool) {
    let mut sparse = String::with_capacity(input_bytes);
    let mut has_jumps = false;
    for (line, result) in lines.iter().zip(decode_results.iter().flatten()) {
        if matches!(result, DecodeResult::NeedsGrammar) {
            sparse.push_str(line);
            has_jumps |= line
                .as_bytes()
                .windows(4)
                .any(|word| word.eq_ignore_ascii_case(b"GOTO"));
        }
        sparse.push('\n');
    }
    (sparse, has_jumps)
}

/// Parse the sparse program and return its blocks, one per grammar-bound
/// line in order. A parse error is reported at its whole-file line and
/// column, with the original line as preview.
fn parse_grammar_lines<'i>(sparse: &'i str, state: &State) -> Result<pest::iterators::Pairs<'i, Rule>, RunError> {
    let mut parsed = NCParser::parse(Rule::sparse_lines, sparse).map_err(|e| {
        let (line_no, col) = match &e.line_col {
            pest::error::LineColLocation::Pos(pos) => *pos,
            pest::error::LineColLocation::Span(start, _) => *start,
        };
        let preview = state
            .get_line(line_no)
            .unwrap_or("(could not retrieve line)")
            .to_string();
        ParsingError::ParsingContext {
            line_no,
            column: Some(col),
            preview,
            context: "line parsing".to_string(),
            message: crate::interpreter::line_parse_message(state.get_line(line_no).unwrap_or_default(), &e),
        }
        .in_text()
    })?;
    Ok(parsed
        .next()
        .ok_or_else(|| {
            ParsingError::ParseError {
                message: "The sparse parse produced no program".to_string(),
            }
            .at_run(Cause::Internal)
        })?
        .into_inner())
}

enum DecodeResult<'a> {
    Trivial(DecodedLine<'a>, Option<String>),
    Blank,
    NeedsGrammar,
}

/// Parse a single numeric literal (`value` in the grammar: optional sign,
/// digits with an optional decimal point, including .5) at `*i`, advancing
/// past it. Rejects exponents, a second dot, or letter/underscore tails;
/// those need the real grammar.
fn parse_number(line: &str, i: &mut usize) -> Option<f64> {
    let bytes = line.as_bytes();
    let start = *i;
    if *i < bytes.len() && matches!(bytes[*i], b'+' | b'-') {
        *i += 1;
    }
    let digits_start = *i;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        *i += 1;
    }
    let integer_digits = *i - digits_start;
    let mut fraction_digits = 0;
    if *i < bytes.len() && bytes[*i] == b'.' {
        *i += 1;
        let fraction_start = *i;
        while *i < bytes.len() && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
        fraction_digits = *i - fraction_start;
    }
    if integer_digits + fraction_digits == 0 {
        return None;
    }
    // Exponents, a second dot, or letter tails need the real grammar.
    if *i < bytes.len() && (bytes[*i].is_ascii_alphabetic() || bytes[*i] == b'_' || bytes[*i] == b'.') {
        return None;
    }
    line[start..*i].parse::<f64>().ok()
}

/// Control-flow keywords the grammar's `reserved` rule forbids as an
/// `identifier`. A word that collides with one of these is not a variable or
/// a call in the full grammar (the line takes a control-flow rule or fails
/// to parse), so the fast path must reject it to the grammar.
pub(crate) const RESERVED_WORDS: &[&str] = &[
    "IF", "ELSE", "ENDIF", "GOTOB", "GOTOF", "GOTOC", "GOTOS", "GOTO", "CASE", "OF", "DEFAULT", "LOOP", "FOR", "WHILE",
    "REPEAT", "LABEL", "TO", "UNTIL", "ENDWHILE", "ENDFOR", "ENDLOOP", "PROC", "EXTERN", "RET", "REDEF", "PCALL",
];

/// The grammar's word operators (op_int_div .. op_or). After a constant
/// they continue the expression (`X=5 AND Y1`), so the fast path never
/// claims one as a call.
const WORD_OPERATORS: &[&str] = &["DIV", "MOD", "AND", "OR", "XOR", "B_AND", "B_OR", "B_XOR"];

/// Frame words the grammar path interprets or rejects, never the fast path.
fn is_frame_keyword(word: &str) -> bool {
    crate::interpret_rules::FRAME_KEYWORDS
        .iter()
        .chain(crate::interpret_rules::ORIENTATION_FRAME_COMMANDS)
        .any(|kw| kw.eq_ignore_ascii_case(word))
}

fn is_reserved_word(word: &str) -> bool {
    RESERVED_WORDS.iter().any(|kw| kw.eq_ignore_ascii_case(word))
}

/// First byte of the grammar's `identifier` rule (ASCII_ALPHA or `_`,
/// matching the leading-underscore support in grammar.pest).
fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

/// Decode the exact `IDENT*NUMBER`, `NUMBER*IDENT` or `NUMBER` product
/// shapes followed by `)`. `start` points just past the opening `(`. On a
/// match returns `(ident, factor, end)` where `end` is just past the `)`;
/// the value evaluates to `value(ident) * factor` (or `factor` alone when
/// `ident` is `None`). Anything else returns `None` so the caller falls back
/// to the full grammar - conservative by construction (never `IDENT*IDENT`,
/// nested parens, extra terms, or reserved-word idents).
fn decode_paren_product(line: &str, start: usize) -> Option<(Option<&str>, f64, usize)> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = start;
    let skip_ws = |i: &mut usize| {
        while *i < n && (bytes[*i] == b' ' || bytes[*i] == b'\t') {
            *i += 1;
        }
    };
    // Read an identifier: identifier-start ~ (ASCII_ALPHANUMERIC | "_")*.
    let read_ident = |i: &mut usize| -> Option<&str> {
        if *i >= n || !is_ident_start(bytes[*i]) {
            return None;
        }
        let ident_start = *i;
        *i += 1;
        while *i < n && (bytes[*i].is_ascii_alphanumeric() || bytes[*i] == b'_') {
            *i += 1;
        }
        let ident = &line[ident_start..*i];
        if is_reserved_word(ident) {
            return None;
        }
        Some(ident)
    };

    skip_ws(&mut i);
    let (ident, factor) = if i < n && is_ident_start(bytes[i]) {
        // IDENT * NUMBER
        let ident = read_ident(&mut i)?;
        skip_ws(&mut i);
        if i >= n || bytes[i] != b'*' {
            return None;
        }
        i += 1;
        skip_ws(&mut i);
        let factor = parse_number(line, &mut i)?;
        (Some(ident), factor)
    } else {
        // NUMBER, optionally NUMBER * IDENT
        let number = parse_number(line, &mut i)?;
        skip_ws(&mut i);
        if i < n && bytes[i] == b'*' {
            i += 1;
            skip_ws(&mut i);
            let ident = read_ident(&mut i)?;
            (Some(ident), number)
        } else {
            (None, number)
        }
    };
    skip_ws(&mut i);
    if i >= n || bytes[i] != b')' {
        return None;
    }
    i += 1;
    Some((ident, factor, i))
}

/// Decode `IC(<product>)` - the incremental variant of the product shapes.
/// `start` points just past the `=`.
fn decode_ic_word(line: &str, start: usize) -> Option<(Option<&str>, f64, usize)> {
    let bytes = line.as_bytes();
    // "IC" is case-insensitive in the grammar (^"IC"); need at least "IC(".
    if start + 3 > bytes.len()
        || !bytes[start].eq_ignore_ascii_case(&b'I')
        || !bytes[start + 1].eq_ignore_ascii_case(&b'C')
        || bytes[start + 2] != b'('
    {
        return None;
    }
    decode_paren_product(line, start + 3)
}

/// Constant-fold a numeric expression (`NUMBER (op NUMBER)*` with `+ - * /`
/// and unary minus) at `*i`, advancing past it. Folding is safe at decode
/// time because every operand is a literal; the evaluation order replicates
/// `evaluate_additive` / `evaluate_multiplicative` / `evaluate_unary`
/// bit-for-bit (left-associative, `* /` binding tighter than `+ -`). Word
/// operators (DIV, MOD, AND, ...), parentheses, variables and anything else
/// stop the fold; if the fold stops mid-operator the caller's next-token scan
/// rejects the line to the grammar.
fn fold_const_expr(line: &str, i: &mut usize) -> Option<f64> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let skip_ws = |i: &mut usize| {
        while *i < n && (bytes[*i] == b' ' || bytes[*i] == b'\t') {
            *i += 1;
        }
    };
    // unary: prefix neg* ~ number. The grammar's prefix rule consumes the
    // '-' signs (whitespace-separated); parse_number also accepts a single
    // leading '-', which yields the identical f64 (decimal parsing is
    // sign-magnitude).
    fn unary(line: &str, i: &mut usize, skip_ws: &impl Fn(&mut usize)) -> Option<f64> {
        let bytes = line.as_bytes();
        let mut sign = 1.0f64;
        loop {
            skip_ws(i);
            // A '-' directly starting a number is consumed by parse_number;
            // one followed by whitespace or another '-' is a prefix neg.
            if *i < bytes.len()
                && bytes[*i] == b'-'
                && !(*i + 1 < bytes.len() && (bytes[*i + 1].is_ascii_digit() || bytes[*i + 1] == b'.'))
            {
                sign = -sign;
                *i += 1;
            } else {
                break;
            }
        }
        parse_number(line, i).map(|v| sign * v)
    }
    let multiplicative = |i: &mut usize| -> Option<f64> {
        let mut lhs = unary(line, i, &skip_ws)?;
        loop {
            let mark = *i;
            skip_ws(i);
            match bytes.get(*i) {
                Some(b'*') => {
                    *i += 1;
                    lhs *= unary(line, i, &skip_ws)?;
                }
                Some(b'/') => {
                    *i += 1;
                    lhs /= unary(line, i, &skip_ws)?;
                }
                _ => {
                    *i = mark;
                    return Some(lhs);
                }
            }
        }
    };
    let mut lhs = multiplicative(i)?;
    loop {
        let mark = *i;
        skip_ws(i);
        match bytes.get(*i) {
            Some(b'+') => {
                *i += 1;
                lhs += multiplicative(i)?;
            }
            Some(b'-') => {
                *i += 1;
                lhs -= multiplicative(i)?;
            }
            _ => {
                *i = mark;
                return Some(lhs);
            }
        }
    }
}

/// Byte-level scanner for trivially decodable lines. Conservative: any
/// construct beyond `N<d>`, `LABEL:`, `LETTER<num>`, `ident=<const expr>`,
/// `ident=IC(<product>)`, `ident=(<product>)`, `M<d>`, a vocabulary-known
/// bare keyword, a subprogram call with numeric arguments and a trailing comment
/// rejects the line to the full grammar.
fn decode_line<'a>(line: &'a str, line_no: usize, arena: &mut Vec<Word<'a>>) -> DecodeResult<'a> {
    // Words are appended to the shared arena as they decode. A line that turns
    // out to need the grammar (or is blank) leaves no trace: roll the arena
    // back to where this line started so only claimed trivial lines contribute.
    let words_start = arena.len();
    let result = decode_line_inner(line, line_no, words_start, arena);
    if !matches!(result, DecodeResult::Trivial(..)) {
        arena.truncate(words_start);
    }
    result
}

fn decode_line_inner<'a>(
    line: &'a str,
    line_no: usize,
    words_start: usize,
    arena: &mut Vec<Word<'a>>,
) -> DecodeResult<'a> {
    let bytes = line.as_bytes();
    let n_len = bytes.len();
    let mut i = 0;
    let mut n: Option<&'a str> = None;
    let mut label: Option<String> = None;
    let mut comment: Option<&'a str> = None;

    let skip_ws = |i: &mut usize| {
        while *i < n_len && (bytes[*i] == b' ' || bytes[*i] == b'\t') {
            *i += 1;
        }
    };

    skip_ws(&mut i);

    // optional block number ("N" is case-sensitive in the grammar)
    if i + 1 < n_len && bytes[i] == b'N' && bytes[i + 1].is_ascii_digit() {
        let start = i + 1;
        i += 1;
        while i < n_len && bytes[i].is_ascii_digit() {
            i += 1;
        }
        // The grammar's integer needs a non-letter after the digits, so
        // `N10X5` is a call there, not a block number.
        if i < n_len && bytes[i].is_ascii_alphabetic() {
            return DecodeResult::NeedsGrammar;
        }
        n = Some(&line[start..i]);
        skip_ws(&mut i);
    }

    // optional jump label NAME: (2..32 chars, first two letters/underscore)
    {
        let word_len = bytes[i..]
            .iter()
            .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
            .count();
        if word_len >= 2
            && bytes.get(i + word_len) == Some(&b':')
            && bytes[i..i + 2].iter().all(|b| b.is_ascii_alphabetic() || *b == b'_')
            && word_len <= 32
        {
            label = Some(line[i..i + word_len].to_uppercase());
            i += word_len + 1;
            skip_ws(&mut i);
        }
    }

    while i < n_len {
        if bytes[i] == b';' {
            comment = Some(&line[i..]);
            break;
        }
        // Identifiers (and axis/keyword words) start with a letter or, for
        // user variables, an underscore - mirroring the grammar's `identifier`
        // rule. A leading-underscore word is always a multi-char identifier
        // (never an axis letter or M/G address), so it flows to the else-branch.
        if !(bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            return DecodeResult::NeedsGrammar;
        }
        let word_start = i;
        i += 1;
        let bare_number_follows = i < n_len && (bytes[i].is_ascii_digit() || matches!(bytes[i], b'+' | b'-' | b'.'));
        // The grammar's bare-word forms are all case-insensitive: M/G
        // addresses and variable_single_char (axis letters) alike.
        if bare_number_follows && bytes[word_start].is_ascii_alphabetic() {
            let letter = bytes[word_start].to_ascii_uppercase();
            if letter == b'M' || letter == b'G' {
                // M/G addresses take integer codes and are not axis words.
                let digits_start = i;
                while i < n_len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == digits_start
                    || (i < n_len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.'))
                {
                    return DecodeResult::NeedsGrammar;
                }
                let code = &line[word_start..i];
                if letter == b'M' {
                    // The block check refuses a sixth M code when the block runs.
                    let m_codes = arena[words_start..]
                        .iter()
                        .filter(|w| matches!(w, Word::MCode(_)))
                        .count();
                    if m_codes >= 5 {
                        return DecodeResult::NeedsGrammar;
                    }
                    arena.push(Word::MCode(code));
                } else {
                    match classify_g_command(&normalize_g_command(code)) {
                        // G58, G59, G25, G26 and the pole words take the axis values of the block.
                        Some(("gg03_frame_area_limit", _)) => return DecodeResult::NeedsGrammar,
                        Some((group, _modal)) => arena.push(Word::GCommand(group, code)),
                        // Unknown G code: let the full path produce its error.
                        None => return DecodeResult::NeedsGrammar,
                    }
                }
            } else {
                // Axis-address letters: exactly the grammar's
                // variable_single_char set (normalized to the uppercase
                // column key). Anything else needs the grammar.
                let key = match letter {
                    b'X' => "X",
                    b'Y' => "Y",
                    b'Z' => "Z",
                    b'A' => "A",
                    b'B' => "B",
                    b'C' => "C",
                    b'U' => "U",
                    b'V' => "V",
                    b'W' => "W",
                    b'I' => "I",
                    b'J' => "J",
                    b'K' => "K",
                    b'T' => "T",
                    b'S' => "S",
                    b'F' => "F",
                    b'D' => "D",
                    b'H' => "H",
                    b'E' => "E",
                    _ => return DecodeResult::NeedsGrammar,
                };
                let Some(value) = parse_number(line, &mut i) else {
                    return DecodeResult::NeedsGrammar;
                };
                // The grammar's axis_word rejects a following '[' (arrays).
                if i < n_len && bytes[i] == b'[' {
                    return DecodeResult::NeedsGrammar;
                }
                arena.push(Word::Assign(key, value));
            }
        } else {
            // Multi-character word: keyword command, ident=<expr> or a call.
            while i < n_len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &line[word_start..i];
            // The grammar's implicit WHITESPACE allows spaces around '='
            // (`E_MULTIPLIER  = 1`); peek past them without committing.
            let mut eq = i;
            skip_ws(&mut eq);
            if eq < n_len && bytes[eq] == b'=' {
                // A reserved word is not an `identifier` (`IF=5`) and a frame
                // keyword takes frame_op at block start (`TRANS=5`), so both
                // are parse errors in the full grammar, not assignments.
                if is_reserved_word(word) || is_frame_keyword(word) {
                    return DecodeResult::NeedsGrammar;
                }
                i = eq + 1;
                skip_ws(&mut i);
                // Store the key exactly as written; the axis/block-address
                // uppercasing (`normalize_reserved_case`) is deferred to
                // `normalize_key` at execution time so pass 1 never calls the
                // allocating `is_axis`/`is_block_address` here.
                let key = word;
                if let Some((ident, factor, end)) = decode_ic_word(line, i) {
                    // KEY=IC(...): deferred incremental word.
                    i = end;
                    arena.push(Word::AssignDynamic {
                        key,
                        ident,
                        factor,
                        incremental: true,
                    });
                } else if i < n_len && bytes[i] == b'(' {
                    // KEY=(IDENT*NUMBER) etc.: deferred absolute word.
                    let Some((ident, factor, end)) = decode_paren_product(line, i + 1) else {
                        return DecodeResult::NeedsGrammar;
                    };
                    i = end;
                    arena.push(Word::AssignDynamic {
                        key,
                        ident,
                        factor,
                        incremental: false,
                    });
                } else {
                    // KEY=<constant expression>: fold literals at decode time
                    // (identical evaluation order, see fold_const_expr).
                    let Some(value) = fold_const_expr(line, &mut i) else {
                        return DecodeResult::NeedsGrammar;
                    };
                    arena.push(Word::Assign(key, value));
                }
            } else if i < n_len && !(bytes[i] == b' ' || bytes[i] == b'\t' || bytes[i] == b';' || bytes[i] == b'(') {
                // '[', quotes and operators require the full grammar.
                return DecodeResult::NeedsGrammar;
            } else {
                match classify_g_command(&word.to_uppercase()) {
                    // Frame keywords must go through frame_op / the frame
                    // guard; TRUE/FALSE etc. are not commands. Only claim
                    // plain keyword commands.
                    Some((group, _modal)) if !is_frame_keyword(word) => {
                        // `BSPLINE P=2` is a repeat count on a G keyword, which the block check refuses.
                        let mut rest = i;
                        skip_ws(&mut rest);
                        if matches!(bytes.get(rest), Some(b'P' | b'p')) {
                            let digits = bytes[rest + 1..].iter().take_while(|b| b.is_ascii_digit()).count();
                            let mut after = rest + 1 + digits;
                            let literal = digits > 0
                                && !bytes
                                    .get(after)
                                    .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'));
                            skip_ws(&mut after);
                            if literal || (digits == 0 && bytes.get(after) == Some(&b'=')) {
                                return DecodeResult::NeedsGrammar;
                            }
                        }
                        arena.push(Word::GCommand(group, word));
                    }
                    Some(_) => return DecodeResult::NeedsGrammar,
                    None => {
                        // A bare unknown word is a parameterless subprogram
                        // call in the full grammar - unless it is reserved
                        // (control flow), a frame keyword (frame_op at block
                        // start, a loud error mid-block), DEF (opens a
                        // definition), FGROUP (modal feed-group state, not a
                        // call), PRESETON/PRESETONS (sets an axis value), or a word operator (which would
                        // continue a preceding expression, e.g.
                        // `X=5 DIV R1`); those take the full grammar.
                        if is_reserved_word(word)
                            || is_frame_keyword(word)
                            || word.eq_ignore_ascii_case("DEF")
                            || word.eq_ignore_ascii_case("FGROUP")
                            || word.eq_ignore_ascii_case("PRESETON")
                            || word.eq_ignore_ascii_case("PRESETONS")
                            || WORD_OPERATORS.iter().any(|op| op.eq_ignore_ascii_case(word))
                        {
                            return DecodeResult::NeedsGrammar;
                        }
                        // pest's non_returning_function_call span includes
                        // the whitespace skipped while attempting the
                        // optional argument list; replicate it in the value.
                        let mut ws_end = i;
                        skip_ws(&mut ws_end);
                        let has_args = bytes.get(ws_end) == Some(&b'(');
                        if has_args {
                            i = ws_end + 1;
                            skip_ws(&mut i);
                            if bytes.get(i) != Some(&b')') {
                                loop {
                                    if parse_number(line, &mut i).is_none() {
                                        return DecodeResult::NeedsGrammar;
                                    }
                                    skip_ws(&mut i);
                                    if bytes.get(i) != Some(&b',') {
                                        break;
                                    }
                                    i += 1;
                                    skip_ws(&mut i);
                                }
                            }
                            if bytes.get(i) != Some(&b')') {
                                return DecodeResult::NeedsGrammar;
                            }
                            // Argument-bearing spans end at ')', preserving all internal whitespace.
                            ws_end = i + 1;
                        }
                        let value = &line[word_start..ws_end];
                        i = ws_end;
                        // The block check refuses such a word when the block runs (#140).
                        if !has_args && crate::block_check::looks_like_axis_word_typo(word) {
                            return DecodeResult::NeedsGrammar;
                        }
                        // `P=3 FOO` is a repeat count before the name, an error the grammar reports.
                        let p_before = arena[words_start..].iter().any(|w| match w {
                            Word::Assign(key, _) | Word::AssignDynamic { key, .. } => key.eq_ignore_ascii_case("P"),
                            _ => false,
                        });
                        if p_before {
                            return DecodeResult::NeedsGrammar;
                        }
                        arena.push(Word::Call { value });
                        // A repetition count or a second call after the call needs the grammar.
                        let mut rest = i;
                        skip_ws(&mut rest);
                        if rest < n_len && bytes[rest] != b';' {
                            return DecodeResult::NeedsGrammar;
                        }
                    }
                }
            }
        }
        skip_ws(&mut i);
    }

    // A line whose only content is a jump label produces no output row
    // (matching the whole-file path, where the empty row is pruned), but it
    // still exists as a jump target.
    let has_words = arena.len() > words_start;
    let row_content = n.is_some() || comment.is_some() || has_words;
    if !row_content && label.is_none() {
        return DecodeResult::Blank;
    }
    let decoded = DecodedLine {
        line_no,
        n,
        comment,
        words: words_start..arena.len(),
        has_content: row_content,
        comment_only: comment.is_some() && n.is_none() && label.is_none() && !has_words,
    };
    DecodeResult::Trivial(decoded, label)
}

/// Escape hatch for differential testing and debugging: NC_STAGE1=0
/// disables the fast path so everything runs through the whole-file parse.
pub fn stage1_enabled() -> bool {
    !std::env::var("NC_STAGE1").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

fn streaming_min_bytes() -> usize {
    std::env::var("NC_STREAM_MIN_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(STREAMING_MIN_BYTES)
}

/// Differential tests: every program must produce identical output with the
/// fast path enabled and disabled - the Rust twin of
/// python/tests/test_stage1.py, focused on the deferred-word (IC/paren
/// product), call, constant-expression and ratio-decline forms.
#[cfg(test)]
mod tests {
    use crate::errors::ParsingError;
    use crate::interpreter::nc_to_table;
    use crate::output::{Column, Table};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// NC_STAGE1 is process-global; serialize every test that flips it.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn run(program: &str, stage1: bool, allow_undefined: bool) -> Result<(Table, crate::state::State), ParsingError> {
        std::env::set_var("NC_STAGE1", if stage1 { "1" } else { "0" });
        let result = nc_to_table(
            program,
            None,
            None,
            Some(vec!["ELX".to_string()]),
            10_000,
            false,
            Some(HashMap::from([("E".to_string(), 4)])),
            allow_undefined,
            None,
        );
        std::env::remove_var("NC_STAGE1");
        result
    }

    fn sorted_columns(table: &Table) -> Vec<(String, Column)> {
        let mut cols = table.columns.clone();
        cols.sort_by(|a, b| a.0.cmp(&b.0));
        cols
    }

    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        // A panic in another test only poisons the mutex; the env var is
        // always restored, so the lock is still safe to reuse.
        ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Run with the fast path off (reference) and on; assert identical
    /// tables (column order ignored, like the python harness) and state.
    fn assert_paths_agree(program: &str, allow_undefined: bool) {
        let _guard = env_lock();
        // Both line drivers: streaming (threshold 0) and indexed (never streams).
        for min_bytes in ["0", "18446744073709551615"] {
            std::env::set_var("NC_STREAM_MIN_BYTES", min_bytes);
            assert_driver_agrees(program, allow_undefined);
            std::env::remove_var("NC_STREAM_MIN_BYTES");
        }
    }

    fn assert_driver_agrees(program: &str, allow_undefined: bool) {
        let full = run(program, false, allow_undefined);
        let fast = run(program, true, allow_undefined);
        match (full, fast) {
            (Ok((full_table, full_state)), Ok((fast_table, fast_state))) => {
                assert_eq!(
                    sorted_columns(&full_table),
                    sorted_columns(&fast_table),
                    "table mismatch for program:\n{program}"
                );
                assert_eq!(
                    full_state.symbol_table, fast_state.symbol_table,
                    "symbols for:\n{program}"
                );
                assert_eq!(full_state.axes, fast_state.axes, "axes for:\n{program}");
                assert_eq!(
                    full_state.translation, fast_state.translation,
                    "translation for:\n{program}"
                );
                assert_eq!(full_state.rotation, fast_state.rotation, "rotation for:\n{program}");
            }
            (Err(full_err), Err(fast_err)) => {
                // Both error. Interpretation errors (undefined variable,
                // loop limit, ...) are produced by shared code and match
                // exactly; pure parse errors are worded per entry rule
                // (whole-file vs sparse_lines), so only require the same line.
                let full_msg = full_err.to_string();
                let fast_msg = fast_err.to_string();
                if full_msg.contains("Parse error") || fast_msg.contains("Parse error") {
                    let line_of = |msg: &str| msg.lines().find(|l| l.starts_with("Line:")).map(str::to_string);
                    assert_eq!(
                        line_of(&full_msg),
                        line_of(&fast_msg),
                        "parse-error line for:\n{program}"
                    );
                } else {
                    assert_eq!(full_msg, fast_msg, "error mismatch for program:\n{program}");
                }
            }
            (Ok(_), Err(e)) => panic!("fast path errored, full path succeeded on:\n{program}\n{e}"),
            (Err(e), Ok(_)) => panic!("full path errored, fast path succeeded on:\n{program}\n{e}"),
        }
    }

    #[test]
    fn ic_product_words_match_full_parse() {
        for program in [
            // the CAM extrusion shape, multiplier reassigned mid-program
            "E_MULTIPLIER = 1\nE=0\nG1 X1 E=IC(E_MULTIPLIER*0.02988) ELX=10335.146\nE_MULTIPLIER = 2\nX2 E=IC(E_MULTIPLIER*0.5)",
            // NUMBER*IDENT and bare NUMBER inside IC
            "M_A = 3\nE=0\nE=IC(0.25*M_A)\nE=IC(2)\nE=IC(-1.5)",
            // IC before the axis has a value (indeterminate-warning path)
            "M_A = 2\nE=IC(M_A*0.5)",
            // IC on a plain variable (stored to the symbol table, like pest)
            "M_A = 2\nSOMEVAR=IC(M_A*3)",
            // IC with whitespace and lowercase ic
            "M_A = 1\nE=0\nE=ic( M_A * 0.5 )",
            // IC under an active TRANS: output must be machine coordinates
            "TRANS E10\nM_A = 1\nE=0\nE=IC(M_A*0.5)",
            // not claimed (IDENT*IDENT, nested, sums): must still agree
            "A_1 = 1\nB_1 = 2\nE=0\nE=IC(A_1*B_1)\nE=IC((A_1)*2)\nE=IC(A_1+1)",
        ] {
            assert_paths_agree(program, false);
        }
    }

    #[test]
    fn ic_undefined_multiplier_matches_full_parse() {
        // Undefined IDENT: identical error without allow_undefined_variables,
        // identical init-to-zero behavior with it.
        assert_paths_agree("E=0\nE=IC(NOT_DEFINED*0.5)", false);
        assert_paths_agree("E=0\nE=IC(NOT_DEFINED*0.5)", true);
    }

    #[test]
    fn paren_product_words_match_full_parse() {
        for program in [
            "F_MULTI = 1\nG1 X1 F=(F_MULTI*1314)\nF_MULTI = 2\nX2 F=(F_MULTI*30000)",
            "F_MULTI = 1.5\nF=(2*F_MULTI)\nF=(2400)",
            "F=(NOT_DEFINED*10)",
        ] {
            assert_paths_agree(program, true);
        }
        assert_paths_agree("F=(NOT_DEFINED*10)", false);
    }

    #[test]
    fn constant_expressions_match_full_parse() {
        for program in [
            // the CAM progress/material shapes
            "MATERIAL_STILL_NEEDED = 149582.2969-17.7451\nPROGRAM_PROGRESS = 100 * 1/2222\nMATERIAL_PROGRESS = 100*38.0828/149582.2969",
            // precedence and unary minus
            "P_1 = 1+2*3\nP_2 = -2*3\nP_3 = 2--3\nP_4 = 2- -3\nP_5 = 10/4/5\nX=1+1",
            // whitespace around '='
            "E_MULTIPLIER  = 1\nCTOL = 1\nX = 5",
            // not claimed (DIV/MOD word operators, variables, parens)
            "P_1 = 7 DIV 4.1\nP_2 = 7 MOD 4\nP_3 = (1+2)*3\nP_4 = P_3*2",
        ] {
            assert_paths_agree(program, false);
        }
        // word operator after a folded expression must not split the line
        // into assignment + call ("X=5 DIV R1" is X = (5 DIV R1) in the
        // grammar); also with an undefined operand (identical errors).
        assert_paths_agree("R1=10\nX=5 DIV R1\nX=5 MOD R1", false);
        assert_paths_agree("X=5 DIV UNSET\nX1", false);
    }

    #[test]
    fn reserved_word_assignment_matches_full_parse() {
        // reserved words are not identifiers: both paths must error alike
        assert_paths_agree("OF=5", false);
        assert_paths_agree("UNTIL=1", false);
    }

    #[test]
    fn bare_calls_match_full_parse() {
        for program in [
            // parameterless subprogram calls, incl. pest's trailing-space span
            "N53 MATERIAL_UPDATE\nN37 EXTRUDER_ON ;(heaters)\nX1 LAYER_CHANGE M3\nRESET_LAYERS\t;tab",
            // lowercase word is a call, uppercase single letter too
            "x100\nX100",
            // calls that collide with special words are not claimed
            "DEF REAL DEPTH=2.5\nX=DEPTH\nTRANS X10\nX1\nTRANS\nX2",
            // repetition counts and PCALL take the grammar
            "X1\nL6 P2\nL6 P=2\nPCALL L6\nCALLED X2\nX3",
        ] {
            assert_paths_agree(program, false);
        }
        // a second call in a block: identical error on both paths
        assert_paths_agree("X1\nFOO BAR", false);
        // words without spaces, or an axis-word typo (#140): identical error on both paths
        assert_paths_agree("X1\nY2O", false);
        assert_paths_agree("X1\nN10G55\nX2", false);
        assert_paths_agree("N20G1X3 Y0 Z0", false);
        assert_paths_agree("x1\nn10g55", false);
        // a repeat count before the name: identical error on both paths
        assert_paths_agree("X1\nP=3 FOO", false);
        // frame keyword mid-block: identical UnsupportedStatement error
        assert_paths_agree("G1 CROTS X0", false);
    }

    #[test]
    fn havoc_shaped_program_matches_full_parse() {
        // A miniature of the real Havoc file exercising every new form.
        let program = "\
DEF REAL F_MULTI
N5 X_COMP=0
N10 TOTAL_LAYER_NR = 2222
N33 G507
N35 E_MULTIPLIER  = 1
N36 F_MULTI = 1
N37 EXTRUDER_ON ;(heaters and transport)
N41 STOPRE
N49 MATERIAL_STILL_NEEDED = 149582.2969-17.7451 ;cm3
N51 MATERIAL_PROGRESS = 100*17.7451/149582.2969 ;cm3
N53 MATERIAL_UPDATE
E=0
N55 G1 X347.964 Y-45.000 Z47.965 A0 B0 C0 ELX=10381.483 F=(F_MULTI*30000)
N57 G1 X347.964 Y-45.000 Z-2.035 A0 B0 C0 E=IC(E_MULTIPLIER*0.00000) ELX=10412.522 F=(F_MULTI*1314)
N58 G1 X353.367 Y-45.000 Z-2.035 A0 B0 C0 E=IC(E_MULTIPLIER*0.04602) ELX=10416.787
N80 LAYER_CHANGE
N81 PROGRAM_PROGRESS = 100 * 1/2222
N83 TIMELAPSE_PICTURE
M30
";
        assert_paths_agree(program, true);
    }

    #[test]
    fn grammar_heavy_programs_match_full_parse() {
        // No ratio guard any more: a program that is mostly or entirely
        // grammar-bound runs on the fast path too and must agree with the
        // whole-file parse, including an empty program.
        let all_grammar: String = (0..3000).map(|_| "X=SIN(30)\n").collect();
        let mut mixed = String::new();
        for i in 0..3000 {
            mixed.push_str(if i % 3 == 0 { "X1.5 Y2.5\n" } else { "X=SIN(30)\n" });
        }
        for program in [all_grammar.as_str(), mixed.as_str(), "", "\n\n", "; only a comment"] {
            assert_paths_agree(program, false);
        }
    }

    #[test]
    fn numeric_subprogram_calls_match_full_parse() {
        for call in [
            "SUPPORT_PIN_TRIGGER(2.5)",
            "support_pin_trigger ( -2.5, 0, 3. )",
            "CUSTOM()",
            "CUSTOM ( )",
            "CUSTOM(1)   ; comment",
        ] {
            let line = format!("N20 target: {call}");
            assert!(matches!(
                super::decode_line(&line, 2, &mut Vec::new()),
                super::DecodeResult::Trivial(..)
            ));
            assert_paths_agree(&format!("X1\n{line}\nX2"), false);
        }
        for call in [
            "CUSTOM(1+2)",
            "CUSTOM(unknown)",
            "CUSTOM(\"text\")",
            "CUSTOM(,2)",
            "CUSTOM(1,)",
            "CUSTOM(1",
            "CUSTOM(1e3)",
            "CUSTOM((1))",
            "CUSTOM(1,,2)",
            "TRANS(1)",
            "IF(1)",
            "CUSTOM(1) OTHER(2)",
        ] {
            assert!(matches!(
                super::decode_line(call, 1, &mut Vec::new()),
                super::DecodeResult::NeedsGrammar
            ));
            assert_paths_agree(&format!("X1\n{call}\nX2"), false);
        }
    }

    #[test]
    fn scattered_numeric_calls_stay_on_the_fast_path() {
        // Numeric subprogram calls spread through a long program decode as
        // trivial lines, so none of them needs the grammar (#69).
        let mut program = String::from("F1000\n");
        for index in 0..100_000 {
            if index % 1000 == 999 {
                program.push_str("SUPPORT_PIN_TRIGGER(2.5)\n");
            } else {
                program.push_str("G1 X1 Y2\n");
            }
        }
        let mut state = crate::state::State::new(
            vec!["X".to_string(), "Y".to_string(), "F".to_string()],
            200_000,
            None,
            false,
        );
        state.set_input(&program);
        let mut output = crate::output::OutputRows::collect();
        super::interpret_lines(&program, &mut output, &mut state).expect("no error");
        assert_eq!(output.finish().expect("rows").len(), 100_001);
        assert_paths_agree(&program, false);
    }

    #[test]
    fn scattered_grammar_lines_stay_on_the_fast_path() {
        // A few hundred grammar-bound lines spread through a long program used
        // to exhaust the newline-padding budget and decline the whole program
        // (#69); the sparse parse costs O(input) however they are spread.
        let mut program = String::from("F1000\n");
        for index in 0..100_000 {
            if index % 1000 == 999 {
                program.push_str("X=SIN(30) Y=COS(60)\n");
            } else {
                program.push_str("G1 X1 Y2\n");
            }
        }
        let mut state = crate::state::State::new(
            vec!["X".to_string(), "Y".to_string(), "F".to_string()],
            200_000,
            None,
            false,
        );
        state.set_input(&program);
        let mut output = crate::output::OutputRows::collect();
        super::interpret_lines(&program, &mut output, &mut state).expect("no error");
        assert_eq!(output.finish().expect("rows").len(), 100_001);
        assert_paths_agree(&program, false);
    }

    #[test]
    fn sparse_parse_keeps_whole_file_positions() {
        // Errors and rows from grammar-bound lines must report their
        // whole-file line and column, including after CRLF line endings,
        // leading whitespace and a last line without a newline.
        for program in [
            "X1\r\nX=SIN(30)\r\nX2\r\n",
            "X1\n   X=SIN(30)\nX2",
            "X1\n\n\nX=SIN(30)\n\nX=COS(60)",
            "; comment only\nX=SIN(30)\n; another\n",
        ] {
            assert_paths_agree(program, false);
        }
        let _guard = env_lock();
        let error = run("X1\r\nX2\r\n  X=\r\nX3", true, false).expect_err("parse error");
        let message = error.to_string();
        assert!(message.contains("on line 3"), "{message}");
        assert!(message.contains("Line:   X="), "{message}");
        let error = run("X1\nX=SIN(30)\nX2 junk(\nX3", true, false).expect_err("parse error");
        let message = error.to_string();
        assert!(message.contains("on line 3"), "{message}");
        assert!(message.contains("Line: X2 junk("), "{message}");
    }

    #[test]
    fn jump_index_is_skipped_without_goto_and_kept_with_it() {
        // Without a GOTO the jump index is never consulted, so it is not
        // built; every jump form must still resolve, in both directions,
        // with block numbers and labels, and a GOTO in a comment is harmless.
        for program in [
            "N10 X1\nN20 X2\nM30",
            "; goto in a comment\nN10 X1\nN20 X2",
            "GOTOF SKIP\nX999\nSKIP: X2",
            "N10 R1=0\nN20 X=R1\nR1=R1+1\nIF R1<3 GOTOB N20\nM30",
            "gotof N30\nX999\nN30 X2",
            "N10 X1\nGOTOF N10",
            "GOTOC MISSING\nX2",
            "N10 X1\nGOTO TYPO",
        ] {
            assert_paths_agree(program, false);
        }
    }

    #[test]
    fn streaming_eligibility_and_nested_error_locations() {
        let mut state = crate::state::State::new(vec!["X".into()], 100, None, false);
        for program in [
            "X1\nLABEL: X=SIN(30)",
            "X1\nDEF REAL VALUE=2\nTRANS X=VALUE",
            "DEF STRING TEXT=\"GOTO\"\nX=SIN(30) ; GOTO in a comment",
        ] {
            state.set_input(program);
            assert!(super::preflight_streaming(program, &state).unwrap());
            assert_paths_agree(program, false);
        }
        for program in ["X1\nGOTOF END\nEND: M30", "X1\nIF 1==1 GOTOC UNKNOWN", "GOTOS"] {
            state.set_input(program);
            assert!(!super::preflight_streaming(program, &state).unwrap());
        }
        for tail in [
            "X=SIN(MISSING)",
            "X=1/0",
            "DEF STRING TEXT=\"abc\"\nTEXT[99]=\"x\"",
            "TRANS X=MISSING",
            "ATOL[ELX]=1",
        ] {
            assert_paths_agree(&format!("; café\r\n\r\nN10 X1\r\n{tail}"), false);
        }
    }

    #[test]
    fn streaming_validates_syntax_before_emitting_even_after_m30() {
        let program = "X=SIN(MISSING)\nM30\n  X=";
        let mut state = crate::state::State::new(vec!["X".into()], 100, None, false);
        state.set_input(program);
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        let mut output = crate::output::OutputRows::stream(tx);
        let _guard = env_lock();
        std::env::set_var("NC_STREAM_MIN_BYTES", "0");
        let result = super::interpret_lines(program, &mut output, &mut state);
        std::env::remove_var("NC_STREAM_MIN_BYTES");
        let error = result.unwrap_err();
        assert!(matches!(error.error, ParsingError::ParsingContext { line_no: 3, .. }));
        assert!(rx.try_recv().is_err(), "syntax failure must not emit earlier rows");
    }

    /// Programs past STREAM_PARALLEL_MIN_BYTES and several decode chunks long
    /// take the pipelined decode; output, M30 and late runtime errors agree.
    #[test]
    fn pipelined_streaming_matches_full_parse() {
        use std::fmt::Write;
        let mut body = String::from("MULTIPLIER=2\nR1=0\nF1000\n");
        for i in 0..3 * super::STREAM_CHUNK_LINES {
            if i % 997 == 0 {
                body.push_str("X=SIN(30) R1=R1+1\n");
            } else {
                writeln!(body, "N{i} G1 X{}.5 Y{} E=IC(MULTIPLIER*0.01) ; c", i % 100, i % 7).unwrap();
            }
        }
        assert!(body.len() > super::STREAM_PARALLEL_MIN_BYTES);
        let mid = body.len() / 2 + body[body.len() / 2..].find('\n').unwrap() + 1;
        for program in [
            body.clone(),
            format!("{}M30\n{}", &body[..mid], &body[mid..]),
            format!("{}X=SIN(MISSING)\n{}", &body[..mid], &body[mid..]),
        ] {
            assert_paths_agree(&program, false);
        }
        // The shared error check compares only the line text; pin the number.
        let program = format!("{}X=SIN(MISSING)\n{}", &body[..mid], &body[mid..]);
        let _guard = env_lock();
        std::env::set_var("NC_STREAM_MIN_BYTES", "0");
        let error = run(&program, true, false).unwrap_err();
        std::env::remove_var("NC_STREAM_MIN_BYTES");
        let expected = body[..mid].lines().count() + 1;
        assert_eq!(error.location().map(|l| l.line), Some(expected), "{error}");
    }

    #[test]
    fn preflight_chunks_agree_with_a_single_chunk() {
        let mut state = crate::state::State::new(vec!["X".into()], 100, None, false);
        let body: String = (0..300).map(|i| format!("N{i} X{i} ; café\r\n")).collect();
        let cases = [
            (format!("{body}X=SIN(30)\r\n{body}"), Ok(true)),
            (format!("{body}GOTOF END\r\n{body}END: M30"), Ok(false)),
            (format!("{body}X=SIN(\r\n{body}GOTOF END\r\n{body}END: M30"), Err(301)),
            (format!("{body}GOTOF END\r\n{body}X=SIN(\r\n{body}END: M30"), Ok(false)),
            (format!("{body}{body}X=SIN("), Err(601)),
        ];
        for (program, expected) in &cases {
            state.set_input(program);
            for parts in [1, 2, 7, 64, 5000] {
                let got = super::preflight_streaming_in(program, &state, parts).map_err(|e| match e.error {
                    ParsingError::ParsingContext { line_no, .. } => line_no,
                    other => panic!("unexpected error {other:?}"),
                });
                assert_eq!(&got, expected, "parts={parts}");
                let chunks = super::chunk_at_newlines(program, parts);
                let joined: String = chunks.iter().map(|range| &program[range.clone()]).collect();
                assert_eq!(joined, *program, "parts={parts}");
            }
        }
    }

    #[test]
    fn decoder_declines_lines_the_grammar_reads_differently() {
        // #83: the decoder used to claim these with a meaning the grammar
        // does not give them (N10X5 is a call there, TRANS=5 a parse error,
        // AND continues the expression).
        for line in [
            "N10X5",
            "N10LBL: X1",
            "TRANS=5",
            "ROT = 1",
            "X=5 AND Y1",
            "X=5 or Y1",
            "X=5 XOR Y1",
            "X=5 B_AND Y1",
            "X=5 B_OR Y1",
            "X=5 B_XOR Y1",
        ] {
            assert!(
                matches!(
                    super::decode_line(line, 1, &mut Vec::new()),
                    super::DecodeResult::NeedsGrammar
                ),
                "{line:?} must take the grammar"
            );
        }
        for program in [
            "G0 X0\nN10X5",
            "G0 X0\nN10LBL: X1",
            "G0 X0\nTRANS=5\nX1",
            "R1=3\nX=5 AND Y1",
            "R1=3\nX=6 B_AND R1\nY=0 OR R1",
        ] {
            assert_paths_agree(program, true);
            assert_paths_agree(program, false);
        }
    }

    #[test]
    fn decoded_random_lines_match_the_grammar() {
        // Token soup with and without separators: every line the decoder
        // claims must give the grammar's result. Found the three #83 classes.
        let tokens = [
            "N10", "N", "10", "X5", "X", "Y1", "=", "5", "-3", "2.5", ".5", "AND", "OR", "XOR", "B_AND", "B_OR",
            "B_XOR", "DIV", "MOD", "NOT", "TRANS", "ROT", "SCALE", "MIRROR", "RPL", "DEF", "IC(2)", "(3*R1)", "(", ")",
            "*", "+", "/", "LBL:", ";c", "G1", "M3", "R1", "_V", "SIN(30)", "E", "F100", "IF", "GOTOF", "X1=", "T",
            "\"s\"", "[", ",", "<", "x5", "n10", "SET", "$P", "G01", "g003", "M03", "+.5", "1.", "-.",
        ];
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = |bound: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % bound as u64) as usize
        };
        let mut seen = std::collections::HashSet::new();
        for _ in 0..20_000 {
            let mut line = String::new();
            for _ in 0..1 + next(5) {
                line.push_str(tokens[next(tokens.len())]);
                if next(3) != 0 {
                    line.push(' ');
                }
            }
            let line = line.trim_end().to_string();
            if !seen.insert(line.clone())
                || !matches!(
                    super::decode_line(&line, 2, &mut Vec::new()),
                    super::DecodeResult::Trivial(..)
                )
            {
                continue;
            }
            let program = format!("G0 X0\n{line}");
            assert_paths_agree(&program, true);
            assert_paths_agree(&program, false);
        }
    }

    /// A word as both sides report it: kind, upper-cased text, byte range
    /// (None where the decoder holds a normalized key, not a slice) and G group.
    type Compared = (
        &'static str,
        String,
        Option<std::ops::Range<usize>>,
        Option<&'static str>,
    );

    /// The words the decoder claims for `line`, in the source map's terms.
    fn decoder_words(line: &str) -> Option<Vec<Compared>> {
        let at = |part: &str| -> Compared {
            let range = (part.as_ptr() as usize)
                .checked_sub(line.as_ptr() as usize)
                .filter(|start| start + part.len() <= line.len())
                .map(|start| start..start + part.len());
            ("", part.to_uppercase(), range, None)
        };
        let with = |kind: &'static str, group: Option<&'static str>, part: &str| {
            let (_, text, range, _) = at(part);
            (kind, text, range, group)
        };
        let mut arena = Vec::new();
        let super::DecodeResult::Trivial(decoded, label) = super::decode_line(line, 1, &mut arena) else {
            return None;
        };
        let mut words = Vec::new();
        if let Some(n) = decoded.n {
            words.push(with("block_number", None, n));
        }
        if let Some(label) = label {
            words.push(("label", label, None, None));
        }
        for word in &arena[decoded.words.clone()] {
            words.push(match *word {
                super::Word::Assign(key, _) | super::Word::AssignDynamic { key, .. } => with("assign", None, key),
                super::Word::GCommand(group, written) => with("g_command", Some(group), written),
                super::Word::MCode(code) => with("m_code", None, code),
                super::Word::Call { value } => with("call", None, value.trim()),
            });
        }
        if let Some(comment) = decoded.comment {
            words.push(with("comment", None, comment));
        }
        Some(words)
    }

    /// The top-level words of the source map in the shape of [`decoder_words`].
    fn map_words(line: &str) -> Vec<Compared> {
        use crate::source_map::WordKind;
        let mapped = crate::source_map::map_line(line);
        // The decoder runs a line without the block check, so it must claim none the check refuses.
        assert_eq!(mapped.diagnostic, None, "the decoder claims {line:?}");
        let text = |range: &std::ops::Range<usize>| line[range.clone()].to_uppercase();
        mapped
            .words
            .iter()
            .filter(|w| w.parent.is_none())
            .map(|w| {
                let (kind, range) = match w.kind {
                    WordKind::BlockNumber => ("block_number", w.value.clone().expect("digits")),
                    WordKind::Label => ("label", w.name.clone().expect("name")),
                    WordKind::Address | WordKind::Assignment => ("assign", w.name.clone().expect("name")),
                    other => (other.name(), w.span.clone()),
                };
                (kind, text(&range), Some(range), w.group)
            })
            .collect()
    }

    fn assert_decoder_matches_map(line: &str) {
        let Some(decoded) = decoder_words(line) else { return };
        let mapped = map_words(line);
        let strip = |words: &[Compared]| -> Vec<(&'static str, String, Option<&'static str>)> {
            words.iter().map(|(k, t, _, g)| (*k, t.clone(), *g)).collect()
        };
        assert_eq!(
            strip(&decoded),
            strip(&mapped),
            "decoder and source map disagree on {line:?}"
        );
        for (d, m) in decoded.iter().zip(&mapped) {
            if d.2.is_some() {
                assert_eq!(
                    d.2, m.2,
                    "decoder and source map place {:?} differently in {line:?}",
                    d.1
                );
            }
        }
    }

    #[test]
    fn decoded_lines_match_the_source_map() {
        // #163: every line the decoder claims has the words the map reports, at the same bytes.
        for line in [
            "N38 X-45.414 Y-8.835 Z49. A=0.0 ELX=3083.63 ; comment",
            "E=IC(E_MULTIPLIER*0.02166) F=(F_MULTI*1314)",
            "N10 G01 X1 M03 ; Ø 12 mm",
            "G1 X1 BSPLINE",
            "N53 MATERIAL_UPDATE\t;tab",
            "LBL1: X1",
            "N10 ; only a comment",
            "x100 g1 m3",
            "SETAL(67037)",
            "X = 10",
        ] {
            assert!(decoder_words(line).is_some(), "{line:?} should be decoded");
            assert_decoder_matches_map(line);
        }
        let tokens = [
            "N10", "N", "10", "X5", "X", "Y1", "=", "5", "-3", "2.5", ".5", "AND", "OR", "TRANS", "DEF", "IC(2)",
            "(3*R1)", "(", ")", "*", "LBL:", ";c", ";Ø", "G1", "M3", "R1", "_V", "E", "F100", "IF", "GOTOF", "T",
            "\"s\"", "x5", "n10", "G01", "g003", "M03", "+.5", "1.", "BSPLINE", "CALLED", "N10G55", "P2", "\t", "M5",
            "M30", "M8", "M9", "G999", "G58", "TOFRAME", "PRESETON", "RET", "/", "/1",
        ];
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = |bound: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % bound as u64) as usize
        };
        let mut claimed = 0;
        for _ in 0..20_000 {
            let mut line = String::new();
            for _ in 0..1 + next(6) {
                line.push_str(tokens[next(tokens.len())]);
                if next(3) != 0 {
                    line.push(' ');
                }
            }
            if decoder_words(&line).is_some() {
                claimed += 1;
                assert_decoder_matches_map(&line);
            }
        }
        assert!(
            claimed > 1_000,
            "the soup should exercise the decoder, claimed {claimed}"
        );
    }

    #[test]
    fn line_errors_say_what_may_stand_at_the_error() {
        // #163: both drivers and the map word a parse error with the line grammar.
        let start = "expected the end of the line, or a control statement, or a comment (;...), or a jump label, \
                     or a statement, or a declaration (PROC/EXTERN/REDEF), or a variable definition (DEF), \
                     or a frame instruction (TRANS/ROT/...)";
        let after_words = "expected the end of the line, or a comment (;...), or a statement";
        let _guard = env_lock();
        for (program, line, expected) in [
            // At the first character pest names only the entry rule.
            ("@\n", 1, start),
            ("N10\n%\n", 2, start),
            ("N10 @\n", 1, start),
            ("X1 )\n", 1, after_words),
            ("R1=1\nIF R1==1\nX1 )\nENDIF\n", 3, after_words),
            (
                "IF R1>2 G0 X1\nENDIF\n",
                1,
                "expected the end of the line, or a comment (;...), or a jump (GOTO/GOTOF/GOTOB/GOTOC), \
                 or a comparison operator, or an operator",
            ),
            ("A1B (\n", 1, "expected an expression, or a quoted string"),
            ("R1=SIN(\n", 1, "expected an expression, or a quoted string"),
            (
                "X1\nN20 Y=\n",
                2,
                "expected an incremental value IC(...), or an expression, or a quoted string, \
                 or a frame value (CTRANS/CROT/...)",
            ),
        ] {
            for stage1 in ["0", "1"] {
                std::env::set_var("NC_STAGE1", stage1);
                let result = nc_to_table(program, None, None, None, 100, false, None, true, None);
                std::env::remove_var("NC_STAGE1");
                let error = result.err().unwrap_or_else(|| panic!("{program:?} parses"));
                assert_eq!(error.location().map(|l| l.line), Some(line), "{program:?}");
                assert_eq!(error.details(), expected, "{program:?} with NC_STAGE1={stage1}");
            }
            let wrong = program.lines().nth(line - 1).expect("the line exists");
            assert_eq!(
                crate::source_map::map_line(wrong).diagnostic.as_deref(),
                Some(expected),
                "{wrong:?}"
            );
        }
    }

    /// The names a run and its map are given.
    struct Names {
        subprograms: &'static [(&'static str, &'static str)],
        required: &'static [&'static str],
        m_functions: &'static [(u32, &'static str)],
        external: &'static [&'static str],
    }

    const NAMES: [Names; 3] = [
        Names {
            subprograms: &[],
            required: &[],
            m_functions: &[],
            external: &[],
        },
        Names {
            subprograms: &[
                ("A1B", "M17\n"),
                ("foo", "PROC FOO(STRING[10] S1=\"x\", REAL A1=1)\nM17\n"),
                ("N10G55", "M17\n"),
            ],
            required: &[],
            m_functions: &[],
            external: &[],
        },
        Names {
            subprograms: &[("foo", "M17\n"), ("BAR", "X=\nM17\n")],
            required: &["TC", "CALLED"],
            m_functions: &[(6, "TC"), (3, "FOO")],
            external: &["PLC", "$AA_IW", "R1"],
        },
    ];

    struct Zero;

    impl crate::subprogram::ExternalVariables for Zero {
        fn read(
            &mut self,
            _: &str,
            _: &[crate::subprogram::ExternalIndex],
        ) -> Result<f64, crate::subprogram::ExternalError> {
            Ok(0.0)
        }

        fn write(
            &mut self,
            _: &str,
            _: &[crate::subprogram::ExternalIndex],
            _: f64,
        ) -> Result<(), crate::subprogram::ExternalError> {
            Ok(())
        }
    }

    impl Names {
        /// The error of running `program` with these names.
        fn run(&self, program: &str, stage1: bool) -> Option<crate::errors::RunError> {
            let strings = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<Vec<_>>();
            let extensions = crate::subprogram::Extensions {
                subprograms: self
                    .subprograms
                    .iter()
                    .map(|(name, text)| (name.to_string(), text.to_string()))
                    .collect(),
                required_subprograms: strings(self.required),
                m_functions: self
                    .m_functions
                    .iter()
                    .map(|(number, name)| (*number, name.to_string()))
                    .collect(),
                external: (!self.external.is_empty()).then(|| {
                    (
                        strings(self.external),
                        Box::new(Zero) as Box<dyn crate::subprogram::ExternalVariables>,
                    )
                }),
                ..Default::default()
            };
            std::env::set_var("NC_STAGE1", if stage1 { "1" } else { "0" });
            let result = crate::interpreter::run_table(
                program.into(),
                None,
                None,
                None,
                100,
                false,
                None,
                true,
                None,
                extensions,
            );
            std::env::remove_var("NC_STAGE1");
            result.err()
        }

        /// The diagnostics of the lines of `program`, mapped with these names.
        fn diagnostics(&self, program: &str) -> Vec<Option<String>> {
            let strings = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<Vec<_>>();
            let texts = self
                .subprograms
                .iter()
                .map(|(name, text)| (name.to_string(), *text))
                .collect();
            let mapper = crate::source_map::SourceMapper::new(program, texts, None)
                .expect("names are distinct")
                .with_names(crate::source_map::RunNames {
                    required_subprograms: strings(self.required),
                    m_function_subprograms: self
                        .m_functions
                        .iter()
                        .map(|(number, name)| (*number, name.to_string()))
                        .collect(),
                    external_variables: strings(self.external),
                });
            let lines = crate::block_ids::lines(program).count();
            let chunks = mapper.map_all(crate::source_map::MAP_CHUNK_BLOCKS);
            let diagnostics = chunks.iter().flat_map(|chunk| {
                (0..chunk.blocks.line.len()).map(|row| chunk.blocks.diagnostic.get(row).map(str::to_string))
            });
            // The main program is mapped first.
            diagnostics.take(lines).collect()
        }
    }

    /// The differential test of #163. The origin every error carries from
    /// where it is made says whether the map must report it: an error of the
    /// text is the diagnostic of its line, and an error of the run names the
    /// cause the text does not hold. An internal error is a bug.
    fn assert_error_is_mapped(
        program: &str,
        error: &crate::errors::RunError,
        diagnostics: &[Option<String>],
    ) -> crate::errors::Origin {
        use crate::errors::{Cause, Origin};
        match error.origin {
            Origin::Run(Cause::Internal) => panic!("{program:?} reaches an internal error: {}", error.error),
            Origin::Run(_) => {}
            Origin::Text => match error.error.location() {
                Some(location) => assert_eq!(
                    diagnostics[location.line - 1].as_deref(),
                    Some(error.error.details().as_str()),
                    "line {} of {program:?}",
                    location.line
                ),
                // An error without a line is on one of the lines the map refuses.
                None => assert!(
                    diagnostics.contains(&Some(error.error.details())),
                    "{program:?} has no diagnostic: {}",
                    error.error
                ),
            },
        }
        error.origin
    }

    #[test]
    fn the_error_of_a_program_is_the_diagnostic_of_its_line() {
        // #163: a program of several lines stops on one of them, whichever driver ran.
        let _guard = env_lock();
        let soup = crate::source_map::tests::soup_lines(6_000, 0xE703_7ED1_A0B4_28DB);
        let mut origins = std::collections::BTreeMap::new();
        for lines in soup.chunks(4) {
            let program = lines.join("\n");
            for names in &NAMES {
                let diagnostics = names.diagnostics(&program);
                for stage1 in [false, true] {
                    if let Some(error) = names.run(&program, stage1) {
                        let origin = assert_error_is_mapped(&program, &error, &diagnostics);
                        *origins.entry(format!("{origin:?}")).or_insert(0) += 1;
                    }
                }
            }
        }
        assert!(origins["Text"] > 3_000 && origins.len() > 1, "{origins:?}");
    }

    #[test]
    fn a_string_ends_on_its_line() {
        // #178: both drivers and the map stop at the line that opens the string.
        let _guard = env_lock();
        for (program, line) in [
            ("MSG(\"a\nb\")\nG1 X1 F1", 1),
            ("IF 1==1\nMSG(\"A\nB\")\nENDIF", 2),
            ("R1=1\nDEF STRING[9] STR1=\"a\r\nb\"", 2),
        ] {
            for names in &NAMES {
                let diagnostics = names.diagnostics(program);
                for stage1 in [false, true] {
                    let error = names.run(program, stage1).unwrap_or_else(|| panic!("{program:?} runs"));
                    assert_eq!(
                        error.error.location().map(|location| location.line),
                        Some(line),
                        "{program:?}"
                    );
                    let origin = assert_error_is_mapped(program, &error, &diagnostics);
                    assert!(matches!(origin, crate::errors::Origin::Text), "{program:?}: {origin:?}");
                }
            }
        }
    }

    #[test]
    fn map_diagnostics_are_the_refusals_of_the_interpreter() {
        // #163: each line as a program. A line with a diagnostic does not run, and
        // its error is the diagnostic: no value is evaluated before the block check.
        let _guard = env_lock();
        let soup = crate::source_map::tests::soup_lines(6_000, 0xA076_1D64_78BD_642F);
        let lines: Vec<&str> = crate::source_map::tests::fixture_lines()
            .into_iter()
            .chain(soup.iter().map(String::as_str))
            .collect();
        let (mut refused, mut ran) = (0, 0);
        let mut causes = std::collections::BTreeSet::new();
        for line in lines {
            for names in &NAMES {
                let diagnostics = names.diagnostics(line);
                for stage1 in [false, true] {
                    let error = names.run(line, stage1);
                    let origin = error
                        .as_ref()
                        .map(|error| assert_error_is_mapped(line, error, &diagnostics));
                    match (diagnostics.first().cloned().flatten(), origin) {
                        (Some(_), Some(crate::errors::Origin::Text)) => refused += 1,
                        (Some(expected), Some(origin)) => {
                            panic!("{line:?} fails with {origin:?} before the refusal: {expected}")
                        }
                        (Some(expected), None) => panic!("{line:?} runs, but the map says: {expected}"),
                        (None, Some(origin)) => {
                            causes.insert(format!("{origin:?}"));
                        }
                        (None, None) => ran += 1,
                    }
                }
            }
        }
        assert!(refused > 3_000 && ran > 1_500, "{refused} refused, {ran} ran");
        assert!(causes.len() >= 6, "{causes:?}");
    }

    fn run_comment_rows(program: &str, stage1: bool, omit_comment_rows: bool) -> Table {
        std::env::set_var("NC_STAGE1", if stage1 { "1" } else { "0" });
        let extensions = crate::subprogram::Extensions {
            omit_comment_rows,
            ..Default::default()
        };
        let result = crate::interpreter::nc_to_table_with(
            program, None, None, None, 10_000, false, None, false, None, extensions,
        );
        std::env::remove_var("NC_STAGE1");
        result.map_err(|e| e.to_string()).expect("program runs").0
    }

    fn comment_texts(table: &Table) -> Vec<String> {
        match table.columns.iter().find(|(name, _)| name == "comment") {
            None => Vec::new(),
            Some((_, Column::Str(values))) => values.iter().flatten().cloned().collect(),
            Some((_, Column::Dict(values))) => values.iter().flatten().map(str::to_string).collect(),
            Some((_, other)) => panic!("comment is not a string column: {other:?}"),
        }
    }

    /// `{c}` marks a whole line: with comment rows omitted, the program with a
    /// comment there gives the rows of the program with an empty line there.
    #[test]
    fn omitted_comment_lines_give_the_rows_of_blank_lines() {
        let templates = [
            "{c}\nG1 X0 F1000\nX1 ; trailing\n",
            "G1 X0 F1000\n{c}\nX1\n{c}\n   {c}\nX2\n",
            "R1=0\nWHILE R1<3\n{c}\nX=R1\n{c}\nR1=R1+1\nENDWHILE\nM30\n",
            "FOR R2=1 TO 2\n{c}\nIF R2==1\n{c}\nX=R2\nELSE\n{c}\nY=R2\nENDIF\nENDFOR\n",
            "DEF REAL Q=5\n{c}\nR1=2\n{c}\nG1 X=Q+R1 F100\n{c}\nQ=7\n{c}\nX=Q\n",
            "N10 G1 X1 F100\n{c}\nGOTOF SKIP\n{c}\nX5\nSKIP:\n{c}\nX2\n",
            "G1 X0 F100\n{c}\nTRANS X10\n{c}\nX1\nM30\n{c}\n",
        ];
        let _guard = env_lock();
        for template in templates {
            let commented = template.replace("{c}", "; note");
            let blank = template.replace("{c}", "");
            for stage1 in [true, false] {
                let omitted = run_comment_rows(&commented, stage1, true);
                assert_eq!(
                    sorted_columns(&omitted),
                    sorted_columns(&run_comment_rows(&blank, stage1, false)),
                    "stage1={stage1}, program:\n{commented}"
                );
                assert!(!comment_texts(&omitted).contains(&"; note".to_string()));
                let kept = run_comment_rows(&commented, stage1, false);
                assert!(kept.height() > omitted.height(), "default keeps the comment rows");
            }
        }
    }

    #[test]
    fn trailing_comments_keep_their_rows() {
        let program = "G1 X0 F100 ; a\nN10 ; b\nLB: ; c\nDEF REAL Q=1 ; d\nR1=0\nWHILE R1<1 ; e\nR1=R1+1\nENDWHILE\nIF R1==1 ; f\nX2\nENDIF\n; g\n";
        let _guard = env_lock();
        for stage1 in [true, false] {
            let expected: Vec<String> = ["a", "b", "c", "d", "e", "f"]
                .iter()
                .map(|c| format!("; {c}"))
                .collect();
            assert_eq!(comment_texts(&run_comment_rows(program, stage1, true)), expected);
            let mut with_standalone = expected.clone();
            with_standalone.push("; g".to_string());
            assert_eq!(
                comment_texts(&run_comment_rows(program, stage1, false)),
                with_standalone
            );
        }
    }
}
