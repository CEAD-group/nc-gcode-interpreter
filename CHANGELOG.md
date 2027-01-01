# Changelog

Notable changes to **nc-gcode-interpreter**. The format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions are git tags,
released to PyPI.

## [Unreleased]

### Added

- `ACC[<axis>]=<pct>`, `JERKLIM[<axis>]=<pct>` and `VELOLIM[<axis>]=<pct>`
  are modal per-axis state, like `FGREF[<axis>]` (#168, manual 3.7.7,
  4.14.11.2 and 4.14.11.1). Each programmed axis gets a forward-filled float
  column named as programmed with the axis in upper case (`JERKLIM[X]`,
  `ACC[RA1]`), placed after the `FGREF` columns. A column exists only when
  the program or the start state sets it, and null means 100 %, the value
  from machine data. The index is an axis name, so no `axis_index_map` entry
  is needed; these statements used to need one, were then stored as an array
  variable and never reached the output.
  - The value may be an expression and is checked after evaluation: a whole
    number from 1 to 200 for `ACC` and `JERKLIM`, from 1 to 100 for
    `VELOLIM`. Any other value is an error of the new kind
    `value_out_of_range`. A fraction (`ACC[X]=50.5`) is refused and not
    rounded: the manual gives the type as INT in 3.7.7 and as unsigned REAL
    in 5.2.2, so what the control stores for a fraction is not established.
    A whole number written or computed as a REAL (`50.0`, `0.5*100`) is
    accepted. A computed value that equals a whole number by the relative
    tolerance of 1e-12 the control uses to compare REAL values (manual
    4.1.3.6), such as `1.1*100`, is stored as that whole number.
  - The index is resolved by one rule, shared with `FGREF`. A configured
    channel axis is taken, also one named like a spindle (`S1` in
    `axis_identifiers`). Otherwise a spindle (`S`, `S<n>`, `SPI(<n>)`) is an
    `unsupported_statement` error, because spindles are not modelled; the
    message says that `JERKLIM` and `FGREF` have no spindle form. Any other
    index, including the addresses `N`, `F`, `D` and `T`, is an
    `unexpected_axis` error whose text lists the channel axes only.
  - `JERKLIM` acts only while `SOFT` is active. A motion block that runs
    with a `JERKLIM` other than 100 while `BRISK` or `DRIVE` is active gives
    a warning, once per axis and run, and the value stays in its column.
    While `gg21_accel_profile` is still null the reset value of G group 21
    decides (machine data MD20150, `BRISK` from the factory), so the first
    such motion block gives one warning per run that names
    `start["g_groups"]["gg21_accel_profile"]` as the place to state it.
  - `unsupported_statement` errors instead of a silently dropped value: the
    coupling variants `ACCLIMA`, `JERKLIMA` and `VELOLIMA` (manual 4.14.2.2),
    reading any of the settings (`R1=JERKLIM[X]`), `SET` or `REP` on them or
    on `FGREF`, and a command without its axis index, written (`ACC=50`) or
    read (`R1=ACC`), which used to be a variable.
  - None of the commands, `FGREF` included, is a variable name. A
    `variables` entry or a `start["symbol_table"]` or `start["string_table"]`
    entry of such a name is an `invalid_input` error, and so is such a name
    among the `names` of an `external_variables` provider, refused before the
    provider is called. `DEF REAL
    ACC[X]=50`, `DEF REAL FGREF[A]=50`, `DEF REAL ACC[5]` and `DEF INT
    JERKLIM` are `reserved_name_used_as_variable` errors; they used to be
    accepted, and a value given with an axis index was dropped.
  - The `start` input and the returned state carry them under the keys
    `acc`, `jerklim` and `velolim`, each a dict of axis to percentage next
    to `fgref`, so a run that resumes from a returned state keeps them. The
    start values are checked by the same rule as programmed values. Two
    keys that name the same axis (`{"x": 50, "X": 60}`) are an
    `invalid_input` error, also under `fgref`.
  - The interpreter does not model the reset of these values at M30 or at a
    channel reset (MD32320 `DYN_LIMIT_RESET_MASK` bit 0). The returned state
    carries what the program set last, and a run starts with what `start`
    gives it.

- `nc_source_map(program, subprograms=None, lines=None, ...)` (#163) parses a
  program without executing it and returns a `SourceMap` with two polars
  tables. `blocks` has one row per line of the main program and of each
  subprogram (`block_id`, `source`, `line`, `start`, `end`, `next`, `kind`,
  `diagnostic`). `words` has one row per word (`block_id`, `word`, `parent`,
  `kind`, `address`, `group`, and `start`/`end`, `name_*`, `index_*` and
  `value_*` ranges). Ranges are half-open UTF-8 byte offsets into the
  unchanged text; a value range covers the whole expression, spaces
  included (`JERKLIM[RA1]=100 + 50`). Comments, labels, jump targets, frame
  arguments, strings (also in a condition, a `CASE` or a `RET`), the path of
  a `PCALL`, a repeat count (`P3`) and lines that never run are all mapped.
  Every byte of a parsed line that is not a space or a tab lies in one
  top-level word. A per-axis setting (`ACC[X]=50`) is an `axis_setting`
  word, words written without a blank between them (#140) are one
  `unseparated_words` word, and a synchronized action is one
  `synchronized_action` word, from `ID=`, `IDS=` or its first keyword to the
  end of the block, with the number as `index`.
  - `kind` is what the grammar reads the line as. `unparsed` is a line the
    grammar cannot read; it has no words.
  - `diagnostic` is the error the interpreter raises for the block before
    it evaluates a value, in the same words: a parse error, an unbalanced
    control structure, or a block refused as written (a skip marker, words
    without spaces (#140), a second call in the block, an unknown G code, a
    frame instruction after another statement or with words it does not
    take, a sixth M code, `RET` with arguments, an unknown function or a
    wrong number of arguments, a word that is no valid name and no supplied
    subprogram, a synchronized action beside other words or without `DO`,
    a per-axis setting that is read,
    written without its axis index, filled with `SET` or `REP`, written as
    a coupling variant or for the spindle `S` or `SPI(<n>)`). A refused
    block keeps its kind and its words. The names given to the map are
    refused with the `ValueError` message of the run. Pass the names of the run (`subprograms`,
    `required_subprograms`, `m_function_subprograms`, `external_variables`),
    because they decide what a word is: a word that names a supplied
    subprogram is a call, and an M function mapped to a subprogram that is
    not supplied is refused.
  - Two diagnostics depend on how a block is reached and can stand on a
    block that the run accepts, in a subprogram that a replacement calls or
    that is a replacement and also called by its name: a replaced M
    function beside a call, a return or a program end, and an M function
    mapped to a subprogram that is not supplied.
  - A null diagnostic does not say that the block runs. Values, undefined
    variables, variable types, axis names, jump destinations and the text
    of a called subprogram are checked when the block executes.
  - `words_in` and `block_at` take the `source` name without regard to case
    and raise `KeyError` for a name the map does not have. An offset equal
    to the length of the source is on its last block, as a caret at the end
    of the text is.
  - The tables are built on first use, with `source`, `address` and `group`
    as categoricals. `iter_batches` maps the program batch by batch without
    building them. `words_in` and `block_at` search the sorted ranges of
    one source; `lines=` maps a region of the main program with the ids a
    full map gives it.
- `include_block_ids=True` on `nc_to_batches` and `nc_to_dataframe` adds a
  `block_id` column with the source-map id of each row's line, the line of
  the innermost subprogram for a row produced inside a call.

### Changed

- A synchronized action (manual 4.18), `[ID=<n> | IDS=<n>] [WHEN | WHENEVER |
  FROM | EVERY <condition>] DO <actions> [ELSE <actions>]`, is skipped whole:
  none of its words runs (#138). Its row holds the text of the block in
  `non_returning_function_call`. A run that skips any gives one warning at
  its end, with the first line and the number of blocks, and names the
  actions that move an axis (`POS`, `POSA`, `MOV`, `$AA_OFF` or an axis
  word), because the simulated path can then differ from the machine's.
  Before, `DO` was taken as a call of an unknown subprogram and the actions
  after it ran as statements of the program (`ID=1 DO R1=5` set `R1`), and
  the forms with a condition were parse errors. An action beside other words
  in its block, which the manual does not allow, and one without `DO`, its
  condition or an action are `unsupported_statement` errors.
  `DO`, `WHEN`, `WHENEVER`, `FROM` and
  `EVERY` are no subprogram names any more: one of them as a name in
  `subprograms`, `required_subprograms` or `m_function_subprograms` is an
  `invalid_input` error. They stay usable as variable names.
- The inputs that name subprograms are checked as one, by the call itself,
  before the run starts. Two `subprograms` keys that differ only in case
  were a plain `ValueError` there and are now an `NcError` of kind
  `invalid_input` with the text `Invalid subprograms: more than one entry
  for FOO (names are not case-sensitive)`. `NcError` is a `ValueError`, so
  `except ValueError` still catches it.
- `FOR` takes a numeric variable of the program as its counter. A per-axis
  setting, an axis or a block address as counter (`FOR ACC[X]=1 TO 3`, `FOR
  Y=1 TO 3`) is an `unsupported_statement` error; before, the loop body was
  skipped without a message, and `NC_VM=1` panicked.
- `FGREF` values are checked by one rule for the program and the `start`
  input: a number of 0 or more, as the address takes an unsigned REAL
  (manual 5.2.2). A negative `FGREF[<axis>]` in a program was accepted and
  is now a `value_out_of_range` error; `start={"fgref": {"A": 0}}` was an
  `invalid_input` error and is now accepted, so every returned state is a
  valid start.
- `FGREF[S]`, `FGREF[S1]` and `FGREF[SPI(1)]` are `unsupported_statement`
  errors like the spindle index of the other per-axis settings; `FGREF[S]`
  was an `unexpected_axis` error. The `unexpected_axis` text of `FGROUP` and
  `FGREF` lists the channel axes only, without `N`, `F`, `S`, `D` and `T`.
- `sanitize_dataframe` places the per-axis setting columns after the other
  value columns in the order `FGREF`, `ACC`, `JERKLIM`, `VELOLIM`, as
  `nc_to_dataframe` does; it used to sort them alphabetically among the
  other columns.
- A key of `start` that names an axis (under `axes`, `translation`,
  `fine_translation`, `axis_scale`, `fgref`, `acc`, `jerklim` and `velolim`,
  and the names in `fgroup`) is resolved by the rule of the configured axis
  names (#170): ASCII case is ignored and the key is otherwise taken as
  written. A key with blanks around it (`" x "`), or one that only Unicode
  case folding maps onto an axis, was accepted and is now an `invalid_input`
  error, as it is in `axis_index_map`. The names of an `fgroup` list may
  still have blanks around the commas.
- A block whose words are written without a blank between them is refused
  with an `unsupported_statement` error on its line when it runs (#140). The
  words are not split: a numeric extension must be followed by `=` or
  another special character (manual 3.2.2.3), which suggests that the
  controller reads `X10Y20` as two words, but this has not been checked on a
  controller. Both execution paths raise the same error, which names the
  word as written, for every form: `N10G55`, `N20G1X3`, `X10Y20`, a leading
  M word (`M3S1000`, `M30X5`), decimal, negative and leading-dot values
  (`X10.5Y20.5`, `X-10Y-20`, `X.5Y1`), the `=` forms (`X=10Y=20`,
  `X10Y=20`, `M30B=-2`), an underscore after a number (`X10_Y20`),
  lowercase, a frame instruction (`TRANS X10Y20`) and a word with
  parentheses (`N10G55(1)`). `M3S1000`, `M30X5`, `M30B=-2` and `X10_Y20`
  were read as two words, and `X10Y=20` stored a variable `X10Y`; the others
  were called as a subprogram with a warning, so their words had no effect,
  or gave a generic parse error. A value in brackets or quotes ends its word
  unambiguously, so the next word may still follow it without a blank
  (`Z=IC(-10)E=IC(2)`, `T="A"M6`).
- These forms are refused when their block runs, like every statement the
  interpreter does not support. The forms that were a parse error
  (`X10.5Y20.5`, `X=10Y=20`) stopped the whole program before; in a block
  that never runs, such as the body of `IF 0`, they are now not refused.
- A bare word is called only when it is a registered subprogram or a valid
  name: one that starts with two letters or underscores (manual 3.15.5), or
  an L number such as `L100`. Any other word, with or without arguments, is
  refused with an `unsupported_statement` error: an axis word with a letter
  typo (`Y2O`), `R10`, a single letter. These were recorded as subprogram
  calls. A registered subprogram takes precedence whatever its name
  (`subprograms={"A1B": ...}`).
- An assignment to a name that nothing declares and that starts with an
  address letter and a digit (`M30B=-2`, `X10Y=20`, `Q7=5`) is refused with
  the same error. So is an element of such a name (`M3FL[E]=5`,
  `M3FL[0]=SET(1,2)`), before its index is resolved, so the error names the
  word and not a missing `axis_index_map` entry. A name that exists only
  because `allow_undefined_variables` gave an undefined read the value 0 is
  not declared (`R1=M30B` then `M30B=-2`, or `M30B=M30B+1`). Declared
  variables (`DEF REAL X1A`), names supplied through `variables` or `start`,
  PROC parameters, R parameters, axes and NC addresses are unchanged.
- `iteration_limit=0` is refused (#179) with `NcError` of kind
  `invalid_input` on `nc_to_dataframe`, `nc_to_batches` and `nc_to_rows`,
  raised by the call itself, before the run starts, and with an error from
  the command line (`--iteration_limit 0`). It stopped every loop before or
  after its first pass, depending on the execution path.

- A block with a skip marker (`/`, `/1`) is refused with an
  `unsupported_statement` error on its line when it runs, instead of a parse
  error "expected a G code" before the run. Whether such a block runs
  depends on the skip levels the operator activates (manual 3.2.2.5). A
  skip block that the program jumps over no longer stops it, and a skip
  block with another error shows that error. A skip marker on a control
  structure line (`/ ENDIF`) is refused before the run.

- A parse error has the same message whichever way the program is read
  (whole file, line by line, or the lines the fast path leaves over): the
  message of the grammar for that one line.

- What a block may not contain (a second call, a frame instruction after
  another statement or with words it does not take, an unknown G code, a
  sixth M code, an unknown function, a wrong number of arguments, a read of
  `FGREF`, an omitted call argument, an M function whose subprogram is not
  supplied, ...) is checked before the values of the block are evaluated, so
  such a block now reports that error and not an undefined variable in the
  same block. A block that is never reached is not checked.
  The closing line of a control structure (the condition of `UNTIL`, a
  synchronized action after `ENDWHILE` or `ENDIF`, which is refused) is checked when the run
  reaches it, after the body.
  The same holds for what the text of a block and the served names decide
  about types: a quoted string beside an arithmetic operator or as an
  argument of an arithmetic function, a `DEF` whose value is written as the
  other kind than its type, a `DEF` of a served variable or of a block
  address (`PW`, `SD`, `PL`, ...), a quoted string as a `FOR` counter, as
  the value of a served variable or as a character of a system variable.
  The refusals of #140 and #168 that the text decides are checked at the
  same point: words without a blank, a word that is no valid name, a
  synchronized action beside other words, a per-axis setting without its axis index, read
  back, filled with `SET` or `REP`, written as a coupling variant or for
  the spindle `S` or `SPI(<n>)`, a `DEF` of a setting command, and a
  per-axis setting or a block address as a `FOR` counter. A block with one
  of these reports it before an error that the run finds in the same block
  (an unknown axis in `FOR ACC[Q]=1 TO 2`, an undefined variable beside
  `N10G55`). `ACC[S1]` stays a matter of the run, because a machine may
  have an axis named `S1`.
  An error of the preceding block comes first: a motion block without a
  feed is reported before a refusal of the next line. 0.4.5 reported a
  second call on the next line instead.
  The arguments of a call that reaches the output as written (`MSG(...)`, a
  cycle that is not supplied) are not evaluated and not checked.

- An omitted argument of a function (`SIN(,1)`) or of `FGROUP` is refused.
  It was dropped, so the arguments after it moved one place forward. A call
  of a supplied subprogram with a comma inside a string argument
  (`FOO("a,,b",1)`) is no longer refused as an omitted argument.

- An array reference with more than three indices is refused with a
  `parse_context` error on its line. It was a `parse_error` without a line.

- `required_subprograms` given as a single string raises `TypeError`. It was
  read as a list of its letters.

- A subprogram with an empty name is refused; it could not be called.

- An ordinary axis line no longer pays for the checks that this version adds
  for unusual lines, and a subprogram that is called again is not checked
  again. The results are the same. Counted in instructions over 14 programs,
  a run takes 1 to 12 % fewer than in 0.4.5.

### Fixed

- `$PI` is the constant 3.1415927 in every expression, as the list manual
  "System variables" gives it. It was an unknown variable: an error, or 0
  with `allow_undefined_variables`, so `FGREF[RA1]=360/(2*$PI)` divided by
  zero. The program cannot assign, declare, index or count with it
  (`parse_context`, for a `DEF` `reserved_name_used_as_variable`), and
  `variables`, `start["symbol_table"]` and the `names` of an
  `external_variables` provider cannot give it (`invalid_input`). It is not
  in the returned state.

- `TRUE` and `FALSE` are constants by the same rule. `TRUE=5` was accepted
  and changed `TRUE` for the rest of the run, and a subprogram could change
  it through a `VAR` parameter. The returned state still holds both, and
  `start` accepts them with their own values.

- Hexadecimal and binary constants (`R1='H7F'`, `R1='B10000001'`, manual
  3.15.6) are read wherever a number of an expression can stand, and as the
  constant of a `CASE` branch. They were refused with a message about missing
  spaces. A value above 2147483647 is refused (`value_out_of_range`), because
  the manual limits them to INT.

- A string from outside is text to every string function: `read` of an
  `external_variables` provider may return a `str` for the argument of
  `MATCH`, `INDEX`, `RINDEX`, `MINDEX`, `STRLEN`, `NUMBER`, `ISNUMBER`,
  `SUBSTR` and `SPRINT`, for an operand of `<<`, for a STRING parameter and in
  an assignment to a STRING variable, and not only in a comparison with a
  string. `MATCH($MN_RMR_ID_INFO[0], "R100")` failed with "must be real number,
  not str". The same holds for an array element given as text in `variables`
  or `start` (`{"$MN_RMR_ID_INFO[0]": "..."}`), which was accepted and then
  reported as undefined.

- An arithmetic fault stops the run on the line that computes it, as the
  control does with alarm 14051 (arithmetic error) and alarm 14096 (illegal
  type conversion) (#184). Before, `R3=100/R1` with `R1=0` stored `inf`, which then
  reached the output (`X=R3`), and `MOD` by zero gave `NaN`; only `DIV` by
  zero was refused. The rules hold on every execution path and in a
  subprogram:
  - `/`, `DIV` and `MOD` by zero, and a result of `+`, `-`, `*` or `/`
    outside the REAL range, are an error of the new kind `arithmetic_error`
    (`Division (/) by zero`). `DIV` by zero was a `parse_context` error with
    the context `integer division` and now has this kind too. A huge finite
    REAL stays a value.
  - A function call whose result is no finite number is the same error:
    `SQRT(-1)`, `LN(0)`, `ASIN(2)`, `ACOS(2)`, `EXP(1000)`.
  - An assignment to a variable declared `INT` (a `DEF INT` with or without
    an initialiser, an element of an INT array, `SET` and `REP`, an INT
    `PROC` parameter) stores the value rounded like `ROUND`, as the implicit
    type conversion of the control does (manual 4.1.1.16). Before, the
    variable kept the fraction. A value outside -2147483648 to 2147483647
    is a `value_out_of_range` error. So `NN=ROUND(100/R1)` with a divisor
    that is 0 or close to it fails on that line, and no longer gives a
    `FOR R2=1 TO NN` that runs to the loop limit.
  - The increment of a FOR counter is such an assignment, and `IC()` adds
    under the same rule as `+`.
  - A number written outside the REAL range (`1EX400`, as a literal or an
    axis word) is an `arithmetic_error` too, and so is `NUMBER("1EX400")`.
    `ISNUMBER("1EX400")` is FALSE.
  - A `VAR` parameter takes a variable of precisely its own type (alarm
    12330): `VAR INT` with a REAL variable or an R parameter, or `VAR REAL`
    with an INT variable, is an error of the call. The types are compared
    when the run knows the type of the argument: a `DEF`, a `PROC`
    parameter, or an R parameter, which is REAL. A variable known only by
    its value (from `start` or `variables`, a system variable, an
    undeclared name) is accepted.
  - The declared type of a variable belongs to its program level, like its
    value: a `DEF INT` in a subprogram does not type a variable of the same
    name in the caller.
- An M function that a subprogram replaces (`m_function_subprograms`)
  follows the rules of the control (Basic Functions 3.17.2.1, MD10716,
  alarm 14016):
  - Its block holds no second replaced M function, no subprogram call, no
    return and no program end. `M06 FOO` ran `FOO` and silently dropped the
    replacement of `M06`, `M06 M06` ran it twice, and `M06 M30` ran it after
    the end of the program. Such a block (`M06 FOO`, `FOO M06`, `M06 M07`
    with both replaced, `M06 M30`, `M30 M06`, `M06 M17`, `M06 M2`) is now a
    `parse_context` error. A call that only reaches the output
    (`M06 MSG("a")`, a cycle that is not supplied) is no subprogram call
    and runs as before.
  - Within a subprogram that a replacement started, and in what it calls,
    no M function is replaced. Before, only the M function of that
    subprogram itself was left alone, so with `{6: "TC", 7: "COOL"}` an
    `M07` inside `TC` ran `COOL`. It is now an ordinary M function there.
    A call of `COOL` by its name is an ordinary call: its M functions are
    replaced unless a replacement started a level above it.
  - The source map applies the rule to the text: no M function is replaced
    in a replacement subprogram that no other source names (a comment or a
    string counts), because only a replacement can reach it. In every other subprogram the text does not
    say whether a replacement started a level above it, so the map reads
    its M functions as replaced. There the map can show this diagnostic,
    or the one for an M function whose subprogram is not supplied, on a
    block that the run accepts when it comes from a replacement. The map
    does not miss an error of the run.
- A call with a repeat count and no axis word (`FOO P3`) is no motion block.
  Its count was taken for an axis value, so the block raised
  `feed_not_programmed` under `G1` without a feed, and it used up the
  once-per-axis `JERKLIM` warning (#168) before the first real motion. A
  block now moves when it holds a value for a channel axis.
- A program, subprogram or definition file that starts with a UTF-8 byte
  order mark (U+FEFF) is read as if the mark were absent (#141). It was
  refused with a parse error on line 1. Only one leading mark is skipped. A
  mark anywhere else outside a comment or a string is still refused, and the
  parse error now names it with its column, because the mark has zero width
  and the line shown looks valid.
- A definition file given as a path is read as UTF-8, like the program path,
  and so are the JSON files of the Python CLI's `--variables` and `--start`.
  They were read with the locale encoding, so the same file could read
  differently on Windows.
- A run whose interpreter thread fails now raises instead of returning an
  empty result (#170). An `axis_index_map` key that is not an axis made the
  thread panic, after which `nc_to_dataframe` returned an empty frame and
  `nc_to_batches` and `nc_to_rows` yielded nothing, with no exception. That
  key is now an `NcError` (kind `invalid_input`) naming the key and the
  axes, raised by the call itself, before the run starts. A panic in the
  thread raises a `RuntimeError` with the panic message from the `next()`
  that follows the rows already produced, and a thread that ends with neither
  a final state nor an error raises a `RuntimeError` as well. A panic on the
  decode thread of a large streamed program keeps its message.
- `axis_index_map` keys match axis names without regard to case, as axis
  names in a program do: `{"x": 1}` gives `FL[X]` and `FL[x]` the index 1.
  Before, a key was only found when the program wrote the axis exactly as
  the key. Two keys that name the same axis, such as `x` and `X`, are an
  `NcError` (kind `invalid_input`).
- Configured axis names (`axis_identifiers`, `extra_axes`) are not
  case-sensitive either (#170). Each is brought to its canonical upper-case
  name once, so `extra_axes=["elx"]` is the axis `ELX` in every role. Before,
  such an axis was an output column, but `TRANS ELX=2` failed with
  "Unexpected axis", `FL[elx]` failed with "Undefined variable 'ELX'" and an
  `axis_index_map` key for it was refused. What changes for a caller:
  - the `translation` dict of the final state is keyed `ELX`, no longer `elx`
    (`axes` and the output columns already were upper case);
  - error texts that list the axes show the canonical names;
  - an axis named again counts once, whatever its spelling: `extra_axes=["e"]`
    next to the default `E` is the one axis `E`, as before;
  - a name that a program could not write as an axis is an `NcError` (kind
    `invalid_input`) naming the value: it must be ASCII letters, digits and
    underscores and not start with a digit, so `""`, `" ELX"`, `"E 1"`,
    `"X-1"` and non-ASCII names are refused. Before, such a name was
    accepted and never matched. `axis_index_map` keys fold ASCII case only.
  Such a name is refused by the call itself, before the run starts.
- An exception raised while `nc_to_batches` or `nc_to_rows` converts a batch,
  a row or an external-variable access for Python ends the run. Before, a
  later `next()` could continue past the lost item or raise a second error
  that hid the first.
- The CLI's `--axis-index-map` refuses a malformed pair (`X:abc`, `X`,
  `:1`, or an axis given twice) with a usage error. Before, such a pair was
  dropped without a message.
- A `FOR` loop counts its passes against `iteration_limit` (#179), by the
  rule that `WHILE`, `LOOP` and `REPEAT` already follow: a loop entry that
  reaches `iteration_limit` passes raises `NcError` of kind `loop_limit`. A
  body that sets its counter back (`FOR R1=1 TO 2` / `R1=1` / `ENDFOR`) no
  longer runs without end. A `FOR` loop with `iteration_limit` passes or more
  ran before and now raises as well; raise the limit for such a program.
- A `loop_limit` error names its line (#179): `NcError.line` and `line_text`
  hold the line of the `FOR`, `WHILE`, `LOOP` or `REPEAT` statement, or of the
  backward jump. They were `None` before. The message names them: `Loop did
  not end after 10000 passes on line 1: FOR R1=1 TO 10000. Check its end
  condition (iteration_limit sets how many passes may run)`.

- A repeat count after a G keyword (`BSPLINE P=2`) is refused on every path.
  The fast path ran it as an assignment to `P`.

- A string literal ends on its line (#178). A string that continued on the
  next line ran when the whole program was parsed at once and was a parse
  error on the line-by-line path. It is now a parse error on the line that
  opens the string on both paths, and the source map shows the same error
  on that line.

## [v0.4.5] - 2026-12-08

### Added

- `comment_rows=False` on `nc_to_dataframe`, `nc_to_batches` and `nc_to_rows`
  (#151): a line that holds only a comment gives no row, as a blank line
  does, also inside loops and subprograms. Inserting or removing such a line
  then leaves the other rows as they were, apart from their line numbers.
  Variable and frame events, the start state of the first row and the
  `frame_*` values that landed on such a row move to the next row, as they
  do after a blank line. A comment after other content on its line stays on
  that line's row. The default is unchanged.

## [v0.4.4] - 2026-12-07

### Added

- `NcError.axis` holds the axis an `unexpected_axis` or `missing_axis_mapping`
  error is about (#143), so a caller that offers a fix need not parse the
  message. It is `None` for every other kind.
- `nc_to_batches(..., include_frame_events=True)` exposes `frame_events` once
  the iterator is exhausted (#144): one row per change of the frame, with
  `row_idx` (the output row the new frame first applies to), `line_no` (the
  line of the statement), `kind` (`TRANS`, `AROT`, ..., `work_offset`,
  `suppress`, `restore` or `start`) and the twelve `frame_*` values after the
  change. The last event with `row_idx <= k` holds the frame of row `k`, as
  the dense `include_frame` columns show it, so a caller that only needs the
  changes no longer pays for twelve columns per row.
- Undeclared names (#137). A program that assigns a value to a name nothing
  declares (`EXL=-300` for `ELX=-300`, or an axis that is not configured)
  used to get a new variable without notice, where the control raises alarm
  12550. `nc_to_batches(..., include_undeclared_names=True)` now exposes
  `undeclared_names` once the iterator is exhausted: one row per such name
  with the line and column of its first use, the subprogram it is in, and
  its counts of assignments, indexed assignments and reads.
  `allow_undeclared_assignments=False` on `nc_to_dataframe` and
  `nc_to_batches` ends the run with an `NcError` of kind `undeclared_name`
  that carries the same summary as `undeclared_names`. A name counts as
  declared when it is an axis, a variable from DEF, `definitions` or
  `variables`, an R parameter, a system variable or an NC address of the
  manual's address tables (`CTOL`, `OVR`, `FA`, ...). The default behaviour
  is unchanged.

### Fixed

- `G58`, `G59`, `G25` and `G26` no longer move the axes they name (#148).
  The interpreter read the axis values of such a block as a target position.
  `G58` and `G59` now replace the coarse and the fine translation of the
  named axes in the programmable frame (manual 3.12.2.3): `ATRANS` adds to
  the fine part, `G59` replaces it, `G58` replaces the rest, and an absolute
  frame instruction clears both. The final state reports the fine part as
  `fine_translation`, and `start` accepts it. Frame events report `G58` and
  `G59` as the `kind` of the change. `G25` and `G26` are accepted without
  effect, because working area and spindle speed limits are not modelled;
  their values are not stored, so `S` no longer lands in the `S` column. All
  four must start their block, and raise an error after another statement.
- The pole definitions `G110`, `G111` and `G112` no longer move the axes
  they name either. Polar coordinates are still not modelled: the block
  gives a warning, as `AP` and `RP` already do, and like the four words
  above it raises an error after another statement.

## [v0.4.3] - 2026-12-05

### Added

- `nc_to_dataframe` and `nc_to_batches` take a `work_offsets` table (#139)
  that maps G54 to G57 and G505 to G599 to a pose in G500, and then report
  X, Y, Z and the `frame_*` columns in G500. Selecting an offset holds the
  machine position, so partial-axis moves, `IC` increments, programmable
  frames and flattened arcs and helices follow the active offset. G53, G153,
  SUPA, G74 and G75 suppress the offset and the programmable frame for their
  block only. Selecting an offset the table does not define raises an error
  naming the block. A Boolean `xyz_in_g500` column marks the resolved rows.
  `nc_to_rows` and the command-line tools do not take the table.
- `dataframe_to_nc` writes a frame with `xyz_in_g500` as G500 and G90 moves,
  so the exported program reproduces the same positions. It refuses curved
  motions that were not flattened and any A, B or C column.

## [v0.4.2] - 2026-11-28

### Added

- Numeric literals accept the Siemens exponent notation `<mantissa>EX<exponent>`
  (#117), for example `X=-.1EX-3`, `R1=1.874EX8` and `8.2EX-3`, in every place
  a literal is accepted. A plain `E` exponent stays an error.
- `SCALE`/`ASCALE` and `MIRROR`/`AMIRROR` with arguments are interpreted for
  the geometry axes X, Y, Z (#134). They chain onto the programmable frame as
  machine XYZ = R * S * M * local XYZ + t, so an `ATRANS` after a scale is
  scaled and an `AMIRROR` of a mirrored axis switches the mirror off (the
  toggle behaviour of MD10612 = 0). The `rotation` in the final state and the
  `frame_r11` to `frame_r33` columns hold the rotation with the scale and
  mirror factors folded in. A circular arc is accepted under a frame that
  keeps it a circle with the same direction (its `I`/`J`/`K` and `CR` are
  scaled); an in-plane mirror or unequal in-plane factors under an arc raise
  an error, as does a rotation chained after unequal scale factors.
- `SCALE`/`ASCALE` also scale every other configured axis, such as an
  extruder axis `E` (#134; manual 3.12.2.6 scales all path, synchronized and
  positioning axes): machine = factor * local + t, `ASCALE` multiplies the
  factor, an `ATRANS` after it is scaled and an absolute frame instruction
  resets it. The factors are in the final state as `axis_scale`, which
  `start` accepts.
- `ROTS`/`AROTS`/`CROTS` with one solid angle, which is the same rotation as
  `ROT`/`AROT` about that axis (#134). Two solid angles still raise an error,
  because the manuals describe that form in two ways that give different
  rotations.
- `start['rotation']` accepts a rotation with scale and mirror factors, so a
  final state with an active `SCALE` or `MIRROR` can be resumed.

### Changed

- `TOFRAME`, `TOROT` (with their `X`/`Y`/`Z` variants) and `PAROT` raise an
  "unsupported statement" error (#134). They were accepted without effect
  before, so the blocks after them were read in the wrong frame without a
  warning. `TOROTOF` and `PAROTOF` are still accepted.

## [v0.4.1] - 2026-11-24

### Added

- `include_frame` on `nc_to_dataframe` and `nc_to_batches` (#130). When set,
  every row carries the programmable frame that is active on it: the rotation
  `R` as `frame_r11` to `frame_r33` (row by row) and the translation `t` as
  `frame_tx`, `frame_ty`, `frame_tz`, in machine XYZ = R * local XYZ + t. The
  values are written on the first row and on the first row after a change and
  forward-filled like the axis columns. The interpreter does not rotate
  programmed A/B/C values, so a consumer that needs the orientation in the
  basic system can apply `R` itself. The columns are absent by default.

### Fixed

- `BSPLINE` flattening accepts `PL=0` as a knot distance of zero, a repeated
  knot (#129). Before, any `PL=0` on a control-point block made the whole
  spline fall back to uniform knots with a warning, unless that block happened
  to repeat the previous position and was dropped, so the same `PL` values gave
  different knots depending on where the spline started. A `PL=0` on a block
  whose `PL` is not used (the first and last block of a cubic) no longer has an
  effect. Two cases still warn and use uniform knots, because they would split
  the curve and are not measured on a control: `PL=0` as often in succession as
  the spline degree, and `PL=0` on the first or last knot span. A negative `PL`
  warns as before.

## [v0.4.0] - 2026-11-23

### Changed

- **Breaking:** four G-group columns are renamed to the group numbers of the
  SINUMERIK G-group list (#120). `gg58_dyn_resp_path` is now
  `gg59_dyn_resp_path` (DYNNORM and the other DYN words, confirmed by
  `$P_GG[59]` on a controller), `gg59_area_limit` is now `gg60_area_limit`
  (WALCS0 to WALCS10), `gg53_tool_wear` is now `gg56_tool_wear` (TOWSTD and the
  other TOW words) and `gg56_frame_rot_tool` is now `gg53_frame_rot_tool`
  (TOROT, TOFRAME and their variants). The `nr` fields in `GGroups.g_groups`
  change with them. The old names are not kept as aliases.
- `BSPLINE` flattening honours the knot distance `PL` (#121). When every
  control-point block of the spline carries a `PL`, the curve is built on
  non-uniform knots with the mapping measured on a SINUMERIK ONE: for a
  cubic (`SD=3`) the knot spans take the `PL` of the second to the
  second-to-last block, for a quadratic (`SD=2`) the `PL` of the first to the
  second-to-last block. Only the ratios count, and a control point that
  repeats its predecessor is dropped together with its `PL`. Before, `PL`
  was ignored and such a program was flattened to a different curve than
  the control runs.
- A `BSPLINE` without `PL` keeps uniform knots and its output is unchanged.
  This case is an approximation of the control, whose knot rule without
  `PL` is not identified.
- A `PL` on only some of the blocks, a `PL` that is not positive, or a `PL`
  with a degree other than 2 or 3 is ignored with a warning, and the spline
  is flattened on uniform knots.

### Fixed

- `PRESETON(<axis>, <value>, ...)` and `PRESETONS` set the axis value (#122).
  The row of the call carries the new value, and later absolute and
  incremental values start from it: `G1 E=10` / `PRESETON(E,0)` / `G1 E=4`
  gives E 10, 0, 4, where the preset row kept 10 before. A preset before the
  first value of an axis defines its start, so `E=IC(...)` no longer warns
  about an unknown start and a flattened arc ramps the axis from the preset
  value. The value is a machine value: under `TRANS` the frame stays active.
  A preset of a name outside the configured axes warns and is not applied,
  and a preset of a geometry axis under an active rotation is an error.
  The preset row is not a movement: it needs no feed, and with flattening a
  pending spline ends at its programmed endpoint before the preset. The call
  must be alone in its block, apart from a block number and a comment.
- A flattened arc that carries an axis's first value as `IC(...)` ramps the
  axis from the start of 0 the interpreter already assumes, instead of holding
  the end value on every sample (#123). A consumer that takes differences saw
  the whole change on the first chord. An absolute first value is still held,
  because no start is known, and that warning is now printed once instead of
  twice for an axis that is both a default and an extra axis.
- `GFRAME[n]` has number n+1 in `GGroups.g_groups`, as in the manual. Before,
  `GFRAME[0]` and `GFRAME[1]` both had number 1.
- The G-command table gains the commands it lacked against the manual: `G646`
  (group 10), `CUT3DCP` (group 22), `COMPPATH` (group 30), `ORIANGLE`,
  `ORICURINV` and `ORIAXESFR` (group 51), and group 38 with `SPIF1` and `SPIF2`
  as the column `gg38_punch_fast_io`. `G646` was rejected as an unknown G code,
  and the keywords were recorded as subprogram calls.

## [v0.3.2] - 2026-11-13

### Fixed

- A local build on Windows no longer fails with "metadata version does not
  match". The build backend restored `Cargo.toml` and `Cargo.lock` with CRLF
  line endings, so the tree looked modified to the next build phase, which
  then stamped a different `.dirty` version. Both files now come back byte
  for byte, and a CRLF `Cargo.toml` is stamped too.
- Accept Siemens numeric literals with leading-dot decimals (`X.5`,
  `Z-.5`, `X=IC(.375)`) and explicit positive signs (`X+0.5`, `R1=+2`).
  Zero-padded G and M codes (`G01`, `G017`, `M03`, `M030`) now use their
  canonical spelling for interpretation and output, including frame and curve
  handling. `start.g_groups` accepts padded codes too.

## [v0.3.1] - 2026-11-11

### Changed

- The G-group columns reach Python as one-byte codes and become `pl.Enum`
  by a gather from each group's categories. Before, Rust sent an Arrow
  dictionary tagged with an undocumented polars metadata key, and polars
  looked up every row's string on import. On polars 1.40 a 7M-row program
  with eleven G-group columns takes 15% less CPU (3.92 s to 3.32 s); on
  polars 2.1 the time is unchanged. The output is identical, and the
  interpreter no longer depends on that key. Polars 2 does not cast
  integers to an Enum, so the gather works on both.

## [v0.3.0] - 2026-11-11

This release changes the API and the output. To upgrade:

- Replace `initial_state` with `definitions` (definition files),
  `variables` (values) and `start` (machine state); see the first entry
  under Changed.
- Program a feed before the first path motion, or pass it in `start` (key
  `"feed"`): a missing feed is now the `feed_not_programmed` error, as on
  the control (alarm 10860).
- The G-group columns are `pl.Enum`, and polars 1.32 or newer is required.
  `cast(pl.String)` restores the old dtype.
- New loud errors for constructs that used to be misread: two calls in one
  block, `G4` with axis words, `FGROUP`/`FGREF` on non-axes, reading
  `FGREF`, and others listed below.

### Added

- Subprogram execution (#48). `nc_to_dataframe` and `nc_to_batches` take
  `subprograms`, a mapping of subprogram name to source text. A call whose
  name is in the mapping runs that text; any other call stays a
  `non_returning_function_call` cell as before. Supported: a `PROC` header
  with by-value parameters (numbers and strings, with defaults), `VAR`
  parameters and `VAR` array parameters, local `DEF` variables (invisible to
  callees, gone on return), return on `M17` or `RET`, and nested calls up to
  16 levels. Rows produced inside a call keep the main-program line of the
  call in `line_no` and carry two new columns: `subprogram`, the call path
  (`OUTER/INNER`), and `subprogram_line`, the line inside that subprogram's
  text. The interpreter does not read files; the caller supplies the texts.
- `m_function_subprograms`, a mapping of M function number to subprogram
  name: the subprogram runs at the end of every block that programs that M
  function, as a control does for a tool-change cycle on `M6`. It does not
  apply inside the replacement subprogram itself.
- External variables. `external_variables` takes a provider object with
  `names`, `read(name, indices)` and `write(name, indices, value)`. Every
  read or write of a listed name (`$A_IN`, `$A_DBB`, `$AA_IM`, or any other
  variable name) goes to the provider and is not stored by the interpreter,
  so a program can branch and wait on machine state the interpreter does not
  model. Indices arrive as ints, or as the axis name where an axis is the
  index. With `nc_to_batches` the rows produced so far are yielded before the
  provider is asked, and the provider is called on the consuming thread, so
  a simulator can play those rows first. An exception raised by the provider
  ends the run and propagates unchanged.
- Rust API: `interpreter::nc_to_table_with` and
  `interpreter::nc_to_batch_stream_with` take a `subprogram::Extensions`
  value with the same extensions; the provider is the
  `subprogram::ExternalVariables` trait.
- `required_subprograms`: a call of a listed name that is not among
  `subprograms` is an error that names the call path, where it would
  otherwise stay an opaque cell.
- `stop_on_setal`: a `SETAL` call ends the run with an error that carries the
  call as written and the call path.
- String comparison with `==` and `<>` in conditions and expressions
  (`IF (KIND == "MILL")`). Other operators on strings, and a string compared
  with a number, are errors. A served external variable compared with a
  string is read from the provider as text (`read` returns a `str`).
- A frame value assigned to a served external variable
  (`$P_UIFR[7] = CTRANS(X, 10) : CROT(Z, 90)`) reaches the provider's `write`
  as `[("CTRANS", ("X", 10.0)), ("CROT", ("Z", 90.0))]`. Assigned to any
  other variable it is an error.
- Machine axis names (`AX1`) and frame components (`TR`, `FI`, `RT`, `SC`,
  `MI`) are passed to the provider as index names.
- `transformation` column: the last `TRAORI`, `TRANSMIT`, `TRACYL`, `TRAANG`,
  `TRACON` or `TRAFOOF` call as written, forward-filled like a modal G group.
  The call also stays in `non_returning_function_call`.
- Definition files parse: the `DEF` attributes for range, preprocessing stop,
  access rights, unit and limits (`DEF CHAN APW 4 REAL LLI 0 ULI 10 NAME`),
  the `CHAR` type, and attribute-only `REDEF` lines are accepted and not
  interpreted.
- Array assignment as a statement: `NAME[n] = SET(v, ...)` and
  `NAME[n] = REP(v[, count])` write consecutive elements starting at the
  indexed one, last index fastest. Before, only the `DEF` initializer form
  was interpreted and the statement form was an internal error.
- A subprogram whose `PROC` header has the `SAVE` attribute gives the caller
  back its modal G functions on return: each G group the subprogram changed
  gets the caller's value on the row after the body's rows. A group the
  program never set before the call cannot be restored and gives a warning.
- Loud errors for constructs the subprogram mechanism does not model: a
  `FOR` counter, a `PROC` parameter or a local `DEF` with the name of an
  external variable, a string assigned to an external variable, a `PROC` parameter with the name of an axis or
  address, `SET`/`REP` statements that write past the declared array, and
  two `subprograms` entries whose names differ only in case.
- Program repetitions: `L6 P2` and `L6 P=2` call `L6` twice (manual
  4.2.3.3). A supplied subprogram runs that many times, with its arguments
  passed once; without a supplied body the call keeps its name and the
  count goes to a new `call_repetitions` column. A count outside 1 to 9999
  is an error. Before, `L6 P2` was recorded as a call named `P2` and
  `L6 P=2` set a user variable `P` (part of #105).
- `PCALL NAME(...)` calls `NAME` (manual 4.2.3.8). A path before the name
  (`PCALL/_N_WKS_DIR/_N_X_WPD/NAME`) is not interpreted and gives a
  warning; the call goes to `NAME`. Before, `PCALL` was dropped silently.

- `FGROUP(<axes>)` and `FGREF[<axis>]=<radius>` are modal state (manual
  3.7.1). A forward-filled, dictionary-encoded `FGROUP` column holds the axes
  the path feed refers to, comma-separated as programmed; `FGROUP()` writes
  `""` for the machine-data default, which the interpreter does not know.
  Each programmed axis gets a forward-filled `FGREF[<axis>]` float column;
  null means the control default. Both columns appear only when the program
  uses them, after the axis columns. Before, `FGROUP` was stored as a
  subprogram call in `non_returning_function_call` and `FGREF[<axis>]` needed
  an `axis_index_map` entry and became the variable `FGREF[<index>]`; it now
  resolves by axis name and is no longer a variable. An argument that is not
  a configured channel axis (including N, F, S, D and T) is an
  `unexpected_axis` error. Reading `FGREF[<axis>]` is an
  `unsupported_statement` error, and so is a user array named `FGREF` (#107).

### Changed

- **Breaking:** `initial_state` is removed from `nc_to_dataframe`,
  `nc_to_batches`, `nc_to_rows`, the Rust interpreter functions and the CLIs
  (`-i/--initial_state`, `--initial-state`). It ran a string of NC text before
  the program and discarded its rows, which mixed three jobs. Three inputs
  replace it, applied in this order before the main program:
  - `definitions`: a list of definition files (GUD/MGUD/UGUD `.DEF`), each
    read on its own. A file may hold DEF and REDEF statements, assignments to
    variables and comments; the `%_N_..._DEF` header and `$PATH=` line are
    skipped. M17, M30 or M2 ends that file and reading goes on with the next,
    so several files no longer need their end codes stripped. `CHANDATA(1)`
    is accepted and ignored; another channel number is an error. `TRAFOOF`
    on a block of its own sets the start transformation to off, in the first
    row and the returned state, unless `start["transformation"]` gives
    another, so a restore program (CHANDATA(1), TRAFOOF, SET array
    assignments, M30) reads unchanged. The program stops M0 and M1 are
    ignored. A subprogram call stays an error naming the call. Assigning
    to a name the files have not declared is an error, unless it is an R
    parameter or `allow_undefined_variables` is set. Motion, G codes or
    anything else is an error naming the file (`NcError.definition_file`,
    its index in the list) and the line within it. Migration: pass the DEF
    files as a list instead of concatenating them into `initial_state`.
  - `variables`: a dict of values (`float`, `int`, `bool`, `str`) written
    straight into the variable tables and checked against the declared type
    (2.5 into an INT, or a string into a REAL or an R parameter, is an
    error). Names must be
    defined unless they are R parameters, system variables or
    `allow_undefined_variables` is set. Migration: replace generated
    `NAME=VALUE` lines with `variables={"NAME": value}`; strings now work.
  - `start`: the machine state at program start, in the shape of the
    returned state dict (`axes`, `translation`, `rotation`, `symbol_table`,
    `string_table`, plus the new `g_groups`, `feed`, `tool`,
    `transformation`, `fgroup` and `fgref`), so a returned state can be
    passed back. `fgroup` is the FGROUP column value and `fgref` maps a
    channel axis to its FGREF reference radius. Modal G groups
    are checked against the G group table, and they, `feed`, `tool` (the `T`
    column), `transformation`, `fgroup` and `fgref` fill the first output row, so those columns
    no longer start as null. Axis positions and the frame only seed the internal state.
    A name in both `variables` and `start` is an error. Migration: replace
    axis words and frame instructions in `initial_state` with
    `start={"axes": {...}, "translation": {...}}`, and modal G codes and F
    with `start={"g_groups": {...}, "feed": ...}`.
  The returned state gains `g_groups` (modal G group column to code, as of
  the last row), `feed`, `tool`, `transformation`, `fgroup` and `fgref`. The CLIs take `--definitions FILE` (repeatable),
  `--variables FILE.json` and `--start FILE.json`. The Rust functions take
  `Option<&start::StartInputs>` where they took `Option<&str>`.

- **Breaking:** a block that traverses a path (G1, G2, G3, CIP, splines and
  the other path motions) while no feed is programmed is an error
  (`NcError.kind == "feed_not_programmed"`), as alarm 10860 is on the
  control. G0, the G4 dwell, G74/G75 and the thread commands need no F;
  G63 tapping does. A change of feed unit deletes F and FZ (Axes and
  spindles manual 7.2.1, 7.2.2): inverse time (G93), traversing time
  (G931), per minute (G94, G961, G971, G942) and per revolution (G95, G96,
  G97, G952, G973); G962 and G972 keep the unit that was active. A change
  within one unit (G95 to G96) keeps F. When the previous feed type is
  unknown (never programmed, not in `start["g_groups"]`) nothing is
  deleted. A feed seeded from `start` is start state, not an F of the first
  block, so a feed type change there deletes it too. `FZ=` (feed per tooth)
  counts as a feed under a revolutional feed type and `FB=` (non-modal feed,
  7.4.10) for its own block; both are now output columns (`FZ`
  forward-filled, `FB` not), where they used to become variables. G4 with
  axis words in the same block is an error (G4 stands alone, manual
  3.14.7). G93 recommends but does not
  require F in every block, so that is not checked. The control's default
  feed SD42110 `$SC_DEFAULT_FEED` (0 unless set) is evaluated at program
  start: pass it as `start["feed"]`. The check is off when F is not a
  configured axis. FGROUP only selects the axes F refers to, so a block
  moving only synchronized or rotary axes needs F the same way, and FGROUP
  and FGREF neither move nor delete F. Tree walker, VM and line fast path
  raise the same error.
  Migration: program F before the first path motion or pass
  `start={"feed": ...}`. The examples `simple`, `trans_ic`, `r_param`,
  `axis_index_assignment`, `multiple_m_codes` and `function_calls` gained
  `F1000` on their first path motion, and their expected CSVs gained the
  `F` column (no other column changed).

- **Breaking:** every G-group column (`gg01_motion`, `gg02_wait`, ...) in the
  output of `nc_to_batches`, `nc_to_dataframe` and `sanitize_dataframe` is
  now a `pl.Enum` instead of `String`. Its categories are that group's
  commands in manual order, the same in every batch and every run, so batches
  and runs concatenate without a cast and a value outside the group cannot
  occur. Rust hands the codes over as an Arrow dictionary that polars imports
  as `Enum` directly, with no cast. The new `G_GROUP_DTYPES` maps each G-group column name to its
  `pl.Enum`, for matching schemas and empty frames. `T`, `comment`,
  `non_returning_function_call` and other free-text columns stay `String`,
  and `nc_to_rows` still yields `str`. On a 1M-row program the G-group cells
  take 1 byte each instead of a 16-byte string view, and filtering or
  grouping on them is about 1.4 to 2 times faster, at unchanged
  interpretation time. Consequences
  for code that reads these columns:
  - `.str` methods raise `InvalidOperationError`, and joining against a
    `String` column raises `SchemaError`.
  - `fill_null("")` silently leaves the nulls in place, because `""` is not a
    category.
  - `is_in` with a value outside the group raises; `==` with such a literal
    returns no matches.
  - Sorting follows manual order (`G0`, `G1`, `G2`, ...), not alphabetical
    order.
  - A strict `pl.concat` with frames from an older version, or
    `assert_frame_equal` against `String` frames, fails on the dtype.
  - Migration: `df.with_columns(pl.col(c).cast(pl.String) for c in
    G_GROUP_DTYPES if c in df.columns)` restores the old dtype.

- **Breaking:** the minimum polars version is now 1.32 (was 1.9). The Enum
  handoff relies on the Arrow field metadata polars reads from 1.32 on.

- A program that calls `TRAORI`, `TRANSMIT`, `TRACYL`, `TRAANG`, `TRACON` or
  `TRAFOOF` gets the new `transformation` column, also when it uses none of
  the new arguments.
- Two subprogram calls in one block (`FOO BAR`) are an error. Before, the
  second silently replaced the first. Keyword G commands such as `SOFT`
  next to a call are unaffected. A repeat count before the name (`P3 FOO`,
  `P=3 FOO`) is an error as well (part of #105).
- `PROC`, `EXTERN` and `RET` are reserved words and no longer read as
  subprogram calls. A `PROC` header and an `EXTERN` declaration produce no
  output; `RET` ends the program at the top level like `M17`. Before,
  `PROC FOO SAVE` was recorded as a call named `SAVE` and `RET` as a call
  while interpretation continued (part of #105). A main program whose `PROC`
  header declares parameters is an error.
- A program without control structures keeps the line fast path when an
  extension is used. Only its lines with a call, an M function mapped to a
  subprogram, or a word that names a served variable go through the
  grammar, which dispatches them. Before, any extension sent the whole
  program through the grammar path, about seven times slower per line.
- `DEF REAL A[n]` declares the elements `A[0]` to `A[n-1]`. Before, it also
  created `A[n]`, so an out-of-range access went unnoticed.
- `REDEF` and `PCALL` are reserved words.
- A supplied subprogram is checked and parsed on its first call, and later
  calls in the same run reuse the parse tree. Before, every call parsed the
  text again, which was about two thirds of the time of a call of a 20-line
  body. Adds the `self_cell` dependency, which holds the tree next to the
  text it borrows from.
- `nc_to_dataframe` with `external_variables` no longer sends the rows
  produced so far as a separate batch before each provider call, since its
  caller reads no row before the run ends. A program that reads the provider
  on every motion row built one batch per row. `nc_to_batches` and the Rust
  API keep handing the rows over first; Rust callers can opt out with
  `Extensions::defer_rows`.

## [v0.2.10] - 2026-11-10

### Changed

- `nc_to_batches` and `nc_to_dataframe` do less work per output row. The
  G-group columns are held as per-batch dictionary codes and written straight
  to the Arrow string array, instead of one `String` per row per column that
  the consumer thread then freed; the batch builder finds a cell's column
  without hashing its name; the streaming driver reuses its decode buffers.
  Python output is unchanged (same columns, `String` dtype, values and
  `variable_events`). With `flatten_tolerance`, line numbers and variables on,
  a 7.2M-row, 442 MiB linear program takes 3.3 s instead of 8.3 s and a
  22M-row, 1.1 GB program 10.5 s instead of 24 s, at the same peak memory
  (#89).

- `flatten_tolerance` costs almost nothing on rows that are not curves: the
  flattener tracked positions with an allocation and a lookup per configured
  axis for every row, about 2 s on the 7.2M-row program above, now about
  0.15 s. B-spline flattening reuses one working buffer per curve; a
  5.4M-row, 380 MB spline program takes 8 s instead of 16 s (#89).

- Rust API: `Column` has a new `Dict(DictColumn)` variant, used for the
  G-group columns (`values` plus one `u32` code per row,
  `DictColumn::NULL` for a null cell). Code that matches `Column`
  exhaustively needs one more arm; `DictColumn::iter` yields the cells as
  `Option<&str>` (#89).

### Fixed

- A numeric tool selection (`T2`, `T=3`, `T=R1`) now reaches the output table.
  It is written to the same string `T` column as `T="name"`, as the number's
  text (`"2"`), on the row of the block that programs it. Before, only named
  tools appeared and a numeric one was dropped without a warning. The value is
  still stored as the variable `T` in the final state, as before (#101).

## [v0.2.9] - 2026-11-01

### Changed

- `nc_to_batches` and `nc_to_rows` borrow the Python str's UTF-8 buffer for
  the run instead of copying it twice (once into a Rust `String`, once more
  for error messages). On a 5M-line, 322 MB program the peak footprint of
  `nc_to_batches` drops from 1.28 to 0.72 GiB. The Rust entry points
  (`nc_to_table`, `nc_to_row_stream`, `nc_to_batch_stream*`) take
  `impl Into<SourceText>`: a `&str` still works and is copied once, an owned
  `String` or `Arc<str>` is shared without a copy (#89).

- Every jump-free program now runs on the streaming line driver, not only
  those of 64 MiB or more, and the streaming driver decodes ahead on a second
  thread instead of decoding inline. On a 1M-line, 63 MB program
  `nc_to_batches` peaks at 0.21 GiB instead of 0.60 GiB and takes 1.02 s
  instead of 1.24 s; at 5M lines it takes 5.1 s instead of 6.3 s. Programs
  with jumps keep the indexed driver; `NC_STREAM_MIN_BYTES` still sets a size
  threshold (#89).

- Less work per output row on the interpreter thread: the batch builder moves
  string cells out of the rows it recycles instead of cloning them, and the
  per-row column set and the flattener's position maps hash with FxHash. At
  5M lines `nc_to_batches` takes 4.4 s instead of 5.2 s (#89).

## [v0.2.8] - 2026-10-15

### Added

- `MATCH` and `MINDEX` string search functions (manual 4.1.4.6), next to
  `INDEX`/`RINDEX`: `MATCH` returns the 0-based position of a substring,
  `MINDEX` that of the first character found in a character list; both return
  `-1` when nothing matches (#64).

- The `<<` operator is accepted in function-argument position, including the
  prefix form with no left operand, which is the implicit conversion to STRING
  (manual 4.1.4.1). Real programs write `MATCH(<machine data>, <<NAME)` in an
  IF condition; that line used to be a parse error (#64).

- Programmable frame rotations `ROT` and `AROT`, with `X.. Y.. Z..` angles or
  the planar form `RPL=`, on top of the existing `TRANS`/`ATRANS` offsets
  (#68). The geometry axes X, Y, Z are output as machine coordinates under a
  rotation matrix plus translation (machine = R * local + t); every other axis
  keeps its plain offset, so programmed A/B/C orientations are never rotated.
  The semantics follow the Sinumerik frame chapters (NC programming manual
  3.12.2.1 and 3.12.2.4, Basic Functions manual 4.5.2.3 and 4.5.2.4): `ROT`
  and `TRANS` are both absolute and each deletes the whole programmable frame,
  so a `TRANS` after `AROT` drops the rotation and a `ROT` after `TRANS` drops
  the offset; `AROT` chains onto the current frame; several angles in one
  block are RPY angles executed Z, then Y', then X'' (MD10600
  FRAME_ANGLE_INPUT_MODE = 1, the default; the Euler ZX'Z'' mode is out of
  scope); `RPL` turns about the normal of the active G17/G18/G19 plane;
  `ATRANS` after a rotation offsets in the rotated system. `IC()` increments
  stay in local coordinates. G2/G3 arcs (I/J/K and CR forms, TURN) are
  supported while the rotation keeps the arc plane equal to the machine plane
  (RPL, or a rotation about the plane normal): the centre offsets are rotated
  with the frame and the flattener works unchanged. An arc under a rotation
  that tilts the plane, `RPL=` mixed with axis angles, angles on non-geometry
  axes, and the still unmodeled `ROTS`/`AROTS`/`CROTS`, `SCALE`/`ASCALE` and
  `MIRROR`/`AMIRROR` all raise with line context. The final state dict gains a
  `rotation` entry (row-major 3x3 list); `translation` keeps its meaning. The
  fast path and the streaming/batch APIs mirror the whole-file interpreter.

### Changed

- Jump-free programs of 64 MiB or more on the fast path no longer keep every
  decoded line in memory. A parallel preflight scan validates the whole
  program first (a parse error anywhere, also after `M30`, is still reported
  before any row is emitted), then execution decodes and parses one line at a
  time, so parse storage is bounded by the longest line instead of the program
  length. Peak RSS of `nc_to_batches` on a 1.28M-line (112 MB) field program
  drops from about 1.3 GiB to 0.4 GiB, and on a 22M-line (1.1 GB) one from
  5.4 GiB to 2.4 GiB; the second decode costs up to about 20 percent of
  interpretation time. Below 64 MiB the indexed path stays: its retained state
  is at most about 0.7 GiB there, and the second decode would cost the most
  relative time. `NC_STREAM_MIN_BYTES` sets the threshold in bytes (0 streams
  every jump-free program). Programs with a jump keep the indexed path at any
  size (#73).

- The fast path builds its jump-target index (one `N:` key per block number,
  one `LABEL:` key per label) only when a grammar-bound line mentions GOTO.
  Trivial lines can never carry a jump, so a program without one skips the
  allocation entirely; a GOTO inside a comment merely builds an unused index.
  About 40 % less time on a 400k-line straight-line program (#73).

- A frame instruction no longer moves the interpreted position. `TRANS`,
  `ATRANS`, `ROT` and `AROT` hold the machine position of every positioned
  axis and re-derive its local (workpiece) coordinate under the new frame, as
  a control does when a frame becomes active (Basic Functions manual 4.5.11:
  `$AA_IM` is the machine setpoint, `$AA_IW` the workpiece one). So a block
  after the frame change that programs only some axes moves the others only
  through the rotation, `$AA_IM` agrees with the output rows, `$AA_IW` reports
  the re-derived value, and an `IC()` increment after a `TRANS` moves from the
  current position (NC programming manual 3.1.1.5) instead of jumping by the
  offset; `examples/trans2.csv` changes accordingly. A geometry axis that a
  rotation couples to a positioned axis before any block positioned it is
  taken at machine 0 (with a warning) from then on, so it can be read with
  `$AA_IM` and appears in the rows.

- `scripts/compare_benchmarks.py` refuses to compare reports recorded on
  different inputs or, when both were recorded with `--verify-digest`, with
  differing row counts or output/state digests in any matched case (#76).

- A control-structure keyword must stand alone in its block (#84). The
  grammar accepted statements on the same line and ran them as part of the
  body: `WHILE R1<3 X1` (likewise after `LOOP`, `REPEAT`, `FOR ... TO ...` and
  `ELSE`) ran `X1` as the first body block of every pass, and a mid-line
  `X1 ELSE X2` ended the true branch. The NC programming manual (4.1.7) shows
  every structure keyword in a block of its own and does not say a control
  accepts more, so these forms are now parse errors that name the text to
  move. A comment after the keyword and a block number before it are still
  allowed. A closer after other content (`X1 ENDIF`) is reported at the closer
  instead of as "IF is never closed". A jump label on a structure line
  (`LB: WHILE R1<3`, `LB: ENDIF`) is rejected too, as a real control does with
  alarm 12630; a conditional jump (`LB: IF R1<3 GOTOB LB`) is no structure and
  keeps its label.

### Fixed

- Flattened `BSPLINE` samples now carry the line number of the control-point
  block they belong to, instead of all carrying the last control point's line.
  `ASPLINE`/`CSPLINE` and G2/G3 already attributed their samples per segment,
  so a simulator that highlights the executing line from `line_no` stuck on
  one line for a B-spline and walked through the control-point lines for
  every other curve. The curve is now split at the Greville abscissae of the
  clamped knot vector: a sample belongs to the first control point whose
  Greville abscissa is at or beyond the sample's parameter, the last control
  point taking the remainder. Between its Greville abscissae a control point
  is the one with the most influence on the curve, and for degree 1 the rule
  reduces to the polyline segment ending at each programmed point. The
  sampled geometry is unchanged (same coordinates, order and count), only the
  `line_no` distribution changes: the auxiliary cells of a control-point
  block (feed, M codes, comments) now ride on its first sample, and a block
  that owns samples no longer emits an aux-only placeholder row. Only the
  curve end stays a programmed position; every other sample keeps
  `flattened = 1`. The checked-in `examples/flattening/flatten_demo_flattened.csv`
  is regenerated accordingly (#62).

- Two statements glued onto one line with no separator (`... = SET(...)DEF INT
  ...`, a copy-paste defect seen in a real program) are still rejected, but
  the error now names the trailing text and points at the column where the
  second statement starts, instead of "expected the end of the program". The
  INDEX-based single-character write from the same report has worked since
  v0.2.6 and is now pinned by a test (#58).

- Reading an array element or indexed system variable that was never assigned
  reported "Invalid array index ... used as an array index"; the message now
  says the element is undefined and how to supply it. It still names the
  variable and the line, so an unknown string-typed machine data in a string
  argument is a loud error rather than a silent empty string (#64).

- A quoted string passed to a numeric function (`SIN("abc")`) was silently
  dropped from the argument list and surfaced as an arity error; it is now a
  type error naming the string.

- Nested function calls parse in linear time: each function argument, and
  each assignment right-hand side, is parsed once instead of once per grammar
  alternative, so a deeply nested `SIN(SIN(...))` is instant (#78).

- The line fast path no longer declines whole programs because a few hundred
  grammar-bound lines (procedure calls such as `SUPPORT_PIN_TRIGGER(2.5)`,
  `MATERIAL_UPDATE`, `R1=R1+1`, `STOPRE`) are spread through a large file
  (#69). Grammar-bound lines used to be parsed one at a time, each padded with
  one newline per preceding line so that pest reported whole-file positions;
  the padding cost O(line index) bytes per line, and a budget guard sent any
  program over it to the whole-file parse. The grammar-bound lines are now
  parsed in one pest run over a sparse copy of the program (only those lines
  keep their text, every other line is empty), which gives the same whole-file
  positions at O(input) bytes. The budget guard, the padded buffers and the
  grammar-line ratio guard are gone: a program that is entirely grammar-bound
  now costs the same as the whole-file parse (measured equal at 100k and 400k
  lines), so every structure-free program takes the line path and the
  whole-file parse is only used for programs with IF/WHILE/FOR/LOOP/REPEAT
  blocks. On a 112 MB, 1.28M-line CAM
  program with about 12,000 such lines the Python batch API went from 24.3 s
  and 3.0 GiB peak RSS (whole-file parse) to 2.2 s and 1.3 GiB.

- The line fast path no longer gives three line shapes a different meaning
  than the grammar does (#83). `N10X5` (a block number glued to the next word)
  was read as block 10 plus `X5`, where the grammar reads one call named
  `N10X5` and warns about the glued word; `TRANS=5` (a frame keyword before
  `=`) was stored as a variable, where the grammar rejects the line; and
  `X=5 AND Y1` (likewise `OR`, `XOR`, `B_AND`, `B_OR`, `B_XOR` after a
  constant) became `X=5`, a call `AND` and `Y1`, where the grammar evaluates
  `5 AND Y1`. The decoder now hands these lines to the grammar, so the result
  no longer depends on which path a program takes. A seeded random-line test
  compares every line the decoder claims against the grammar.

## [v0.2.7] - 2026-09-08

### Changed

- Local and editable builds now derive their version from `git describe`
  instead of reporting the `0.0.0.dev0` placeholder: an editable checkout three
  commits past `v0.2.6` reports `0.2.6.dev3+<sha>`. A small in-tree PEP 517
  backend (`build_backend/nc_build_backend.py`) stamps the version onto the
  `Cargo.toml` placeholder and hands off to maturin; the release CI, which
  already writes the tag version into `Cargo.toml`, is untouched. Downstream
  consumers installing this package editable now get a real version to pin
  against and a signal that they are running a local edit (#65).
- `nc-gcode-interpreter --version` now reports the actual build version. It was
  a hard-coded `1.0` string literal that had never matched any release; a
  `build.rs` now derives the same `git describe` version for plain `cargo`
  builds (which don't go through the PEP 517 shim) and the CLI reads it, so a
  dev build prints e.g. `0.2.6-dev.1+ge5f2306` and a release build prints the
  tag.
- Ruff's implicit default rule set widened in 0.16 and turned the lint job red
  on 64 findings in untouched code. Pin the rule selection in `pyproject.toml`
  and the ruff version in CI, so a linter upgrade adds rules only when asked,
  and fix the findings. Mostly mechanical (`X | None`, `list`/`dict` builtins,
  import sorting, explicit `zip(strict=)`). The rule set carries no `ignore`
  list: the one rule that would have needed an exception, `FLY002`, is instead
  satisfied by an `nc_lines(*blocks)` test helper, which keeps the NC test
  programs one block per line with their explanatory comments intact.

## [v0.2.6] - 2026-07-09

### Added

- String operations (manual 4.1.4), so real CAM programs that build a
  timestamped protocol-file name now parse and run end to end:
  - Single-character writes into a STRING variable, `STRING[<index>] = "<char>"`
    (manual 4.1.4.8), 0-based; only user-defined variables, never system
    variables. The right-hand side must be exactly one character and the index
    in range, both enforced loudly.
  - The `<<` concatenation operator, joining quoted strings, STRING variables,
    string functions and numbers (INT in plain form, REAL with up to 10 decimals
    and trailing zeros trimmed, per manual 4.1.4.1).
  - String functions: `SPRINT` (printf-style: `%d %f %s %x %b %c` with field
    width and precision; unsupported conversions error loudly), `SUBSTR`,
    `INDEX`, `RINDEX`, `NUMBER`, `STRLEN`, `ISNUMBER`. All string indices are
    0-based; the search family returns `-1` when not found; `NUMBER` on a
    non-numeric string is a hard error.

### Fixed

- A quoted string that is only whitespace (e.g. `" "`) no longer loses its
  content: the implicit `WHITESPACE` rule used to eat it, so `INDEX(x, " ")`
  found nothing — exactly the space that date-formatting code searches for.
  Quoted-string bodies are now taken verbatim (leading/trailing spaces too).
- Declaring a variable whose name collides with a reserved axis letter *with*
  an initializer (e.g. `DEF STRING[13] S = "..."`) now reports the name
  collision ("conflicts with an axis name") instead of a confusing downstream
  "cannot assign a string" error.

## [v0.2.5] - 2026-07-08

### Changed

- Interpreter throughput on the DataFrame/batch path: the per-output-row `Row`
  allocations are now recycled instead of freed. Profiling the 1.1 GB → DataFrame
  conversion showed ~50% of CPU in the system allocator, dominated by allocating
  and freeing each of the 22M rows' cell buffers. After a batch is built its rows
  are cleared (capacity retained) into a pool and handed back to the interpreter
  to refill, bounding live row allocations to ~2× the batch size instead of the
  whole-file row count. Output is byte-identical; the streaming (`nc_to_rows`)
  and in-memory collect paths are unchanged. ~10% off end-to-end on the large
  real-world program (#61).

## [v0.2.4] - 2026-07-08

### Changed

- Interpreter throughput: the hot, closed-vocabulary lookup maps (`axes`,
  `translation`, `output_keys`, and the table builder's per-cell/forward-fill
  maps) now use the non-cryptographic FxHash hasher, and `State::update_axis`
  overwrites in place instead of re-allocating the key on repeat writes. ~17%
  off the collect (dataframe) path on the large real-world benchmark, with no
  behavior change. `symbol_table` deliberately stays on the default SipHash
  hasher: its keys are user-controlled variable names, so it keeps its
  hash-flooding resistance (#60).

### Added

- Experimental execution-cursor interpreter (opt-in via `NC_VM=1`): the
  recursive control-flow walk is reified into an explicit frame stack, enabling
  in-memory checkpoint/resume. Off by default; the standard path is unchanged.
  Groundwork for resumable/streaming interpretation (#47, #59).

## [v0.2.3] - 2026-07-07

### Added

- `NcError.kind`: a stable, machine-readable string discriminating the error
  class (e.g. `"unexpected_axis"`, `"undefined_variable"`, `"unknown_g_command"`,
  `"parse_context"`), so a consumer can branch on the kind of error without
  string-matching the formatted message. Present on every `NcError` alongside
  the existing `line` / `column` / `context` / `line_text` location attributes
  (#56).

### Fixed

- Validation/semantic errors now carry their source location. `Unexpected axis`,
  and the "axis/reserved name used as a variable" definition errors, previously
  raised an `NcError` with `line` / `column` / `context` / `line_text` all
  `None`; they now anchor to the offending line (and expose its text), so an
  editor can mark the exact spot - matching what syntactic parse errors already
  did (#56).

## [v0.2.2] - 2026-07-07

### Added

- Variable-change events on the batch path: `nc_to_batches(...,
  include_variables=True)` exposes, once exhausted, a sparse `variable_events`
  DataFrame (`row_idx` / `name_id` / `value`) plus a `variable_names` list -
  the batch-path twin of the per-row `variables` dict `nc_to_rows` already
  yields. `row_idx` is the output-row index a change is seen at (a change on a
  variable-only block is attributed to the next output row), so replaying the
  events reconstructs the symbol table at any row. Off by default (no cost).
- `string_table` in the interpreter state dict: `DEF STRING` variables now
  round-trip into `.state` / the `nc_to_dataframe` state tuple as
  `state["string_table"]` (`dict[str, str]`), alongside the existing `axes` /
  `symbol_table` / `translation` numeric tables (previously omitted).

## [v0.2.1] - 2026-07-07

### Added

- Optional `line_no` output column on the batch/dataframe path, enabled with
  `include_line_numbers=True` on `nc_to_dataframe` / `nc_to_batches` (default
  `False`, so the output schema is unchanged unless you ask for it). When
  enabled it prepends a leading `Int64` column giving the 1-based source line
  each output row came from - previously only the streaming `nc_to_rows`
  exposed it. Loops repeat the value and jumps make it non-monotonic, matching
  `nc_to_rows` row-for-row; flatten-generated samples keep the originating
  block's line number; `dataframe_to_nc` ignores it (source provenance, not an
  emittable word). Concatenating batches reconstructs the same per-row
  `line_no` as the whole-file dataframe (#45)
- Structured error locations: parse/interpret failures now raise
  `nc_gcode_interpreter.NcError` (a `ValueError` subclass, so existing
  `except ValueError` keeps working) carrying the position as data - `.line`,
  `.column` (syntax errors), `.context`, and `.line_text` attributes (each an
  int / str or `None`) - so a caller (e.g. an editor) can locate the offending
  token without regex-parsing the message. `str(err)` is unchanged

### Fixed

- Arithmetic-function arity: added a regression test pinning that every
  `SIN`/`COS`/`ATAN2`/`BOUND`/... call already validates its argument count
  (`check_args`) before indexing `args[..]`, returning
  `ParsingError::InvalidFunctionArity` instead of panicking on a wrong-arity
  call (#16).

### Documented

- Pinned iterator-drop -> `ParsingError::StreamClosed` as the supported
  cancel contract for `nc_to_rows`/`nc_to_batches` (README, docstrings) and
  noted the release-profile `strip`/`lto` tradeoff in `Development.md` (#49).

## [v0.2.0] - 2026-07-07

### Added

- `dwell` output column: F/S on a `G4` block is the dwell time (seconds /
  spindle revolutions), a per-block parameter - it now lands in its own
  never-forward-filled `dwell` column instead of polluting the modal F/S
  columns (previously `G4 F0.01` set the feed to 0.01 mm/min for every
  following block until the next real F word)
- Loud warnings for known-but-uninterpreted constructs (never silently
  butcher a statement): assignments to `AR`/`AP`/`RP` (opening-angle and
  polar arc forms) warn once per run that the motion will be wrong; `G91`
  warns once that incremental dimensioning is not applied; the flattener
  warns per word for CIP/CT/POLY/thread/involute pass-through
- `TURN` output column (block address, never forward-filled): additional
  full helix turns on G2/G3 blocks; previously swallowed as a user variable
- Curve flattening: `flatten_tolerance` on `nc_to_dataframe` / `nc_to_rows` /
  `nc_to_batches` (CLI: `--flatten-tolerance`) converts G2/G3 arcs (I/J/K and
  CR= forms, all planes, helical, full circles) and ASPLINE/BSPLINE/CSPLINE
  splines (PW weights, SD degree) into runs of G1 rows within a single
  max-deviation tolerance of the true curve; interpolation addresses are
  consumed, source line numbers and auxiliary cells preserved; generated
  samples carry a `flattened = 1` marker column so the original programmed
  points remain distinguishable
- Optional `viz` extra (threejs-viewer >= 0.0.41):
  `nc_gcode_interpreter.viz.view_toolpath(df)` shows a toolpath in
  threejs-viewer as an animated bead tube (feed-rate float64 time base,
  programmed vs flattened point coloring), and the `nc-view` console command
  interprets + flattens + animates an .mpf in one step, with a nozzle
  marker riding the path tip, camera follow/look-at tracking, and travel
  moves drawn natively as a thin line in lockstep with the bead

- Program jumps and branches: `GOTOF`/`GOTOB`/`GOTO`/`GOTOC`/`GOTOS` and
  `CASE ... OF ... DEFAULT`, with per-scope label/block-number resolution,
  jumps out of IF bodies and loops, and alarm-14080 semantics for an
  unresolved target (`GOTOC` warns and continues) (#29)
- Streaming API `nc_to_rows(program)`: yields `(line_no, row)` lazily while
  the interpreter runs on a background thread — batch-identical typing and
  forward-fill, constant memory, early abort by dropping the iterator,
  errors raised at the offending row, final state on the exhausted
  iterator (#35)
- `nc_to_rows(..., include_variables=True)` yields `(line_no, row,
  variables)` with per-block variable-assignment deltas, exposing
  variable-only blocks that the batch DataFrame prunes (#35)
- Spline programming: `PW`/`SD`/`PL` block addresses become output columns
  (not forward-filled, no `TRANS` offset) instead of being silently
  swallowed (#18)
- G2/G3 arc interpolation parameters `I`/`J`/`K`/`CR` become per-block output
  columns (not forward-filled, no `TRANS` offset) instead of being silently
  dropped — arcs previously came out as straight-line endpoints (#37)
- `nc_to_batches(program, batch_size=...)`: interpret a program into a
  stream of columnar polars DataFrames built on a worker thread and handed
  over via the Arrow C data interface — bounded memory for programs too
  large to fit in one DataFrame (#37)
- Parsing: leading-underscore identifiers (`_WITH_M0`), assignment to
  `$AC_*` system variables (`$AC_TIMER[1] = 0`), and the `NOT` logical
  operator (#37)
- `DEF STRING[n]` string-variable declarations and quoted-string
  assignments; strings stay out of the numeric pipeline (a string in an
  expression, or a type mismatch, is a hard error, never a silent 0.0).
  String *processing* (`SPRINT`/`INDEX`/`<<`) remains out of scope and
  fails loudly (#40)
- Logic, comparison and bit operators in expressions (`AND`/`OR`/`XOR`,
  `B_AND`/`B_OR`/`B_XOR`, `==`/`<>`/`<`/`>`/`<=`/`>=`) at the manual's
  priorities, so conditions like `IF (A == 1 AND B == 1)` work and
  comparison results are assignable (`R11 = R10 >= 100`) (#41)
- `$AA_IW[<axis>]` / `$AA_IM[<axis>]` read the interpreted actual work /
  machine position of an axis, so layer loops
  (`REPEAT ... UNTIL $AA_IW[Z] > H`) terminate; reading before the axis is
  positioned errors loudly and the variables are read-only (#42)
- `nc-view` prints a corrected retry command on the classic new-machine
  failures (missing `--axis-index-map`, undefined machine-parameter
  variables) instead of a bare traceback
- `docs/sinumerik-execution-model.md`: how a real control executes NC code
  versus this interpreter, and why (#30)

### Changed

- Rust-side polars is gone. The Table -> Python DataFrame handoff no longer
  builds a polars DataFrame in Rust (via `pyo3-polars`); it builds an Arrow
  record batch with the minimal `arrow-array`/`arrow-schema`/`arrow-data`
  crates and hands it to Python zero-copy through the Arrow PyCapsule
  interface (`__arrow_c_array__`), where `pl.DataFrame(...)` wraps it. The
  Python API is unchanged (still returns `polars.DataFrame`), needs no
  `pyarrow`, and performance is unchanged. This drops ~60 crates from the
  `python`-feature build (127 -> 64), cutting a clean release build ~4x
  (83s -> 21s), and bumps PyO3 0.28 -> 0.29 (resolving the RUSTSEC pyo3
  advisories).
- **Breaking:** `I`/`J`/`K`/`CR` are now treated as arc interpolation-parameter
  block addresses (output columns), so they can no longer be used as user
  variable names: `I=5` followed by `X=I+1` was a variable read before and is
  now an undefined-variable error. Matches Sinumerik address semantics (#37)
- `nc_to_dataframe` is now the concatenation of the internal batch stream
  rather than collecting every row up front: same output, but bounded
  intermediate memory and interpretation overlapped with DataFrame assembly
  (a 1.1 GB program went from ~209 s / 6 GB to ~33 s / 3.3 GB) (#37)
- An executed `M2`/`M17`/`M30` now ends the program immediately, even
  mid-file, instead of being ignored (#29)
- Unknown G codes now error like Sinumerik alarm 12470 instead of silently
  parsing as a subprogram call (#31)
- Unsupported or unmodeled statements (parameterized `ROT`/`SCALE`/`MIRROR`
  frames, and previously jumps/`LOOP` before #29 implemented them) raise a
  clear `UnsupportedStatement` error instead of corrupting output; a frame
  instruction following another statement in the same block errors (#20,
  #32)
- Frame semantics per the manual: absolute frame instructions (`TRANS`,
  bare `ROT`/`SCALE`/`MIRROR`) substitute — deleting previously programmed
  offsets — rather than accumulate (#20, #26)
- Values are f64 end-to-end to match the control's 64-bit `REAL`:
  coordinates are bit-exact for decimal literals, `DIV` truncates the real
  result (`7 DIV 4.1 = 1`), and `==`/`<>`/`<=`/`>=` use the manual's 1e-12
  relative tolerance (#23)
- The ~488-command G vocabulary and its 60 G-groups moved out of the PEG
  grammar into a Rust table generated from `ggroups.json`; the grammar
  recognizes lexical shape only (#32)
- Rust-side polars removed: the core returns a plain typed table and the
  Python wrapper builds the DataFrame, so any Python polars version works;
  CSV and DataFrame output are unchanged (#27)
- Dependency refresh: pest 2.8.6, pyo3 0.28, clap 4.6, polars 1.42.1 (#28)

### Fixed

- The NC language is case-insensitive (manual 3.3.2): lowercase axis
  words (`g1 x0 y0`) are axis moves rather than silently-dropped subprogram
  calls, G/M values are normalized to uppercase, and user-variable
  identifiers fold case (a program that declares `lAYER_HEIGHT` but assigns
  `LAYER_HEIGHT` is one variable, not two) (#43)
- The IC-before-position warning now states what actually happens ("axis
  incremented with `IC()` before any absolute position was set; assuming it
  starts at 0") instead of the vague "behavior may be indeterminate"
- Expression evaluation: correct operator precedence (`2+3*4` is now 14,
  not 20), degree-based trig per the manual, corrected `ATAN2` argument
  order, and `DIV` by zero errors instead of panicking (#19)
- `TRANS`/`ATRANS` translation is applied per row at output time under the
  frame active at that block; fixes double-applied offsets on `IC()` moves
  and axis movement as a parsing side effect (#26)
- Unclosed or crossed `IF`/`WHILE`/`FOR`/`LOOP`/`REPEAT` structures are
  reported at the (innermost) opener's own line instead of as a parse
  failure at end-of-file (#33)
- Parse errors are phrased for humans (no grammar-internal rule names),
  mistyped axis words like `Y2O` warn, and unresolved jump targets get
  did-you-mean suggestions — direction-aware when the label exists but only
  in the other search direction (#31)

### Performance

- Stage-1 line triage: structure-free CAM programs run through a byte
  decoder for the >99.9% trivial lines, per-line parses for the rest —
  a 319k-line program drops from ~33 s to ~9 s in `nc_to_dataframe`
  (`NC_STAGE1=0` disables) (#34)
- Grammar restructuring: ~15% faster parsing, plus an ignored 1M-line
  benchmark harness (#30); an earlier redundant-lookahead removal cut parse
  time ~27% (#25)

## [v0.1.12] - 2025-06-26

- Added `allow_undefined_variables`: undefined variables initialize to 0.0
  with a warning instead of erroring (#17)
- Dependency updates

## [v0.1.11] - 2025-06-25

- Added arithmetic functions and `REPEAT ... UNTIL` (#15)
- Added `axis_index_map` to map axis identifiers to array indices (e.g.
  `FL[E]=10`)
- Improved error messages and grammar edge cases (comments in `IF`
  statements, relational-operator ordering)

## [v0.1.10] - 2025-02-21

- Updated supported Python versions and release versioning; no interpreter
  changes

## [v0.1.9] - 2024-10-25

- Added `dataframe_to_nc`: write a polars DataFrame back out as NC G-code
  (round-trip), with the `sanitize_dataframe` helper exposed (#13)

## [v0.1.8] - 2024-10-22

- Exposed G-code groups (ggroups) in the API (#12); added type hints (#11)

## [v0.1.7] - 2024-10-17

- Git-tag-based versioning; CI cleanup (minimum Python 3.11)

## [v0.1.6] - 2024-10-16

- Implemented tool selection (`T="..."`/`T5`); M and T matching is
  case-insensitive; quoted strings are unquoted in output (#8)

## [v0.1.5] - 2024-10-09

- Reordered G-group parsing, roughly doubling parse performance (#7)

## [v0.1.1] – [v0.1.4] - 2024-10-03

- Packaging and CI: PyPI publishing via Trusted Publisher, contributing
  guidelines, macOS builds, WASM and binary bindings disabled to fix the
  Python package (#1–#3)

## [v0.1] - 2024-09-26

- Initial release: Rust (pest) interpreter for Sinumerik-flavored NC
  G-code with a CLI (MPF → CSV) and Python bindings (MPF → polars
  DataFrame + final state)
- G-code groups and modal commands, `TRANS`/`ATRANS`, `WHILE`/`FOR`/
  `IF`/`ELSE`, local variables and arrays, arithmetic, incremental moves
  (`IC()`), custom/extra axes, initial-state file, iteration limit,
  forward-fill toggle
