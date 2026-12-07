//! Names a program assigns without declaring them.
//!
//! The control rejects `NAME=value` for a name that is no axis, no declared
//! variable, no R parameter, no system variable and no NC address with alarm
//! 12550. The interpreter stores such a value as a new variable, so a misspelt
//! axis word or an axis the caller did not configure drops its motion without
//! notice. This module lists those names, one summary per name.

use crate::output::{Column, Table, LINE_NO_COLUMN};
use crate::state::FxMap;

/// NC addresses: words a program assigns a value to that are no variables.
/// From the NC programming manual (SINUMERIK ONE, 04/2026): the operations of
/// type A in table 5.1, the fixed and settable addresses of 5.2.2 and 5.2.3
/// without the axis names X, Y, Z, A, B, C, and the keywords of 5.1 that take
/// a value (the generic coupling CP..., FPO, FZ, ID, IDS, PHI, PRIO, PSI,
/// SCPARA, SVC). Sorted for the binary search.
pub const ADDRESS_WORDS: &[&str] = &[
    "A2",
    "A3",
    "A4",
    "A5",
    "A6",
    "A7",
    "ACC",
    "ACCLIMA",
    "ADIS",
    "ADISPOS",
    "ALF",
    "ANG",
    "AP",
    "AR",
    "ATOL",
    "AX",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7",
    "CHF",
    "CHR",
    "COARSEA",
    "CPBC",
    "CPDEF",
    "CPDEL",
    "CPFMOF",
    "CPFMON",
    "CPFMSON",
    "CPFPOS",
    "CPFRS",
    "CPLA",
    "CPLCTID",
    "CPLDEF",
    "CPLDEL",
    "CPLDEN",
    "CPLINSC",
    "CPLINTR",
    "CPLNUM",
    "CPLOF",
    "CPLON",
    "CPLOUTSC",
    "CPLOUTTR",
    "CPLPOS",
    "CPLSETVAL",
    "CPMALARM",
    "CPMBRAKE",
    "CPMPRT",
    "CPMRESET",
    "CPMSTART",
    "CPMVDI",
    "CPOF",
    "CPON",
    "CPRES",
    "CPSETTYPE",
    "CPSYNCOP",
    "CPSYNCOP2",
    "CPSYNCOV",
    "CPSYNFIP",
    "CPSYNFIP2",
    "CPSYNFIV",
    "CR",
    "CTOL",
    "CTOLG0",
    "CUTMOD",
    "CUTMODK",
    "D",
    "D0",
    "DIACYCOFA",
    "DIAM90A",
    "DIAMCHAN",
    "DIAMCHANA",
    "DIAMOFA",
    "DIAMONA",
    "DILF",
    "DISC",
    "DISCL",
    "DISPR",
    "DISR",
    "DISRP",
    "DITE",
    "DITRB",
    "DITS",
    "DL",
    "EXTCALL",
    "F",
    "FA",
    "FAD",
    "FB",
    "FD",
    "FDA",
    "FGREF",
    "FINEA",
    "FL",
    "FLIM",
    "FMA",
    "FOC",
    "FOCOF",
    "FOCON",
    "FP",
    "FPO",
    "FRC",
    "FRCM",
    "FXS",
    "FXST",
    "FXSW",
    "FZ",
    "G",
    "GP",
    "H",
    "I",
    "I1",
    "ID",
    "IDS",
    "IP",
    "IPOENDA",
    "IR",
    "ISD",
    "J",
    "J1",
    "JERKLIM",
    "JERKLIMA",
    "JR",
    "K",
    "K1",
    "KR",
    "L",
    "LEAD",
    "LIMS",
    "M",
    "MEAC",
    "MEAS",
    "MEASA",
    "MEASF",
    "MEAW",
    "MEAWA",
    "MOV",
    "MOVT",
    "N",
    "OFFN",
    "OMA1",
    "OMA2",
    "OMA3",
    "OMA4",
    "OMA5",
    "ORIS",
    "OS",
    "OSB",
    "OSCILL",
    "OSCTRL",
    "OSE",
    "OSNSC",
    "OSP1",
    "OSP2",
    "OST1",
    "OST2",
    "OTOL",
    "OTOLG0",
    "OVR",
    "OVRA",
    "OVRRAP",
    "P",
    "PACCLIM",
    "PHI",
    "PL",
    "PO",
    "POLF",
    "POS",
    "POSA",
    "POSP",
    "PRIO",
    "PSI",
    "PW",
    "RND",
    "RNDM",
    "RP",
    "RPL",
    "S",
    "SCC",
    "SCPARA",
    "SD",
    "SF",
    "SPN",
    "SPOS",
    "SPOSA",
    "SPP",
    "SR",
    "SRA",
    "ST",
    "STA",
    "STAT",
    "STOLF",
    "SVC",
    "T",
    "TCARR",
    "THETA",
    "TILT",
    "TOFF",
    "TOFFL",
    "TOFFLR",
    "TOFFR",
    "TU",
    "TURN",
    "VELOLIM",
    "VELOLIMA",
];

/// True for a name the control or the language defines, so that a program
/// need not declare it: a system variable (`$...`), an R parameter (`R12`,
/// `R[12]`) or an NC address. `base` is the uppercase name without an index.
pub fn is_predefined(base: &str) -> bool {
    base.starts_with('$')
        || base
            .strip_prefix('R')
            .is_some_and(|number| number.bytes().all(|b| b.is_ascii_digit()))
        || ADDRESS_WORDS.binary_search(&base).is_ok()
}

/// How a program uses a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    Assignment,
    IndexedAssignment,
    Read,
}

/// One undeclared name: where it is first used and how often it is used.
/// The counts are executions, so a use inside a loop counts once per pass.
#[derive(Debug, Clone, PartialEq)]
pub struct UndeclaredName {
    pub name: String,
    /// Line of the first use, in the text it is written in.
    pub line_no: usize,
    /// 1-based column of the first use, 0 when the name is not found on the line.
    pub col_no: usize,
    /// The subprogram the first use is in; empty for the main program.
    pub subprogram: String,
    /// The line of the first use, for the error text.
    pub line_text: String,
    pub assignments: u64,
    pub indexed_assignments: u64,
    pub reads: u64,
}

/// The undeclared names of a run, in order of first use.
#[derive(Debug, Default, Clone)]
pub struct UndeclaredNames {
    names: Vec<UndeclaredName>,
    index: FxMap<String, usize>,
}

impl UndeclaredNames {
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn names(&self) -> &[UndeclaredName] {
        &self.names
    }

    /// Count a use of a listed name. False when the name is not listed.
    pub fn count(&mut self, base: &str, kind: Use) -> bool {
        let Some(&index) = self.index.get(base) else {
            return false;
        };
        let entry = &mut self.names[index];
        match kind {
            Use::Assignment => entry.assignments += 1,
            Use::IndexedAssignment => entry.indexed_assignments += 1,
            Use::Read => entry.reads += 1,
        }
        true
    }

    /// List a name at its first use.
    pub fn add(&mut self, mut entry: UndeclaredName, kind: Use) {
        match kind {
            Use::Assignment => entry.assignments = 1,
            Use::IndexedAssignment => entry.indexed_assignments = 1,
            Use::Read => entry.reads = 1,
        }
        self.index.insert(entry.name.clone(), self.names.len());
        self.names.push(entry);
    }

    /// Render the summary as an output [`Table`], one row per name.
    #[allow(dead_code)] // used by the python-feature bindings, not the bin
    pub fn to_table(&self) -> Table {
        let text = |get: fn(&UndeclaredName) -> Option<String>| Column::Str(self.names.iter().map(get).collect());
        let int = |get: fn(&UndeclaredName) -> i64| Column::Int(self.names.iter().map(|n| Some(get(n))).collect());
        Table {
            columns: vec![
                ("name".to_string(), text(|n| Some(n.name.clone()))),
                (LINE_NO_COLUMN.to_string(), int(|n| n.line_no as i64)),
                (
                    "col_no".to_string(),
                    Column::Int(
                        self.names
                            .iter()
                            .map(|n| (n.col_no != 0).then_some(n.col_no as i64))
                            .collect(),
                    ),
                ),
                (
                    "subprogram".to_string(),
                    text(|n| (!n.subprogram.is_empty()).then(|| n.subprogram.clone())),
                ),
                ("assignments".to_string(), int(|n| n.assignments as i64)),
                ("indexed_assignments".to_string(), int(|n| n.indexed_assignments as i64)),
                ("reads".to_string(), int(|n| n.reads as i64)),
            ],
        }
    }
}

/// 1-based column of the first occurrence of `name` as a whole word in
/// `line`, ignoring case; 0 when it does not occur.
pub fn column_of(line: &str, name: &str) -> usize {
    let (line_bytes, name_bytes) = (line.as_bytes(), name.as_bytes());
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$';
    if name_bytes.is_empty() || line_bytes.len() < name_bytes.len() {
        return 0;
    }
    for start in 0..=line_bytes.len() - name_bytes.len() {
        let end = start + name_bytes.len();
        if line_bytes[start..end].eq_ignore_ascii_case(name_bytes)
            && (start == 0 || !is_word(line_bytes[start - 1]))
            && (end == line_bytes.len() || !is_word(line_bytes[end]))
        {
            return start + 1;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_words_are_sorted_and_unique() {
        assert!(ADDRESS_WORDS.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn predefined_names() {
        for name in ["CTOL", "OVR", "FL", "R1", "R", "R120", "$AC_MARKER", "SPOS", "CPLNUM"] {
            assert!(is_predefined(name), "{name}");
        }
        // An axis name is predefined only when the caller configures it.
        for name in ["X", "E", "EXL", "LAYER", "RX", "R1A", "E_MULTIPLIER"] {
            assert!(!is_predefined(name), "{name}");
        }
    }

    #[test]
    fn column_of_finds_whole_words_only() {
        assert_eq!(column_of("N10 G1 X1 EXL=-300", "EXL"), 11);
        assert_eq!(column_of("XLAYER=1 layer=2", "LAYER"), 10);
        assert_eq!(column_of("X1", "LAYER"), 0);
    }
}
