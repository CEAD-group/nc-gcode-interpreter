//! Fixed lists of words (keywords, commands) that are matched without regard
//! to ASCII case. A word can only equal a list word of its own length, so a
//! list knows the lengths of its words and most words leave after one test.

/// The lengths of `words` as a bit set: bit n is set when a word has n bytes.
pub(crate) const fn lengths(words: &[&str]) -> u64 {
    let mut set = 0;
    let mut i = 0;
    while i < words.len() {
        // `admits` refuses every longer word, so no list may hold one.
        assert!(words[i].len() < 64);
        set |= 1 << words[i].len();
        i += 1;
    }
    set
}

/// Whether a list whose words have these `lengths` can hold `word`.
#[inline]
pub(crate) const fn admits(lengths: u64, word: &str) -> bool {
    word.len() < 64 && lengths >> word.len() & 1 == 1
}

/// A fixed list of words with the lengths of its words.
pub(crate) struct KeywordList {
    words: &'static [&'static str],
    lengths: u64,
}

impl KeywordList {
    pub(crate) const fn new(words: &'static [&'static str]) -> Self {
        KeywordList {
            words,
            lengths: lengths(words),
        }
    }

    /// Whether the list holds `word`, in any ASCII case.
    #[inline]
    pub(crate) fn contains(&self, word: &str) -> bool {
        admits(self.lengths, word) && self.words.iter().any(|listed| listed.eq_ignore_ascii_case(word))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The length test only skips words that a plain search would not find.
    #[test]
    fn a_list_holds_exactly_what_a_plain_search_finds() {
        const WORDS: &[&str] = &["IF", "GOTOB", "B_AND", "WHENEVER", "DO", "ACC", "JERKLIMA", "TO"];
        let list = KeywordList::new(WORDS);
        let long = "A".repeat(63);
        let mut soup: Vec<String> = vec![String::new(), long.clone(), format!("{long}A"), "A".repeat(200)];
        for word in WORDS {
            soup.extend([
                word.to_string(),
                word.to_lowercase(),
                format!("{word}X"),
                format!("_{word}"),
            ]);
            soup.extend((0..word.len()).map(|end| word[..end].to_string()));
            // Same length, another word.
            soup.push("Q".repeat(word.len()));
        }
        soup.extend((0..70).map(|n| "x".repeat(n)));
        for word in &soup {
            let plain = WORDS.iter().any(|listed| listed.eq_ignore_ascii_case(word));
            assert_eq!(list.contains(word), plain, "{word:?}");
            if plain {
                assert!(admits(lengths(WORDS), word), "{word:?}");
            }
        }
        assert!(list.contains("whenever") && list.contains("b_and") && !list.contains("WHEN"));
        // A list word of the longest length the set can record is still found.
        let longest: &'static str = Box::leak(long.into_boxed_str());
        let words: &'static [&'static str] = Box::leak(vec![longest].into_boxed_slice());
        assert!(KeywordList::new(words).contains(&longest.to_lowercase()));
    }
}
