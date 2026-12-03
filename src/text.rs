//! Text helpers: cutting a streamed reply into sentences so speech can start early,
//! and cleaning things that should not be read aloud.

/// Collects streamed text and hands out complete sentences.
#[derive(Default)]
pub struct SentenceSplitter {
    buf: String,
}

impl SentenceSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a piece of text; returns any sentences that are now complete.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        while let Some(end) = find_boundary(&self.buf) {
            let sentence: String = self.buf[..end].trim().to_string();
            self.buf.drain(..end);
            if !sentence.is_empty() {
                out.push(sentence);
            }
        }
        out
    }

    /// Whatever is left at the end of the reply.
    pub fn finish(&mut self) -> Option<String> {
        let rest = self.buf.trim().to_string();
        self.buf.clear();
        (!rest.is_empty()).then_some(rest)
    }
}

/// Byte index just after a sentence end that is followed by whitespace, or after a newline.
/// Very short pieces ("Mr.", "e.g.") are not split off.
fn find_boundary(s: &str) -> Option<usize> {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    for (k, &(i, c)) in chars.iter().enumerate() {
        let end = i + c.len_utf8();
        if c == '\n' {
            return Some(end);
        }
        if matches!(c, '.' | '!' | '?' | ';') {
            let &(_, next) = chars.get(k + 1)?;
            if !next.is_whitespace() {
                continue;
            }
            let words = s[..end].split_whitespace().count();
            if words >= 3 || (c != '.' && words >= 1) {
                return Some(end);
            }
        }
    }
    None
}

/// Strip markdown and other things that sound bad when spoken.
pub fn clean_for_speech(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_code = false;
    for line in s.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            continue;
        }
        let t = t.trim_start_matches(['#', '>', '-', '*', '•']).trim_start();
        if !out.is_empty() && !t.is_empty() {
            out.push(' ');
        }
        out.push_str(t);
    }
    let out = out.replace(['*', '`', '_'], "");
    // [text](url) -> text
    let mut res = String::with_capacity(out.len());
    let mut rest = out.as_str();
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        if let Some(close) = after.find("](")
            && let Some(paren) = after[close + 2..].find(')')
        {
            res.push_str(&rest[..open]);
            res.push_str(&after[..close]);
            rest = &after[close + 2 + paren + 1..];
            continue;
        }
        res.push_str(&rest[..open + 1]);
        rest = after;
    }
    res.push_str(rest);
    res.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The brain's way of saying "this wasn't for me".
pub fn is_skip(s: &str) -> bool {
    let t = s.trim().trim_matches(|c: char| !c.is_alphanumeric());
    t.eq_ignore_ascii_case("skip")
}

/// Lowercase and fold the Latvian / common accented letters so "Kārlis" matches "karlis".
pub fn fold(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'ā' | 'Ā' | 'á' | 'à' | 'ä' => 'a',
            'č' | 'Č' => 'c',
            'ē' | 'Ē' | 'é' | 'è' | 'ë' => 'e',
            'ģ' | 'Ģ' => 'g',
            'ī' | 'Ī' | 'í' => 'i',
            'ķ' | 'Ķ' => 'k',
            'ļ' | 'Ļ' => 'l',
            'ņ' | 'Ņ' => 'n',
            'š' | 'Š' => 's',
            'ū' | 'Ū' | 'ü' | 'ú' => 'u',
            'ž' | 'Ž' => 'z',
            'ö' | 'ó' => 'o',
            c => c.to_ascii_lowercase(),
        })
        .collect()
}

/// Remove whisper's non-speech tags like "[BLANK_AUDIO]" or "(music)".
pub fn clean_transcript(s: &str) -> String {
    let mut out = String::new();
    let mut depth = 0;
    for c in s.chars() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' if depth > 0 => depth -= 1,
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_streamed_sentences() {
        let mut s = SentenceSplitter::new();
        let mut got = Vec::new();
        for piece in [
            "Sure, I",
            " can do that. The release",
            " is on Fri",
            "day! Ok",
        ] {
            got.extend(s.push(piece));
        }
        assert_eq!(
            got,
            vec!["Sure, I can do that.", "The release is on Friday!"]
        );
        assert_eq!(s.finish().as_deref(), Some("Ok"));
    }

    #[test]
    fn does_not_split_short_abbreviations_or_decimals() {
        let mut s = SentenceSplitter::new();
        let got = s.push("Version 2.5 is out. Mr. Smith agrees with it. ");
        assert_eq!(
            got,
            vec!["Version 2.5 is out.", "Mr. Smith agrees with it."]
        );
    }

    #[test]
    fn cleans_markdown() {
        assert_eq!(
            clean_for_speech("**Yes**, see [the doc](http://x.y/z).\n- item `one`\n```\ncode\n```"),
            "Yes, see the doc. item one"
        );
    }

    #[test]
    fn skip_detection() {
        assert!(is_skip("SKIP"));
        assert!(is_skip(" skip. "));
        assert!(!is_skip("skip the meeting"));
    }

    #[test]
    fn folding_and_transcript_cleanup() {
        assert_eq!(fold("Kārlis"), "karlis");
        assert_eq!(
            clean_transcript(" [BLANK_AUDIO] hello (music) there"),
            "hello there"
        );
    }
}
