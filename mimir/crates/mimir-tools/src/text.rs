//! File text split into lines that round-trip exactly.

/// Line terminator of one file line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LineEnding {
    /// The final line of a file without a trailing newline.
    None,
    Lf,
    Crlf,
}

impl LineEnding {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Lf => "\n",
            Self::Crlf => "\r\n",
        }
    }
}

/// File text split into lines.
///
/// A trailing newline terminates the last line; it does not create an extra
/// empty line. An empty file is one empty line so it can still be addressed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SplitText {
    pub(crate) lines: Vec<String>,
    pub(crate) endings: Vec<LineEnding>,
    pub(crate) bom: bool,
    /// Terminator used for lines the tool creates.
    pub(crate) newline: LineEnding,
}

/// Splits file text into lines, preserving each terminator and a BOM.
pub(crate) fn split_file_text(text: &str) -> SplitText {
    let (bom, body) = text
        .strip_prefix('\u{feff}')
        .map_or((false, text), |body| (true, body));
    let mut lines = Vec::new();
    let mut endings = Vec::new();
    let mut rest = body;
    while let Some(newline) = rest.find('\n') {
        let line = &rest[..newline];
        let (line, ending) = line
            .strip_suffix('\r')
            .map_or((line, LineEnding::Lf), |line| (line, LineEnding::Crlf));
        lines.push(line.to_string());
        endings.push(ending);
        rest = &rest[newline + 1..];
    }
    if !rest.is_empty() || lines.is_empty() {
        lines.push(rest.to_string());
        endings.push(LineEnding::None);
    }
    let crlf = endings.iter().filter(|e| **e == LineEnding::Crlf).count();
    let lf = endings.iter().filter(|e| **e == LineEnding::Lf).count();
    SplitText {
        lines,
        endings,
        bom,
        newline: if crlf > lf {
            LineEnding::Crlf
        } else {
            LineEnding::Lf
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_round_trips_endings_bom_and_final_newline() {
        for text in [
            "",
            "\n",
            "a",
            "a\n",
            "a\nb\n",
            "a\r\nb\nc",
            "\u{feff}a\r\nb\r\n",
            "a\rb\n",
        ] {
            let split = split_file_text(text);
            let mut joined = String::from(if split.bom { "\u{feff}" } else { "" });
            for (line, ending) in split.lines.iter().zip(&split.endings) {
                joined.push_str(line);
                joined.push_str(ending.as_str());
            }
            assert_eq!(joined, text, "{text:?}");
        }
        let split = split_file_text("a\nb\n");
        assert_eq!(split.lines, ["a", "b"]);
        assert_eq!(split.endings, [LineEnding::Lf, LineEnding::Lf]);
        assert_eq!(split_file_text("").lines, [""]);
        assert_eq!(split_file_text("\u{feff}x").lines, ["x"]);
        assert_eq!(split_file_text("a\r\nb\r\nc\n").newline, LineEnding::Crlf);
    }
}
