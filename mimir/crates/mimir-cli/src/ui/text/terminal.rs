/// Plain terminal text for retained-process history and snapshots. Terminal
/// control sequences must not escape into the application's own screen.
pub(crate) fn terminal_text(value: &str) -> String {
    let mut result = String::new();
    let mut chars = value.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\u{1b}' => match chars.next() {
                Some('[') => {
                    for ch in chars.by_ref() {
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']' | 'P' | '^' | '_') => {
                    while let Some(ch) = chars.next() {
                        if ch == '\u{7}' || ch == '\u{9c}' {
                            break;
                        }
                        if ch == '\u{1b}' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some('(' | ')' | '*' | '+') => {
                    chars.next();
                }
                _ => {}
            },
            '\u{9b}' => {
                for ch in chars.by_ref() {
                    if ('@'..='~').contains(&ch) {
                        break;
                    }
                }
            }
            '\n' => result.push('\n'),
            '\t' => result.push_str("    "),
            ch if ch.is_control() => {}
            ch => result.push(ch),
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_terminal_sequences_without_losing_plain_output() {
        assert_eq!(
            terminal_text(
                "\x1b[31mred\x1b[0m\t你好\r\n\x1b]0;hostile title\x07ok\x1bPignored\x1b\\!"
            ),
            "red    你好\nok!"
        );
        assert_eq!(terminal_text("ok\x1b["), "ok");
        assert_eq!(terminal_text("\u{9b}2Jdone\0"), "done");
    }
}
