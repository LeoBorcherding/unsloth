mod terminal;
pub mod width;
pub mod wrap;
pub(crate) use terminal::terminal_text;

/// Format cache reads as a share of total input without implying a full hit or
/// miss when rounding hides a small difference.
pub(crate) fn cache_hit_percent(read: u64, input: u64) -> Option<String> {
    if input == 0 || read > input {
        return None;
    }
    let tenths = (u128::from(read) * 1_000 + u128::from(input) / 2) / u128::from(input);
    Some(match tenths {
        0 if read > 0 => "<0.1%".to_string(),
        1_000 if read < input => ">99.9%".to_string(),
        value if value % 10 == 0 => format!("{}%", value / 10),
        value => format!("{}.{:01}%", value / 10, value % 10),
    })
}
