pub mod width;
pub mod wrap;
mod terminal;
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

#[cfg(test)]
mod tests {
    use super::cache_hit_percent;

    #[test]
    fn cache_percent_distinguishes_boundaries_and_handles_large_totals() {
        for (read, input, expected) in [
            (0, 0, None),
            (101, 100, None),
            (0, 100, Some("0%")),
            (1, 100_000, Some("<0.1%")),
            (9065, 10_000, Some("90.7%")),
            (95, 100, Some("95%")),
            (99_999, 100_000, Some(">99.9%")),
            (100, 100, Some("100%")),
            (u64::MAX - 1, u64::MAX, Some(">99.9%")),
        ] {
            assert_eq!(cache_hit_percent(read, input).as_deref(), expected);
        }
    }
}
