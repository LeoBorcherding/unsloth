//! Human-readable elapsed and remaining durations, shared across CLI surfaces.

use std::{fmt::Write as _, time::Duration};

/// Whole seconds, promoting through minutes, hours, days, and weeks.
pub(crate) fn format_duration(duration: Duration) -> String {
    let mut remaining = duration.as_secs();
    let mut label = String::new();
    for (size, suffix) in [
        (604_800, "w"),
        (86_400, "d"),
        (3_600, "h"),
        (60, "m"),
        (1, "s"),
    ] {
        let value = remaining / size;
        remaining %= size;
        if label.is_empty() {
            if value > 0 || size == 1 {
                let _ = write!(label, "{value}{suffix}");
            }
        } else if suffix == "d" {
            let _ = write!(label, " {value}{suffix}");
        } else {
            let _ = write!(label, " {value:02}{suffix}");
        }
    }
    label
}

/// Live timers retain tenths below one minute without rounding into the next unit.
pub(crate) fn format_live_duration(duration: Duration) -> String {
    if duration.as_secs() < 60 {
        format!("{}.{}s", duration.as_secs(), duration.subsec_millis() / 100)
    } else {
        format_duration(duration)
    }
}

/// Shell timings retain milliseconds below one second.
pub(crate) fn format_tool_duration(duration: Duration) -> String {
    if duration.as_secs() == 0 {
        format!("{}ms", duration.as_millis())
    } else {
        format_live_duration(duration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_seconds_promote_at_unit_boundaries() {
        for (seconds, expected) in [
            (0, "0s"),
            (8, "8s"),
            (59, "59s"),
            (60, "1m 00s"),
            (169, "2m 49s"),
            (400, "6m 40s"),
            (3_599, "59m 59s"),
            (3_600, "1h 00m 00s"),
            (7_384, "2h 03m 04s"),
            (86_399, "23h 59m 59s"),
            (86_400, "1d 00h 00m 00s"),
            (90_061, "1d 01h 01m 01s"),
            (604_799, "6d 23h 59m 59s"),
            (604_800, "1w 0d 00h 00m 00s"),
            (694_861, "1w 1d 01h 01m 01s"),
            (1_209_600, "2w 0d 00h 00m 00s"),
            (u64::MAX, "30500568904943w 0d 07h 00m 15s"),
        ] {
            assert_eq!(format_duration(Duration::from_secs(seconds)), expected);
        }
    }

    #[test]
    fn live_and_tool_precision_does_not_round_into_the_next_unit() {
        for (millis, live, tool) in [
            (0, "0.0s", "0ms"),
            (1, "0.0s", "1ms"),
            (999, "0.9s", "999ms"),
            (1_000, "1.0s", "1.0s"),
            (8_499, "8.4s", "8.4s"),
            (59_999, "59.9s", "59.9s"),
            (60_000, "1m 00s", "1m 00s"),
            (400_100, "6m 40s", "6m 40s"),
            (3_599_999, "59m 59s", "59m 59s"),
            (3_600_000, "1h 00m 00s", "1h 00m 00s"),
            (86_399_999, "23h 59m 59s", "23h 59m 59s"),
            (86_400_000, "1d 00h 00m 00s", "1d 00h 00m 00s"),
            (604_799_999, "6d 23h 59m 59s", "6d 23h 59m 59s"),
            (604_800_000, "1w 0d 00h 00m 00s", "1w 0d 00h 00m 00s"),
        ] {
            let duration = Duration::from_millis(millis);
            assert_eq!(format_live_duration(duration), live);
            assert_eq!(format_tool_duration(duration), tool);
        }
    }
}
