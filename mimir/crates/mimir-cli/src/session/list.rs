use chrono::{DateTime, Utc};

pub type SessionListItem = mimir_types::SessionInfo;

pub type SessionListResult = mimir_memory::SessionListing;

pub fn relative_time(now: DateTime<Utc>, then: DateTime<Utc>) -> String {
    let elapsed = now
        .signed_duration_since(then)
        .max(chrono::Duration::zero());
    if elapsed.num_seconds() < 60 {
        return "just now".to_string();
    }

    let (value, unit) = if elapsed.num_minutes() < 60 {
        (elapsed.num_minutes(), "minute")
    } else if elapsed.num_hours() < 24 {
        (elapsed.num_hours(), "hour")
    } else if elapsed.num_days() < 30 {
        (elapsed.num_days(), "day")
    } else if elapsed.num_days() < 365 {
        (elapsed.num_days() / 30, "month")
    } else {
        (elapsed.num_days() / 365, "year")
    };

    let plural = if value == 1 { "" } else { "s" };
    format!("{value} {unit}{plural} ago")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formats_relative_time() {
        let now = DateTime::parse_from_rfc3339("2026-06-08T12:00:00Z")
            .expect("valid timestamp")
            .with_timezone(&Utc);

        assert_eq!(
            relative_time(now, now - chrono::Duration::minutes(12)),
            "12 minutes ago"
        );
        assert_eq!(
            relative_time(now, now - chrono::Duration::days(2)),
            "2 days ago"
        );
    }
}
