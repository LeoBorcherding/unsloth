use std::path::Path;

use chrono::{DateTime, Utc};

pub type SessionListItem = cersei_types::SessionInfo;

pub type SessionListResult = cersei_memory::SessionListing;

pub async fn load_sessions(dir: &Path) -> color_eyre::Result<SessionListResult> {
    let memory = cersei_memory::JsonlSessionStore::new(dir);
    Ok(memory.sessions().await?)
}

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
    use serde_json::json;

    fn session_fixture(id: &str, timestamp: &str, content: &str) -> String {
        [
            json!({
                "type": "session",
                "version": 8,
                "id": id,
                "timestamp": timestamp,
                "cwd": std::env::current_dir().expect("current directory should be available"),
            })
            .to_string(),
            json!({
                "type": "message",
                "id": "m1",
                "parentId": null,
                "timestamp": timestamp,
                "payload": {
                    "role": "user",
                    "content": content,
                },
            })
            .to_string(),
        ]
        .join("\n")
    }

    #[tokio::test]
    async fn loads_sessions_from_runtime_metadata() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            tempdir.path().join("session-a.jsonl"),
            [
                json!({
                    "type": "session",
                    "version": 8,
                    "id": "session-a",
                    "timestamp": "2026-06-08T10:00:00Z",
                    "cwd": std::env::current_dir()
                        .expect("current directory should be available"),
                })
                .to_string(),
                json!({
                    "type": "message",
                    "id": "m1",
                    "parentId": null,
                    "timestamp": "2026-06-08T10:02:00Z",
                    "payload": {
                        "role": "user",
                        "content": "  build   a sessions list  ",
                    },
                })
                .to_string(),
            ]
            .join("\n"),
        )
        .expect("session file should be written");

        let sessions = load_sessions(tempdir.path())
            .await
            .expect("sessions should load");

        let sessions = sessions.sessions;

        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].id, "session-a");
        assert_eq!(sessions[0].title, "build a sessions list");
        assert_eq!(sessions[0].message_count, 1);
    }

    #[tokio::test]
    async fn sorts_sessions_by_last_message_timestamp() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            tempdir.path().join("older.jsonl"),
            session_fixture("older", "2026-06-08T10:00:00Z", "older"),
        )
        .expect("older session file should be written");
        std::fs::write(
            tempdir.path().join("newer.jsonl"),
            session_fixture("newer", "2026-06-08T11:00:00Z", "newer"),
        )
        .expect("newer session file should be written");

        let sessions = load_sessions(tempdir.path())
            .await
            .expect("sessions should load");

        let sessions = sessions.sessions;

        assert_eq!(sessions[0].id, "newer");
        assert_eq!(sessions[1].id, "older");
    }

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
