use std::cmp::Reverse;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use cersei::prelude::{Message, Role};
use chrono::{DateTime, Utc};
use serde::Deserialize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionListItem {
    pub id: String,
    pub path: PathBuf,
    pub title: String,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Deserialize)]
struct MessageLine {
    #[serde(rename = "type")]
    entry_type: String,
    timestamp: Option<String>,
    message: Option<Message>,
}

pub fn load_sessions(dir: &Path) -> color_eyre::Result<Vec<SessionListItem>> {
    let mut sessions = Vec::new();
    if !dir.exists() {
        return Ok(sessions);
    }

    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("jsonl") {
            continue;
        }
        if let Some(session) = load_session(&path)? {
            sessions.push(session);
        }
    }

    sessions.sort_by_key(|session| Reverse(session.updated_at));
    Ok(sessions)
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

fn load_session(path: &Path) -> color_eyre::Result<Option<SessionListItem>> {
    let Some(id) = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .map(ToString::to_string)
    else {
        return Ok(None);
    };

    let mut title = None;
    let mut updated_at = None;

    let file = File::open(path)?;
    for line in BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|line| !line.trim().is_empty())
    {
        let Ok(entry) = serde_json::from_str::<MessageLine>(&line) else {
            continue;
        };
        if let Some(timestamp) = entry.timestamp.as_deref().and_then(parse_timestamp) {
            updated_at = Some(timestamp);
        }

        if entry.entry_type == "message" && title.is_none() {
            title = entry.message.and_then(first_user_text);
        }
    }

    let updated_at = updated_at
        .or_else(|| modified_at(path))
        .unwrap_or_else(epoch);
    Ok(Some(SessionListItem {
        id,
        path: path.to_path_buf(),
        title: title.unwrap_or_else(|| "Untitled session".to_string()),
        updated_at,
    }))
}

fn first_user_text(message: Message) -> Option<String> {
    if message.role != Role::User {
        return None;
    }

    let text = collapse_whitespace(&message.get_all_text());
    (!text.is_empty()).then_some(text)
}

fn parse_timestamp(timestamp: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(timestamp)
        .ok()
        .map(|timestamp| timestamp.with_timezone(&Utc))
}

fn modified_at(path: &Path) -> Option<DateTime<Utc>> {
    fs::metadata(path)
        .ok()
        .and_then(|metadata| metadata.modified().ok())
        .map(DateTime::<Utc>::from)
}

fn epoch() -> DateTime<Utc> {
    DateTime::<Utc>::from(SystemTime::UNIX_EPOCH)
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_sessions_from_first_user_message() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        fs::write(
            tempdir.path().join("session-a.jsonl"),
            r#"{"type":"session","version":3,"id":"session-a","timestamp":"2026-06-08T10:00:00Z","cwd":"/tmp"}"#.to_string()
                + "\n"
                + r#"{"type":"message","id":"m1","parentId":null,"timestamp":"2026-06-08T10:02:00Z","message":{"role":"user","content":"  build   a sessions list  "}}"#
                + "\n",
        )
        .expect("session file should be written");

        let sessions = load_sessions(tempdir.path()).expect("sessions should load");

        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].id, "session-a");
        assert_eq!(sessions[0].title, "build a sessions list");
    }

    #[test]
    fn sorts_sessions_by_last_message_timestamp() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        fs::write(
            tempdir.path().join("older.jsonl"),
            r#"{"type":"message","id":"m1","timestamp":"2026-06-08T10:00:00Z","message":{"role":"user","content":"older"}}"#,
        )
        .expect("older session file should be written");
        fs::write(
            tempdir.path().join("newer.jsonl"),
            r#"{"type":"message","id":"m1","timestamp":"2026-06-08T11:00:00Z","message":{"role":"user","content":"newer"}}"#,
        )
        .expect("newer session file should be written");

        let sessions = load_sessions(tempdir.path()).expect("sessions should load");

        assert_eq!(sessions[0].id, "newer");
        assert_eq!(sessions[1].id, "older");
    }

    #[test]
    fn header_timestamp_is_used_without_messages() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        fs::write(
            tempdir.path().join("header-only.jsonl"),
            r#"{"type":"session","version":3,"id":"header-only","timestamp":"2026-06-08T10:00:00Z","cwd":"/tmp"}"#,
        )
        .expect("session file should be written");

        let session = load_session(&tempdir.path().join("header-only.jsonl"))
            .expect("session should load")
            .expect("session should be present");

        assert_eq!(session.id, "header-only");
        assert_eq!(session.title, "Untitled session");
        assert_eq!(
            session.updated_at,
            DateTime::parse_from_rfc3339("2026-06-08T10:00:00Z")
                .expect("timestamp should parse")
                .with_timezone(&Utc)
        );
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
