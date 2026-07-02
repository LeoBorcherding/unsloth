//! Parse tree-shaped JSONL session transcripts.

use cersei_types::{CerseiError, Result};

use super::TREE_SESSION_VERSION;
use super::schema::{SessionEntry, SessionHeader};
use super::transcript::SessionTranscript;
use super::validate::validate_canonical_transcript;

pub(crate) fn parse_tree(content: &str) -> Result<SessionTranscript> {
    let mut header: Option<SessionHeader> = None;
    let mut entries = Vec::new();
    let mut non_empty_line_count = 0usize;

    for (line_number, line) in content
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
    {
        non_empty_line_count += 1;
        if non_empty_line_count == 1 {
            header = Some(parse_header_line(line, line_number.saturating_add(1))?);
        } else {
            if header.is_none() {
                return Err(CerseiError::Config(format!(
                    "Session transcript line {} has an entry before the session header",
                    line_number.saturating_add(1)
                )));
            }
            entries.push(parse_entry_line(line, line_number.saturating_add(1))?);
        }
    }

    if non_empty_line_count == 0 {
        return Err(CerseiError::Config(
            "Session transcript is empty".to_string(),
        ));
    }

    let header_ref = header.as_ref().ok_or_else(|| {
        CerseiError::Config("Session transcript entries require a session header".to_string())
    })?;
    if header_ref.entry_type != "session" {
        return Err(CerseiError::Config(format!(
            "Session transcript header has unsupported type '{}'",
            header_ref.entry_type
        )));
    }
    if header_ref.id.trim().is_empty() {
        return Err(CerseiError::Config(
            "Session transcript header id is empty".to_string(),
        ));
    }
    if header_ref.version != TREE_SESSION_VERSION {
        return Err(CerseiError::Config(format!(
            "Session transcript version {} is not supported",
            header_ref.version
        )));
    }

    let transcript = SessionTranscript {
        header,
        entries,
        path: None,
    };
    validate_canonical_transcript(&transcript)?;
    Ok(transcript)
}

fn parse_header_line(line: &str, line_number: usize) -> Result<SessionHeader> {
    let header = match serde_json::from_str::<SessionHeader>(line) {
        Ok(header) => header,
        Err(source) => {
            return Err(header_parse_error(line, line_number, &source));
        }
    };
    if header.entry_type != "session" {
        return Err(CerseiError::Config(format!(
            "Session transcript line {line_number} has an invalid session header"
        )));
    }
    Ok(header)
}

fn header_parse_error(line: &str, line_number: usize, source: &serde_json::Error) -> CerseiError {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
        return CerseiError::Config(format!(
            "Session transcript line {line_number} is not valid JSON: {source}"
        ));
    };
    match value.get("type").and_then(serde_json::Value::as_str) {
        Some("session") => CerseiError::Config(format!(
            "Session transcript line {line_number} has an invalid session header: {source}"
        )),
        Some(_) => CerseiError::Config(format!(
            "Session transcript line {line_number} has an entry before the session header"
        )),
        None => CerseiError::Config(format!(
            "Session transcript line {line_number} is missing a typed entry kind"
        )),
    }
}

fn parse_entry_line(line: &str, line_number: usize) -> Result<SessionEntry> {
    match serde_json::from_str::<SessionEntry>(line) {
        Ok(entry) => Ok(entry),
        Err(source) => Err(entry_parse_error(line, line_number, &source)),
    }
}

fn entry_parse_error(line: &str, line_number: usize, source: &serde_json::Error) -> CerseiError {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
        return CerseiError::Config(format!(
            "Session transcript line {line_number} is not valid JSON: {source}"
        ));
    };
    match value.get("type").and_then(serde_json::Value::as_str) {
        Some("session") => CerseiError::Config(format!(
            "Session transcript line {line_number} has a duplicate session header"
        )),
        Some(entry_type) => CerseiError::Config(format!(
            "Session transcript line {line_number} has unsupported or invalid entry type \
             '{entry_type}': {source}"
        )),
        None => CerseiError::Config(format!(
            "Session transcript line {line_number} is missing a typed entry kind"
        )),
    }
}
