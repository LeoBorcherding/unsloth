//! Shared lightweight session header and summary parsing primitives.

use cersei_types::{CerseiError, Result};

use super::{SessionHeader, TREE_SESSION_VERSION};

pub(crate) fn parse_header_line(line: &str, line_number: usize) -> Result<SessionHeader> {
    let header = serde_json::from_str::<SessionHeader>(line)
        .map_err(|source| header_parse_error(line, line_number, &source))?;
    validate_header(&header, line_number)?;
    Ok(header)
}

pub(crate) fn validate_header(header: &SessionHeader, line_number: usize) -> Result<()> {
    if header.entry_type != "session" {
        return Err(CerseiError::Config(format!(
            "Session transcript line {line_number} has unsupported header type '{}'",
            header.entry_type
        )));
    }
    if header.version != TREE_SESSION_VERSION {
        return Err(CerseiError::Config(format!(
            "Session transcript version {} is not supported; expected Mimir version {TREE_SESSION_VERSION}",
            header.version
        )));
    }
    if header.id.trim().is_empty() {
        return Err(CerseiError::Config(
            "Session transcript header id is empty".to_string(),
        ));
    }
    if header.timestamp.trim().is_empty() {
        return Err(CerseiError::Config(
            "Session transcript header timestamp is empty".to_string(),
        ));
    }
    if let Some(origin) = &header.origin
        && (origin.session_id.trim().is_empty() || origin.entry_id.trim().is_empty())
    {
        return Err(CerseiError::Config(
            "Session transcript fork origin contains an empty sessionId or entryId".to_string(),
        ));
    }
    Ok(())
}

fn header_parse_error(line: &str, line_number: usize, source: &serde_json::Error) -> CerseiError {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
        return CerseiError::Config(format!(
            "Session transcript line {line_number} is not valid JSON: {source}"
        ));
    };
    match value.get("type").and_then(serde_json::Value::as_str) {
        Some("session") if value.get("parentSession").is_some() => CerseiError::Config(format!(
            "Session transcript line {line_number} uses the foreign legacy session format"
        )),
        Some("session") => CerseiError::Config(format!(
            "Session transcript line {line_number} has an invalid Mimir session header: {source}"
        )),
        Some(_) => CerseiError::Config(format!(
            "Session transcript line {line_number} has an entry before the session header"
        )),
        None => CerseiError::Config(format!(
            "Session transcript line {line_number} is missing a typed entry kind"
        )),
    }
}
