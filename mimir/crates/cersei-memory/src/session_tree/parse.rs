//! Parse tree-shaped JSONL session transcripts.

use cersei_types::{CerseiError, Result};

use super::TREE_SESSION_VERSION;
use super::schema::SessionHeader;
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
        let value: serde_json::Value = serde_json::from_str(line)?;
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("session") => {
                if header.is_some() {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has a duplicate session header",
                        line_number.saturating_add(1)
                    )));
                }
                if non_empty_line_count != 1 {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has a session header after entries",
                        line_number.saturating_add(1)
                    )));
                }
                header = Some(serde_json::from_value(value)?);
            }
            Some(
                "message" | "compaction" | "file_context" | "branch_summary" | "mode_selection"
                | "prompt_command" | "run_lifecycle" | "plan_lifecycle" | "active_leaf",
            ) => {
                if header.is_none() {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has an entry before the session header",
                        line_number.saturating_add(1)
                    )));
                }
                entries.push(serde_json::from_value(value)?);
            }
            Some(entry_type) => {
                return Err(CerseiError::Config(format!(
                    "Session transcript line {} has unsupported entry type '{entry_type}'",
                    line_number.saturating_add(1)
                )));
            }
            None => {
                return Err(CerseiError::Config(format!(
                    "Session transcript line {} is missing a typed entry kind",
                    line_number.saturating_add(1)
                )));
            }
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
