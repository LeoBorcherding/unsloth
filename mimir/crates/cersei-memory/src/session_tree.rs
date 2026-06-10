//! Tree-shaped session transcript types.

use cersei_types::{CerseiError, Message, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

pub(crate) const TREE_SESSION_VERSION: u8 = 3;

/// A tree-shaped session transcript.
#[derive(Debug, Clone, Default)]
pub struct SessionTranscript {
    pub header: Option<SessionHeader>,
    pub messages: Vec<SessionMessageEntry>,
    pub path: Option<PathBuf>,
}

impl SessionTranscript {
    /// Returns the default active leaf for this transcript.
    #[must_use]
    pub fn default_leaf_id(&self) -> Option<String> {
        self.messages
            .last()
            .map(|entry| entry.id.as_str())
            .filter(|id| !id.trim().is_empty())
            .map(ToString::to_string)
    }

    /// Returns entries on the root-to-leaf path.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected leaf or one of its ancestors is absent.
    pub fn active_path_entries(&self, leaf_id: Option<&str>) -> Result<Vec<&SessionMessageEntry>> {
        let Some(leaf_id) = leaf_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .or_else(|| self.messages.last().map(|entry| entry.id.as_str()))
        else {
            return Ok(Vec::new());
        };

        let by_id = self
            .messages
            .iter()
            .map(|entry| (entry.id.as_str(), entry))
            .collect::<HashMap<_, _>>();
        let mut path = Vec::new();
        let mut current_id = Some(leaf_id);
        let mut seen = HashSet::new();

        while let Some(id) = current_id {
            if !seen.insert(id.to_string()) {
                return Err(CerseiError::Config(format!(
                    "Session branch contains a parent cycle at '{id}'"
                )));
            }
            let entry = by_id.get(id).copied().ok_or_else(|| {
                CerseiError::Config(format!("Session branch references missing entry '{id}'"))
            })?;
            path.push(entry);
            current_id = entry.parent_id.as_deref();
        }

        path.reverse();
        Ok(path)
    }
}

/// Header metadata for a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionHeader {
    #[serde(rename = "type")]
    pub(crate) entry_type: String,
    pub version: u8,
    pub id: String,
    pub timestamp: String,
    pub cwd: String,
}

/// A message entry in a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMessageEntry {
    #[serde(rename = "type")]
    pub(crate) entry_type: String,
    pub id: String,
    #[serde(rename = "parentId")]
    pub parent_id: Option<String>,
    pub timestamp: String,
    pub message: Message,
}

pub(crate) fn parse_tree(content: &str) -> Result<SessionTranscript> {
    let mut header = None;
    let mut messages = Vec::new();

    for line in content.lines().filter(|line| !line.trim().is_empty()) {
        let value: serde_json::Value = serde_json::from_str(line)?;
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("session") => {
                header = Some(serde_json::from_value(value)?);
            }
            Some("message") => {
                messages.push(serde_json::from_value(value)?);
            }
            _ => {}
        }
    }

    Ok(SessionTranscript {
        header,
        messages,
        path: None,
    })
}
