//! Session branch transcript operations.

use cersei_types::{CerseiError, Message, Result};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use super::leaf::SessionLeafTarget;
use super::projection::{ProjectedMessage, ProjectedSessionEntry, project_entries};
use super::schema::{SessionEntry, SessionHeader};

/// A tree-shaped session transcript.
#[derive(Debug, Clone, Default)]
pub struct SessionTranscript {
    pub header: Option<SessionHeader>,
    pub entries: Vec<SessionEntry>,
    pub path: Option<PathBuf>,
}

impl SessionTranscript {
    /// Returns the default active leaf for this transcript.
    #[must_use]
    pub fn default_leaf_id(&self) -> Option<String> {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.is_branch_entry())
            .map(SessionEntry::id)
            .filter(|id| !id.trim().is_empty())
            .map(ToString::to_string)
    }

    /// Returns the current active leaf, or the default branch leaf.
    #[must_use]
    pub fn active_leaf_target(&self) -> SessionLeafTarget {
        let Some((index, target)) = self
            .entries
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, entry)| entry.active_leaf_target().map(|target| (index, target)))
        else {
            return SessionLeafTarget::from_owned(self.default_leaf_id());
        };

        self.latest_descendant_after_active_leaf(index, &target)
            .map(SessionLeafTarget::Entry)
            .unwrap_or(target)
    }

    fn latest_descendant_after_active_leaf(
        &self,
        active_leaf_index: usize,
        target: &SessionLeafTarget,
    ) -> Option<String> {
        let mut active_ids = HashSet::new();
        if let Some(id) = target.resolved_entry_id(self) {
            active_ids.insert(id);
        }

        let mut latest = None;
        for entry in self
            .entries
            .iter()
            .skip(active_leaf_index.saturating_add(1))
        {
            if !entry.is_branch_entry() {
                continue;
            }

            let extends_active_branch = match entry.parent_id() {
                Some(parent_id) => active_ids.contains(parent_id),
                None => matches!(target, SessionLeafTarget::Root),
            };
            if extends_active_branch {
                active_ids.insert(entry.id().to_string());
                latest = Some(entry.id().to_string());
            }
        }
        latest
    }

    /// Returns entries on the root-to-leaf path.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected leaf or one of its ancestors is absent.
    pub fn active_path_entries(&self, target: &SessionLeafTarget) -> Result<Vec<&SessionEntry>> {
        let Some(leaf_id) = target.resolved_entry_id(self) else {
            return Ok(Vec::new());
        };

        let mut by_id = HashMap::new();
        for entry in &self.entries {
            if !entry.is_branch_entry() {
                continue;
            }
            if by_id.insert(entry.id(), entry).is_some() {
                return Err(CerseiError::Config(format!(
                    "Session transcript contains duplicate entry id '{}'",
                    entry.id()
                )));
            }
        }
        let mut path = Vec::new();
        let mut current_id = Some(leaf_id.as_str());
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
            current_id = entry.parent_id();
        }

        path.reverse();
        Ok(path)
    }

    /// Returns active entries projected into model messages.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_model_messages(&self, target: &SessionLeafTarget) -> Result<Vec<Message>> {
        Ok(self
            .active_projection(target)?
            .into_iter()
            .map(|projected| projected.message)
            .collect())
    }

    /// Returns active projected model messages with their source entry ids.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_projection(&self, target: &SessionLeafTarget) -> Result<Vec<ProjectedMessage>> {
        Ok(self
            .active_projected_entries(target)?
            .into_iter()
            .map(ProjectedSessionEntry::into_message)
            .collect())
    }

    /// Returns active projected entries with compactions preserved as entries.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_projected_entries(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Vec<ProjectedSessionEntry>> {
        let path = self.active_path_entries(target)?;
        project_entries(&path)
    }

    /// Returns model messages from the branch segment being abandoned.
    ///
    /// The segment starts after the common ancestor of `from_leaf_id` and
    /// `to_leaf_id` and ends at `from_leaf_id`.
    ///
    /// # Errors
    ///
    /// Returns an error if either leaf id is invalid.
    pub fn abandoned_branch_messages(
        &self,
        from_leaf_id: &str,
        to_target: &SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        let from_projection =
            self.active_projection(&SessionLeafTarget::Entry(from_leaf_id.to_string()))?;
        let to_projection = self.active_projection(to_target)?;
        let common_len = from_projection
            .iter()
            .zip(to_projection.iter())
            .take_while(|(left, right)| left.entry_id == right.entry_id)
            .count();
        Ok(from_projection[common_len..]
            .iter()
            .map(|entry| entry.message.clone())
            .collect())
    }
}
