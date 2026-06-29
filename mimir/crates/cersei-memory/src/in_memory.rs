//! In-memory memory backend.

use crate::{
    Memory, SessionBranchSummary, SessionCompaction, SessionEntry, SessionFileContextRecord,
    SessionLeafTarget, SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle,
    SessionTranscript,
};
use async_trait::async_trait;
use cersei_types::{CerseiError, MemoryEntry, Message, ModeSelection, Result, Role, SessionInfo};
use std::collections::HashMap;
use std::sync::Arc;

/// In-memory store for tests and short-lived agents.
#[derive(Clone)]
pub struct InMemory {
    store: Arc<parking_lot::Mutex<HashMap<String, SessionTranscript>>>,
    active: Arc<parking_lot::Mutex<HashMap<String, SessionLeafTarget>>>,
}

impl InMemory {
    /// Creates an empty in-memory store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            store: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            active: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        }
    }
}

impl Default for InMemory {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Memory for InMemory {
    fn supports_ordered_transcripts(&self) -> bool {
        true
    }

    async fn store(&self, session_id: &str, messages: &[Message]) -> Result<()> {
        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        let leaf_id = active_leaf.entry_id_or_else(|| transcript.default_leaf_id());
        let active_target = SessionLeafTarget::from_owned(leaf_id.clone());
        let projected = transcript.active_projection(&active_target)?;
        let common_len = projected
            .iter()
            .zip(messages.iter())
            .take_while(|(entry, message)| entry.message == **message)
            .count();
        if common_len == messages.len() {
            return Ok(());
        }
        if common_len < projected.len() {
            return Err(CerseiError::Config(
                "Session store cannot rewrite the active projected transcript".to_string(),
            ));
        }

        let mut parent_id = leaf_id;

        for message in &messages[common_len..] {
            let id = in_memory_entry_id(transcript.entries.len());
            transcript.entries.push(SessionEntry::new_message(
                id.clone(),
                parent_id,
                timestamp(),
                message.clone(),
            ));
            parent_id = Some(id);
        }
        self.active.lock().insert(
            session_id.to_string(),
            SessionLeafTarget::from_owned(parent_id.filter(|id| !id.trim().is_empty())),
        );
        Ok(())
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        self.store.lock().get(session_id).map_or_else(
            || Ok(Vec::new()),
            |transcript| {
                let leaf_id = active_leaf.entry_id_or_else(|| transcript.default_leaf_id());
                transcript.active_model_messages(&SessionLeafTarget::from_owned(leaf_id))
            },
        )
    }

    async fn append_compaction(
        &self,
        session_id: &str,
        compaction: SessionCompaction,
    ) -> Result<String> {
        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        let leaf_id = active_leaf.entry_id_or_else(|| transcript.default_leaf_id());
        let active_path =
            transcript.active_path_entries(&SessionLeafTarget::from_owned(leaf_id.clone()))?;
        let has_kept_boundary = compaction.first_kept_entry_id.as_deref().is_none_or(|id| {
            active_path
                .iter()
                .any(|entry| entry.id() == id && entry.can_start_compaction_suffix())
        });
        if !has_kept_boundary {
            return Err(CerseiError::Config(format!(
                "Compaction firstKeptEntryId '{}' does not reference a message or branch summary on the active path",
                compaction
                    .first_kept_entry_id
                    .as_deref()
                    .unwrap_or_default()
            )));
        }

        let id = in_memory_entry_id(transcript.entries.len());
        transcript.entries.push(SessionEntry::new_compaction(
            id.clone(),
            leaf_id,
            timestamp(),
            compaction,
        ));
        self.active
            .lock()
            .insert(session_id.to_string(), SessionLeafTarget::Entry(id.clone()));
        Ok(id)
    }

    async fn append_file_context(
        &self,
        session_id: &str,
        context: SessionFileContextRecord,
    ) -> Result<String> {
        if context.path.trim().is_empty() {
            return Err(CerseiError::Config(
                "File context path cannot be empty".to_string(),
            ));
        }
        if context.content_fingerprint.trim().is_empty() {
            return Err(CerseiError::Config(
                "File context content fingerprint cannot be empty".to_string(),
            ));
        }
        if context.observed_at.trim().is_empty() {
            return Err(CerseiError::Config(
                "File context observed timestamp cannot be empty".to_string(),
            ));
        }

        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| transcript.default_leaf_id());
        if let Some(parent_id) = parent_id.as_deref() {
            transcript.active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }

        let id = in_memory_entry_id(transcript.entries.len());
        transcript.entries.push(SessionEntry::new_file_context(
            id.clone(),
            parent_id,
            timestamp(),
            context,
        ));
        self.active
            .lock()
            .insert(session_id.to_string(), SessionLeafTarget::Entry(id.clone()));
        Ok(id)
    }

    async fn append_branch_summary(
        &self,
        session_id: &str,
        summary: SessionBranchSummary,
        parent: SessionLeafTarget,
    ) -> Result<String> {
        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let parent_id = parent
            .clone()
            .entry_id_or_else(|| transcript.default_leaf_id());
        if let Some(parent_id) = parent_id.as_deref() {
            transcript.active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }
        transcript.active_path_entries(&SessionLeafTarget::entry(&summary.source_leaf_id))?;
        transcript.active_path_entries(&SessionLeafTarget::from_owned(
            summary.target_leaf_id.clone(),
        ))?;

        let id = in_memory_entry_id(transcript.entries.len());
        transcript.entries.push(SessionEntry::new_branch_summary(
            id.clone(),
            parent_id,
            timestamp(),
            summary,
        ));
        self.active
            .lock()
            .insert(session_id.to_string(), SessionLeafTarget::Entry(id.clone()));
        Ok(id)
    }

    async fn append_mode_selection(
        &self,
        session_id: &str,
        selection: ModeSelection,
    ) -> Result<String> {
        selection
            .validate()
            .map_err(|message| CerseiError::Config(format!("invalid mode selection: {message}")))?;
        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| transcript.default_leaf_id());
        if let Some(parent_id) = parent_id.as_deref() {
            transcript.active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }

        let id = in_memory_entry_id(transcript.entries.len());
        transcript.entries.push(SessionEntry::new_mode_selection(
            id.clone(),
            parent_id,
            timestamp(),
            selection,
        ));
        self.active
            .lock()
            .insert(session_id.to_string(), SessionLeafTarget::Entry(id.clone()));
        Ok(id)
    }

    async fn append_prompt_command(
        &self,
        session_id: &str,
        command: SessionPromptCommand,
    ) -> Result<String> {
        if command.command_id.trim().is_empty() || command.text.trim().is_empty() {
            return Err(CerseiError::Config(
                "Prompt command id and text cannot be empty".to_string(),
            ));
        }

        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| transcript.default_leaf_id());
        if let Some(parent_id) = parent_id.as_deref() {
            transcript.active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }

        let id = in_memory_entry_id(transcript.entries.len());
        transcript.entries.push(SessionEntry::new_prompt_command(
            id.clone(),
            parent_id,
            timestamp(),
            command,
        ));
        self.active
            .lock()
            .insert(session_id.to_string(), SessionLeafTarget::Entry(id.clone()));
        Ok(id)
    }

    async fn append_run_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionRunLifecycle,
    ) -> Result<String> {
        if lifecycle.run_id.trim().is_empty() {
            return Err(CerseiError::Config(
                "Run lifecycle id cannot be empty".to_string(),
            ));
        }

        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| transcript.default_leaf_id());
        if let Some(parent_id) = parent_id.as_deref() {
            transcript.active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }

        let id = in_memory_entry_id(transcript.entries.len());
        transcript.entries.push(SessionEntry::new_run_lifecycle(
            id.clone(),
            parent_id,
            timestamp(),
            lifecycle,
        ));
        self.active
            .lock()
            .insert(session_id.to_string(), SessionLeafTarget::Entry(id.clone()));
        Ok(id)
    }

    async fn append_plan_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionPlanLifecycle,
    ) -> Result<String> {
        if lifecycle.artifact.plan_id.trim().is_empty() {
            return Err(CerseiError::Config(
                "Plan lifecycle artifact id cannot be empty".to_string(),
            ));
        }

        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| transcript.default_leaf_id());
        if let Some(parent_id) = parent_id.as_deref() {
            transcript.active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }

        let id = in_memory_entry_id(transcript.entries.len());
        transcript.entries.push(SessionEntry::new_plan_lifecycle(
            id.clone(),
            parent_id,
            timestamp(),
            lifecycle,
        ));
        self.active
            .lock()
            .insert(session_id.to_string(), SessionLeafTarget::Entry(id.clone()));
        Ok(id)
    }

    async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget> {
        if let Some(target) = self.active.lock().get(session_id).cloned() {
            return Ok(target);
        }
        Ok(SessionLeafTarget::from_owned(
            self.store
                .lock()
                .get(session_id)
                .and_then(SessionTranscript::default_leaf_id),
        ))
    }

    async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        let store = self.store.lock();
        if matches!(target, SessionLeafTarget::Entry(_)) {
            let transcript = store.get(session_id).ok_or_else(|| {
                CerseiError::Config(format!("Session '{session_id}' does not exist"))
            })?;
            transcript.active_path_entries(&target)?;
        }
        drop(store);
        self.active.lock().insert(session_id.to_string(), target);
        Ok(())
    }

    async fn load_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        Ok(self
            .store
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default())
    }

    async fn search(&self, _query: &str, _limit: usize) -> Result<Vec<MemoryEntry>> {
        Ok(Vec::new())
    }

    async fn sessions(&self) -> Result<Vec<SessionInfo>> {
        let store = self.store.lock();
        Ok(store
            .iter()
            .map(|(id, transcript)| {
                let messages = transcript
                    .active_model_messages(&SessionLeafTarget::Default)
                    .unwrap_or_default();
                SessionInfo {
                    id: id.clone(),
                    path: None,
                    cwd: None,
                    created_at: chrono::Utc::now(),
                    updated_at: chrono::Utc::now(),
                    title: messages
                        .iter()
                        .find_map(title_from_message)
                        .unwrap_or_else(|| "Untitled session".to_string()),
                    message_count: messages.len(),
                    model: messages
                        .iter()
                        .rev()
                        .find_map(|message| message.metadata()?.model.clone()),
                }
            })
            .collect())
    }

    async fn delete(&self, session_id: &str) -> Result<()> {
        self.store.lock().remove(session_id);
        self.active.lock().remove(session_id);
        Ok(())
    }
}

fn title_from_message(message: &Message) -> Option<String> {
    if message.role() != Role::User {
        return None;
    }

    let title = message.display_text();
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    (!title.is_empty()).then_some(title)
}

fn in_memory_entry_id(index: usize) -> String {
    format!("entry-{}", index.saturating_add(1))
}

fn timestamp() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn append_compaction_projects_kept_suffix_and_summary() {
        let memory = InMemory::new();
        memory
            .store(
                "session-a",
                &[
                    Message::user("old request"),
                    Message::assistant("kept answer"),
                ],
            )
            .await
            .unwrap();

        memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "first summary".to_string(),
                    first_kept_entry_id: Some("entry-2".to_string()),
                    tokens_before: 50,
                    details: None,
                },
            )
            .await
            .unwrap();

        let projected = memory.load("session-a").await.unwrap();
        let transcript = memory.load_transcript("session-a").await.unwrap();

        assert_eq!(
            projected
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["first summary", "kept answer"]
        );
        assert_eq!(transcript.entries.len(), 3);
    }
}
