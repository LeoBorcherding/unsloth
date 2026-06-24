//! In-memory memory backend.

use crate::{Memory, SessionCompaction, SessionEntry, SessionTranscript};
use async_trait::async_trait;
use cersei_types::{CerseiError, MemoryEntry, Message, Result, Role, SessionInfo};
use std::collections::HashMap;
use std::sync::Arc;

/// In-memory store for tests and short-lived agents.
#[derive(Clone)]
pub struct InMemory {
    store: Arc<parking_lot::Mutex<HashMap<String, SessionTranscript>>>,
}

impl InMemory {
    /// Creates an empty in-memory store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            store: Arc::new(parking_lot::Mutex::new(HashMap::new())),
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
    async fn store(&self, session_id: &str, messages: &[Message]) -> Result<()> {
        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let projected = transcript.active_projection(None)?;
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

        let mut parent_id = transcript.default_leaf_id();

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
        Ok(())
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        self.store.lock().get(session_id).map_or_else(
            || Ok(Vec::new()),
            |transcript| transcript.active_model_messages(None),
        )
    }

    async fn append_compaction(
        &self,
        session_id: &str,
        compaction: SessionCompaction,
    ) -> Result<String> {
        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_path = transcript.active_path_entries(None)?;
        if !active_path
            .iter()
            .any(|entry| entry.id() == compaction.first_kept_entry_id && entry.message().is_some())
        {
            return Err(CerseiError::Config(format!(
                "Compaction firstKeptEntryId '{}' does not reference a message on the active path",
                compaction.first_kept_entry_id
            )));
        }

        let id = in_memory_entry_id(transcript.entries.len());
        transcript.entries.push(SessionEntry::new_compaction(
            id.clone(),
            transcript.default_leaf_id(),
            timestamp(),
            compaction,
        ));
        Ok(id)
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
                let messages = transcript.active_model_messages(None).unwrap_or_default();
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
                    first_kept_entry_id: "entry-2".to_string(),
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
