//! In-memory memory backend.

use crate::Memory;
use async_trait::async_trait;
use cersei_types::{MemoryEntry, Message, Result, Role, SessionInfo};
use std::collections::HashMap;
use std::sync::Arc;

/// In-memory store for tests and short-lived agents.
pub struct InMemory {
    store: Arc<parking_lot::Mutex<HashMap<String, Vec<Message>>>>,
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
        self.store
            .lock()
            .insert(session_id.to_string(), messages.to_vec());
        Ok(())
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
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
            .map(|(id, messages)| SessionInfo {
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

    let title = message.get_all_text();
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    (!title.is_empty()).then_some(title)
}
