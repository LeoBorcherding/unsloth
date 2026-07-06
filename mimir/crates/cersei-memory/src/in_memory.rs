//! In-memory session store.

use crate::{
    SessionAppendItem, SessionAppendParent, SessionAppendResult, SessionCheckpointError,
    SessionCheckpointOutcome, SessionCheckpointResult, SessionEntry, SessionFileContextRecord,
    SessionLeafTarget, SessionMoveOutcome, SessionProjectionSnapshot, SessionSelection,
    SessionStore, SessionTranscript, SessionTreeSnapshot,
    append::{append_error, build_append_entries},
};
use async_trait::async_trait;
use cersei_types::{CerseiError, Message, Result, Role, SessionInfo};
use std::collections::HashMap;
use std::sync::Arc;

/// In-memory store for tests and short-lived agents.
#[derive(Clone)]
pub struct InMemorySessionStore {
    store: Arc<parking_lot::Mutex<HashMap<String, SessionTranscript>>>,
    active: Arc<parking_lot::Mutex<HashMap<String, SessionLeafTarget>>>,
    generation: Arc<parking_lot::Mutex<HashMap<String, u64>>>,
}

impl InMemorySessionStore {
    /// Creates an empty in-memory store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            store: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            active: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            generation: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        }
    }

    /// Checkpoint messages and file context records for a session.
    ///
    /// # Errors
    /// Returns an error if an entry is invalid or the checkpoint can only partially persist.
    #[expect(
        clippy::unused_async,
        reason = "in-session store mirrors the async SessionStore API used by production backends"
    )]
    pub async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        let mut appended_messages = 0usize;
        let mut appended_file_contexts = 0usize;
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
        let projected = transcript
            .active_projection(&active_target)
            .map_err(|source| checkpoint_error(0, 0, source))?;
        let common_len = projected
            .iter()
            .zip(messages.iter())
            .take_while(|(entry, message)| entry.message == **message)
            .count();
        if common_len < projected.len() {
            return Err(checkpoint_error(
                0,
                0,
                CerseiError::Config(
                    "Session checkpoint cannot rewrite the active projected transcript".to_string(),
                ),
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
            appended_messages = appended_messages.saturating_add(1);
        }

        for context in file_contexts {
            if let Err(source) = validate_file_context_record(context) {
                self.active.lock().insert(
                    session_id.to_string(),
                    SessionLeafTarget::from_owned(parent_id.filter(|id| !id.trim().is_empty())),
                );
                return Err(checkpoint_error(
                    appended_messages,
                    appended_file_contexts,
                    source,
                ));
            }
            let id = in_memory_entry_id(transcript.entries.len());
            transcript.entries.push(SessionEntry::new_file_context(
                id.clone(),
                parent_id,
                timestamp(),
                context.clone(),
            ));
            parent_id = Some(id);
            appended_file_contexts = appended_file_contexts.saturating_add(1);
        }

        self.active.lock().insert(
            session_id.to_string(),
            SessionLeafTarget::from_owned(parent_id.filter(|id| !id.trim().is_empty())),
        );
        self.increment_generation(session_id);
        Ok(SessionCheckpointOutcome {
            appended_messages,
            appended_file_contexts,
        })
    }

    fn session_generation(&self, session_id: &str) -> u64 {
        self.generation
            .lock()
            .get(session_id)
            .copied()
            .unwrap_or_default()
    }

    fn increment_generation(&self, session_id: &str) -> u64 {
        let mut generation = self.generation.lock();
        let value = generation
            .entry(session_id.to_string())
            .and_modify(|value| *value = value.saturating_add(1))
            .or_insert(1);
        *value
    }

    fn active_target_for_transcript(
        &self,
        session_id: &str,
        transcript: &SessionTranscript,
    ) -> SessionLeafTarget {
        self.active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_else(|| SessionLeafTarget::from_owned(transcript.default_leaf_id()))
    }

    /// Load the full in-memory transcript for tests/debug readback.
    ///
    /// # Errors
    /// This backend stores already-validated entries and currently cannot fail.
    pub fn load_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        Ok(self
            .store
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default())
    }
}

impl Default for InMemorySessionStore {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl SessionStore for InMemorySessionStore {
    async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        InMemorySessionStore::checkpoint(self, session_id, messages, file_contexts).await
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

    async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        entries: &[SessionAppendItem],
    ) -> SessionAppendResult {
        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let active_leaf = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default();
        let mut next_index = transcript.entries.len();
        let appended = build_append_entries(
            transcript,
            active_leaf,
            parent,
            entries,
            || {
                let id = in_memory_entry_id(next_index);
                next_index = next_index.saturating_add(1);
                id
            },
            timestamp,
        )
        .map_err(|source| append_error(0, Vec::new(), source))?;
        let entry_ids = appended
            .iter()
            .map(|entry| entry.id().to_string())
            .collect::<Vec<_>>();
        transcript.entries.extend(appended);
        if let Some(id) = entry_ids.last() {
            self.active
                .lock()
                .insert(session_id.to_string(), SessionLeafTarget::Entry(id.clone()));
            self.increment_generation(session_id);
        }
        Ok(crate::SessionAppendOutcome { entry_ids })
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

    async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionTreeSnapshot>> {
        let transcript = self.load_transcript(session_id)?;
        let active_leaf = normalize_target(&transcript, &active_leaf)?;
        Ok(Arc::new(SessionTreeSnapshot::from_transcript(
            session_id.to_string(),
            self.session_generation(session_id),
            &transcript,
            active_leaf,
        )?))
    }

    async fn project_session(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        let transcript = self.load_transcript(session_id)?;
        let active_leaf = normalize_target(&transcript, &active_leaf)?;
        Ok(Arc::new(SessionProjectionSnapshot::from_transcript(
            session_id.to_string(),
            self.session_generation(session_id),
            &transcript,
            active_leaf,
        )?))
    }

    async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<crate::SessionBranchSummary>,
    ) -> Result<SessionMoveOutcome> {
        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let normalized_leaf = normalize_target(transcript, &new_leaf)?;
        let current_leaf = self.active_target_for_transcript(session_id, transcript);
        let summary = summary.filter(|summary| !summary.summary.trim().is_empty());
        let changed = current_leaf != normalized_leaf || summary.is_some();
        if changed {
            let summary_parent_id = normalized_leaf.resolved_entry_id(transcript);
            let active_id = in_memory_entry_id(transcript.entries.len());
            transcript.entries.push(SessionEntry::new_active_leaf(
                active_id,
                timestamp(),
                summary_parent_id.clone(),
            ));
            self.active
                .lock()
                .insert(session_id.to_string(), normalized_leaf.clone());

            if let Some(summary) = summary {
                let id = in_memory_entry_id(transcript.entries.len());
                let summary_entry = SessionEntry::new_branch_summary(
                    id.clone(),
                    summary_parent_id,
                    timestamp(),
                    summary,
                );
                transcript.entries.push(summary_entry);
                self.active
                    .lock()
                    .insert(session_id.to_string(), SessionLeafTarget::Entry(id));
            }
            self.increment_generation(session_id);
        }
        let active_leaf = self.active_target_for_transcript(session_id, transcript);
        let generation = self.session_generation(session_id);
        let projection = Arc::new(SessionProjectionSnapshot::from_transcript(
            session_id.to_string(),
            generation,
            transcript,
            active_leaf,
        )?);
        Ok(SessionMoveOutcome {
            changed,
            projection,
        })
    }

    async fn resolve_session_selection(
        &self,
        session_id: &str,
        selected_entry_id: &str,
    ) -> Result<SessionSelection> {
        let store = self.store.lock();
        let transcript = store
            .get(session_id)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' does not exist")))?;
        let entry = transcript
            .entries
            .iter()
            .find(|entry| entry.id() == selected_entry_id)
            .ok_or_else(|| {
                CerseiError::Config(format!(
                    "Session tree selection references missing entry '{selected_entry_id}'"
                ))
            })?;
        if let Some(editor_text) = entry.user_prompt_text() {
            return Ok(SessionSelection {
                target_leaf: SessionLeafTarget::from_entry_id(
                    entry.parent_id().map(ToString::to_string),
                ),
                editor_text: Some(editor_text),
            });
        }
        if let Some(selection) = prompt_command_ancestor_selection(transcript, entry) {
            return Ok(selection);
        }

        Ok(SessionSelection {
            target_leaf: SessionLeafTarget::Entry(entry.id().to_string()),
            editor_text: None,
        })
    }

    async fn abandoned_branch_messages(
        &self,
        session_id: &str,
        from_leaf_id: &str,
        to_target: SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        let store = self.store.lock();
        let transcript = store
            .get(session_id)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' does not exist")))?;
        transcript.abandoned_branch_messages(from_leaf_id, &to_target)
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
        self.generation.lock().remove(session_id);
        Ok(())
    }
}

fn prompt_command_ancestor_selection(
    transcript: &SessionTranscript,
    entry: &SessionEntry,
) -> Option<SessionSelection> {
    let mut current = Some(entry);
    while let Some(entry) = current {
        if let Some(command) = entry.prompt_command()
            && matches!(
                command.status,
                crate::PromptCommandStatus::Queued | crate::PromptCommandStatus::Started
            )
        {
            let target_parent_id = entry.parent_id().and_then(|parent_id| {
                let parent = transcript
                    .entries
                    .iter()
                    .find(|ancestor| ancestor.id() == parent_id)?;
                if parent.user_prompt_text().is_some() {
                    parent.parent_id()
                } else {
                    Some(parent_id)
                }
            });

            return Some(SessionSelection {
                target_leaf: SessionLeafTarget::from_entry_id(
                    target_parent_id.map(ToString::to_string),
                ),
                editor_text: Some(command.text.clone()),
            });
        }
        current = entry.parent_id().and_then(|parent_id| {
            transcript
                .entries
                .iter()
                .find(|ancestor| ancestor.id() == parent_id)
        });
    }
    None
}

fn normalize_target(
    transcript: &SessionTranscript,
    target: &SessionLeafTarget,
) -> Result<SessionLeafTarget> {
    let path = transcript.active_path_entries(target)?;
    Ok(SessionLeafTarget::from_path(
        path.last().map(|entry| entry.id()),
    ))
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

fn checkpoint_error(
    appended_messages: usize,
    appended_file_contexts: usize,
    source: CerseiError,
) -> SessionCheckpointError {
    SessionCheckpointError {
        appended_messages,
        appended_file_contexts,
        source,
    }
}

fn validate_file_context_record(context: &SessionFileContextRecord) -> Result<()> {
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PromptCommandStatus, SessionCompaction, SessionPromptCommand};

    #[tokio::test]
    async fn started_prompt_command_selection_rewinds_to_prompt_parent() {
        let memory = InMemorySessionStore::new();
        memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("rewrite this")),
                    SessionAppendItem::PromptCommand(SessionPromptCommand {
                        command_id: "prompt-1".to_string(),
                        status: PromptCommandStatus::Started,
                        text: "rewrite this".to_string(),
                        references: Vec::new(),
                        skills: Vec::new(),
                        images: Vec::new(),
                        prompt_intent: cersei_types::PromptIntent::Fresh,
                        task_intent: cersei_types::TaskIntent::AutoRoute,
                    }),
                ],
            )
            .await
            .unwrap();

        let selection = memory
            .resolve_session_selection("session-a", "entry-2")
            .await
            .unwrap();

        assert_eq!(selection.target_leaf, SessionLeafTarget::Root);
        assert_eq!(selection.editor_text.as_deref(), Some("rewrite this"));
    }

    #[tokio::test]
    async fn append_compaction_projects_kept_suffix_and_summary() {
        let memory = InMemorySessionStore::new();
        memory
            .checkpoint(
                "session-a",
                &[
                    Message::user("old request"),
                    Message::assistant("kept answer"),
                ],
                &[],
            )
            .await
            .unwrap();

        memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Compaction(SessionCompaction {
                    summary: "first summary".to_string(),
                    first_kept_entry_id: Some("entry-2".to_string()),
                    tokens_before: 50,
                    details: None,
                })],
            )
            .await
            .unwrap();

        let projected = memory.load("session-a").await.unwrap();
        let transcript = memory.load_transcript("session-a").unwrap();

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
