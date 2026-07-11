//! In-memory session store.

use crate::{
    CompressionIntentStatus, SessionAppendItem, SessionAppendParent, SessionAppendResult,
    SessionCheckpointError, SessionCheckpointOutcome, SessionCheckpointResult,
    SessionCompressionIntent, SessionCompressionIntentTransitionOutcome, SessionEntry,
    SessionFileContextRecord, SessionLeafTarget, SessionListing, SessionMoveOutcome,
    SessionProjectionSnapshot, SessionRevision, SessionRevisionAppendOutcome, SessionRevisionLeaf,
    SessionSelection, SessionStore, SessionTranscript, SessionTreeSnapshot,
    append::{
        append_error, build_append_entries, reject_unconditional_queued_intents,
        validate_queued_intent_revision,
    },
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
    critical: Arc<parking_lot::Mutex<()>>,
}

impl InMemorySessionStore {
    /// Creates an empty in-memory store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            store: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            active: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            critical: Arc::new(parking_lot::Mutex::new(())),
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
        let _critical = self.critical.lock();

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
        let active_target = transcript
            .normalize_target(&active_leaf)
            .map_err(|source| checkpoint_error(0, 0, source))?;
        let leaf_id = transcript.resolved_entry_id(&active_target);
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
        Ok(SessionCheckpointOutcome {
            appended_messages,
            appended_file_contexts,
        })
    }

    fn transcript_generation(transcript: &SessionTranscript) -> u64 {
        u64::try_from(transcript.entries.len()).unwrap_or(u64::MAX)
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

    fn current_revision_locked(&self, session_id: &str) -> Result<SessionRevision> {
        let store = self.store.lock();
        let empty = SessionTranscript::default();
        let transcript = store.get(session_id).unwrap_or(&empty);
        let target = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_else(|| SessionLeafTarget::from_owned(transcript.default_leaf_id()));
        let active_leaf = transcript.normalize_target(&target)?;
        Ok(SessionRevision::new(
            Self::transcript_generation(transcript),
            SessionRevisionLeaf::from_normalized_target(active_leaf),
        ))
    }

    fn append_entries_locked(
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
        }
        Ok(crate::SessionAppendOutcome { entry_ids })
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
                let active_leaf = transcript.normalize_target(&active_leaf)?;
                transcript.active_model_messages(&active_leaf)
            },
        )
    }

    async fn session_entries(&self, session_id: &str) -> Result<Vec<SessionEntry>> {
        Ok(self
            .store
            .lock()
            .get(session_id)
            .map(|transcript| transcript.entries.clone())
            .unwrap_or_default())
    }

    async fn delete_session(&self, session_id: &str) -> Result<()> {
        let _critical = self.critical.lock();
        self.store.lock().remove(session_id);
        self.active.lock().remove(session_id);
        Ok(())
    }

    async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        entries: &[SessionAppendItem],
    ) -> SessionAppendResult {
        let _critical = self.critical.lock();
        reject_unconditional_queued_intents(entries)
            .map_err(|source| append_error(0, Vec::new(), source))?;

        self.append_entries_locked(session_id, parent, entries)
    }

    async fn append_entries_if_revision(
        &self,
        session_id: &str,
        expected: &SessionRevision,
        entries: &[SessionAppendItem],
    ) -> std::result::Result<SessionRevisionAppendOutcome, crate::SessionAppendError> {
        let _critical = self.critical.lock();

        validate_queued_intent_revision(expected, entries)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let current = self
            .current_revision_locked(session_id)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        if &current != expected {
            return Ok(SessionRevisionAppendOutcome::Stale { current });
        }
        self.append_entries_locked(session_id, SessionAppendParent::Active, entries)
            .map(SessionRevisionAppendOutcome::Appended)
    }

    async fn terminalize_compression_intent(
        &self,
        session_id: &str,
        terminal: &SessionCompressionIntent,
    ) -> std::result::Result<SessionCompressionIntentTransitionOutcome, crate::SessionAppendError>
    {
        let _critical = self.critical.lock();
        if !terminal.status.is_terminal() {
            return Err(append_error(
                0,
                Vec::new(),
                CerseiError::Config(
                    "Compression intent terminalization requires a terminal status".to_string(),
                ),
            ));
        }
        let status = {
            let store = self.store.lock();
            let empty = SessionTranscript::default();
            let transcript = store.get(session_id).unwrap_or(&empty);
            let target = self.active_target_for_transcript(session_id, transcript);
            transcript
                .active_path_entries(&target)
                .map_err(|source| append_error(0, Vec::new(), source))?
                .into_iter()
                .filter_map(SessionEntry::compression_intent)
                .filter(|intent| intent.intent_id == terminal.intent_id)
                .map(|intent| intent.status)
                .next_back()
        };
        match status {
            Some(CompressionIntentStatus::Queued) => self
                .append_entries_locked(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::CompressionIntent(terminal.clone())],
                )
                .map(SessionCompressionIntentTransitionOutcome::Appended),
            Some(status) => Ok(SessionCompressionIntentTransitionOutcome::AlreadyResolved(
                status,
            )),
            None => Ok(SessionCompressionIntentTransitionOutcome::NotActive),
        }
    }

    async fn session_revision(&self, session_id: &str) -> Result<SessionRevision> {
        let _critical = self.critical.lock();
        self.current_revision_locked(session_id)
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
        let _critical = self.critical.lock();

        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let normalized = transcript.normalize_target(&target)?;
        let current = self
            .active
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_else(|| SessionLeafTarget::from_owned(transcript.default_leaf_id()));
        let current = transcript.normalize_target(&current)?;
        if current != normalized {
            let parent_id = transcript.resolved_entry_id(&normalized);
            let id = in_memory_entry_id(transcript.entries.len());
            transcript
                .entries
                .push(SessionEntry::new_active_leaf(id, timestamp(), parent_id));
            self.active
                .lock()
                .insert(session_id.to_string(), normalized);
        }
        Ok(())
    }

    async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionTreeSnapshot>> {
        let transcript = self.load_transcript(session_id)?;
        let active_leaf = transcript.normalize_target(&active_leaf)?;
        Ok(Arc::new(SessionTreeSnapshot::from_transcript(
            session_id.to_string(),
            Self::transcript_generation(&transcript),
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
        let active_leaf = transcript.normalize_target(&active_leaf)?;
        Ok(Arc::new(SessionProjectionSnapshot::from_transcript(
            session_id.to_string(),
            Self::transcript_generation(&transcript),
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
        let _critical = self.critical.lock();

        let mut store = self.store.lock();
        let transcript = store.entry(session_id.to_string()).or_default();
        let normalized_leaf = transcript.normalize_target(&new_leaf)?;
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
        }
        let active_leaf = self.active_target_for_transcript(session_id, transcript);
        let generation = Self::transcript_generation(transcript);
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

    async fn sessions(&self) -> Result<SessionListing> {
        let store = self.store.lock();
        let sessions = store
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
            .collect();
        Ok(SessionListing {
            sessions,
            diagnostics: Vec::new(),
        })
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
    use crate::{
        JsonlSessionStore, PromptCommandStatus, SessionCompaction, SessionCompressionIntent,
        SessionFileContextSource, SessionPromptCommand,
    };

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
                        subagents: Vec::new(),
                        subagent_completions: Vec::new(),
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

    #[tokio::test]
    async fn conditional_append_normalizes_root_and_entry_revisions() {
        let memory = InMemorySessionStore::new();
        let root = memory.session_revision("session-a").await.unwrap();
        assert_eq!(root, SessionRevision::new(0, SessionRevisionLeaf::Root));

        let empty = memory
            .append_entries_if_revision("session-a", &root, &[])
            .await
            .unwrap();
        assert_eq!(
            empty,
            SessionRevisionAppendOutcome::Appended(crate::SessionAppendOutcome::default())
        );
        assert_eq!(memory.session_revision("session-a").await.unwrap(), root);

        let appended = memory
            .append_entries_if_revision(
                "session-a",
                &root,
                &[SessionAppendItem::Message(Message::user("hello"))],
            )
            .await
            .unwrap();
        let SessionRevisionAppendOutcome::Appended(outcome) = appended else {
            panic!("fresh root revision should append");
        };
        let current = memory.session_revision("session-a").await.unwrap();
        assert_eq!(
            current.active_leaf,
            SessionRevisionLeaf::entry(outcome.entry_ids[0].clone())
        );
        let projection = memory
            .project_session("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();
        assert_eq!(projection.revision(), current);
    }

    #[tokio::test]
    async fn conditional_append_rejects_generation_and_leaf_changes() {
        let memory = InMemorySessionStore::new();
        let first = memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("first"))],
            )
            .await
            .unwrap()
            .entry_ids
            .remove(0);
        let second = memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant("second"))],
            )
            .await
            .unwrap()
            .entry_ids
            .remove(0);
        let expected = memory.session_revision("session-a").await.unwrap();

        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(first.clone()))
            .await
            .unwrap();
        let changed_leaf = memory
            .append_entries_if_revision(
                "session-a",
                &expected,
                &[SessionAppendItem::Message(Message::user("stale"))],
            )
            .await
            .unwrap();
        assert!(matches!(
            changed_leaf,
            SessionRevisionAppendOutcome::Stale { .. }
        ));

        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(second))
            .await
            .unwrap();
        let same_leaf_new_generation = memory
            .append_entries_if_revision(
                "session-a",
                &expected,
                &[SessionAppendItem::Message(Message::user("still stale"))],
            )
            .await
            .unwrap();
        let SessionRevisionAppendOutcome::Stale { current } = same_leaf_new_generation else {
            panic!("generation change should reject even after returning to the same leaf");
        };
        assert_eq!(current.active_leaf, expected.active_leaf);
        assert!(current.generation > expected.generation);
        assert_eq!(
            memory.load_transcript("session-a").unwrap().entries.len(),
            4
        );
    }

    #[tokio::test]
    async fn concurrent_conditional_appends_have_one_winner() {
        let memory = Arc::new(InMemorySessionStore::new());
        memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("root"))],
            )
            .await
            .unwrap();
        let expected = memory.session_revision("session-a").await.unwrap();
        let first = Arc::clone(&memory);
        let first_expected = expected.clone();
        let second = Arc::clone(&memory);
        let second_expected = expected;
        let left = tokio::spawn(async move {
            first
                .append_entries_if_revision(
                    "session-a",
                    &first_expected,
                    &[SessionAppendItem::Message(Message::assistant("left"))],
                )
                .await
                .unwrap()
        });
        let right = tokio::spawn(async move {
            second
                .append_entries_if_revision(
                    "session-a",
                    &second_expected,
                    &[SessionAppendItem::Message(Message::assistant("right"))],
                )
                .await
                .unwrap()
        });
        let outcomes = [left.await.unwrap(), right.await.unwrap()];
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| matches!(outcome, SessionRevisionAppendOutcome::Appended(_)))
                .count(),
            1
        );
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| matches!(outcome, SessionRevisionAppendOutcome::Stale { .. }))
                .count(),
            1
        );
        assert_eq!(
            memory.load_transcript("session-a").unwrap().entries.len(),
            2
        );
    }

    #[tokio::test]
    async fn conditional_append_and_leaf_move_are_linearizable() {
        let memory = Arc::new(InMemorySessionStore::new());
        memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("root"))],
            )
            .await
            .unwrap();
        let expected = memory.session_revision("session-a").await.unwrap();
        let barrier = Arc::new(tokio::sync::Barrier::new(3));
        let append_memory = Arc::clone(&memory);
        let append_barrier = Arc::clone(&barrier);
        let append = tokio::spawn(async move {
            append_barrier.wait().await;
            append_memory
                .append_entries_if_revision(
                    "session-a",
                    &expected,
                    &[SessionAppendItem::Message(Message::assistant(
                        "conditional",
                    ))],
                )
                .await
                .unwrap()
        });
        let move_memory = Arc::clone(&memory);
        let move_barrier = Arc::clone(&barrier);
        let move_leaf = tokio::spawn(async move {
            move_barrier.wait().await;
            move_memory
                .set_active_leaf_target("session-a", SessionLeafTarget::Root)
                .await
                .unwrap();
        });
        barrier.wait().await;
        let outcome = append.await.unwrap();
        move_leaf.await.unwrap();
        let transcript = memory.load_transcript("session-a").unwrap();
        let expected_len = if matches!(outcome, SessionRevisionAppendOutcome::Appended(_)) {
            3
        } else {
            2
        };
        assert_eq!(transcript.entries.len(), expected_len);
        assert_eq!(
            memory
                .session_revision("session-a")
                .await
                .unwrap()
                .active_leaf,
            SessionRevisionLeaf::Root
        );
    }

    #[tokio::test]
    async fn conditional_append_validation_writes_no_partial_batch() {
        let memory = InMemorySessionStore::new();
        let revision = memory.session_revision("session-a").await.unwrap();
        let error = memory
            .append_entries_if_revision(
                "session-a",
                &revision,
                &[
                    SessionAppendItem::Message(Message::user("must not persist")),
                    SessionAppendItem::CompressionIntent(SessionCompressionIntent::failed(
                        "terminal-first",
                        "failed",
                    )),
                ],
            )
            .await
            .expect_err("terminal-first intent should reject the entire batch");
        assert_eq!(error.appended_entries, 0);
        assert!(
            memory
                .load_transcript("session-a")
                .unwrap()
                .entries
                .is_empty()
        );
        assert_eq!(
            memory.session_revision("session-a").await.unwrap(),
            revision
        );
    }

    async fn exercise_revision_backend(store: &dyn SessionStore) {
        const SESSION_ID: &str = "revision-parity";

        let root = store.session_revision(SESSION_ID).await.unwrap();
        assert_eq!(root, SessionRevision::new(0, SessionRevisionLeaf::Root));

        let initial = store
            .append_entries(
                SESSION_ID,
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("root")),
                    SessionAppendItem::Message(Message::assistant("answer")),
                ],
            )
            .await
            .unwrap();
        assert_eq!(initial.entry_ids.len(), 2);
        let initial_leaf = SessionLeafTarget::entry(initial.entry_ids[1].clone());
        assert_eq!(
            store.active_leaf_target(SESSION_ID).await.unwrap(),
            initial_leaf
        );
        assert_eq!(
            store.session_revision(SESSION_ID).await.unwrap().generation,
            2
        );

        let no_op = store
            .checkpoint(
                SESSION_ID,
                &[Message::user("root"), Message::assistant("answer")],
                &[],
            )
            .await
            .unwrap();
        assert_eq!(no_op, SessionCheckpointOutcome::default());
        assert_eq!(
            store.session_revision(SESSION_ID).await.unwrap().generation,
            2
        );

        let checkpoint = store
            .checkpoint(
                SESSION_ID,
                &[
                    Message::user("root"),
                    Message::assistant("answer"),
                    Message::user("follow up"),
                ],
                &[SessionFileContextRecord {
                    path: "src/lib.rs".to_string(),
                    content_fingerprint: "hash-a".to_string(),
                    source: SessionFileContextSource::ReadTool,
                    observed_at: "2026-07-10T12:00:00.000Z".to_string(),
                    requires_reread: false,
                }],
            )
            .await
            .unwrap();
        assert_eq!(checkpoint.appended_messages, 1);
        assert_eq!(checkpoint.appended_file_contexts, 1);
        let checkpoint_leaf = store.active_leaf_target(SESSION_ID).await.unwrap();
        assert!(matches!(checkpoint_leaf, SessionLeafTarget::Entry(_)));
        assert_eq!(
            store.session_revision(SESSION_ID).await.unwrap().generation,
            4
        );

        let SessionLeafTarget::Entry(source_leaf_id) = checkpoint_leaf else {
            panic!("non-empty checkpoint should end at its file-context entry");
        };
        let moved = store
            .move_active_leaf(
                SESSION_ID,
                SessionLeafTarget::entry(initial.entry_ids[0].clone()),
                Some(crate::SessionBranchSummary {
                    summary: "abandoned branch summary".to_string(),
                    source_leaf_id,
                    target_leaf_id: Some(initial.entry_ids[0].clone()),
                    message_count: 1,
                    custom_prompt: None,
                }),
            )
            .await
            .unwrap();
        assert!(moved.changed);
        assert_eq!(moved.projection.generation, 6);
        assert_eq!(
            store.active_leaf_target(SESSION_ID).await.unwrap(),
            moved.projection.active_leaf
        );
        assert_eq!(
            store.session_revision(SESSION_ID).await.unwrap().generation,
            6
        );

        let expected = store.session_revision(SESSION_ID).await.unwrap();
        let cas = store
            .append_entries_if_revision(
                SESSION_ID,
                &expected,
                &[SessionAppendItem::Message(Message::assistant(
                    "branch continuation",
                ))],
            )
            .await
            .unwrap();
        let SessionRevisionAppendOutcome::Appended(cas) = cas else {
            panic!("matching revision should append");
        };
        assert_eq!(cas.entry_ids.len(), 1);
        let cas_revision = store.session_revision(SESSION_ID).await.unwrap();
        assert_eq!(cas_revision.generation, 7);
        assert_eq!(
            cas_revision.active_leaf,
            SessionRevisionLeaf::entry(cas.entry_ids[0].clone())
        );

        let queued = SessionCompressionIntent::queued(
            "intent-a",
            cas_revision.clone(),
            cas_revision.active_leaf.clone(),
        );
        let queued = store
            .append_entries_if_revision(
                SESSION_ID,
                &cas_revision,
                &[SessionAppendItem::CompressionIntent(queued)],
            )
            .await
            .unwrap();
        let SessionRevisionAppendOutcome::Appended(queued) = queued else {
            panic!("queued intent bound to the live revision should append");
        };
        assert_eq!(queued.entry_ids.len(), 1);
        let queued_revision = store.session_revision(SESSION_ID).await.unwrap();
        assert_eq!(queued_revision.generation, 8);
        assert_eq!(
            queued_revision.active_leaf,
            SessionRevisionLeaf::entry(queued.entry_ids[0].clone())
        );
        assert_eq!(
            store.active_leaf_target(SESSION_ID).await.unwrap(),
            SessionLeafTarget::entry(queued.entry_ids[0].clone())
        );
    }

    #[tokio::test]
    async fn revision_generation_has_backend_parity_for_durable_records() {
        let in_memory = InMemorySessionStore::new();
        exercise_revision_backend(&in_memory).await;

        let temp = tempfile::tempdir().unwrap();
        let jsonl = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        exercise_revision_backend(&jsonl).await;
    }

    #[tokio::test]
    async fn intent_terminalization_is_atomic_and_branch_scoped() {
        let memory = Arc::new(InMemorySessionStore::new());
        memory
            .append_entries(
                "intent-race",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("root"))],
            )
            .await
            .unwrap();
        let source = memory.session_revision("intent-race").await.unwrap();
        let queued = SessionCompressionIntent::queued(
            "intent-a",
            source.clone(),
            source.active_leaf.clone(),
        );
        let queued_outcome = memory
            .append_entries_if_revision(
                "intent-race",
                &source,
                &[SessionAppendItem::CompressionIntent(queued)],
            )
            .await
            .unwrap();
        let SessionRevisionAppendOutcome::Appended(queued_outcome) = queued_outcome else {
            panic!("queue CAS should append");
        };
        let queued_leaf = queued_outcome.entry_ids[0].clone();

        memory
            .set_active_leaf_target("intent-race", SessionLeafTarget::entry("entry-1"))
            .await
            .unwrap();
        let entries_before = memory.load_transcript("intent-race").unwrap().entries.len();
        let inactive = memory
            .terminalize_compression_intent(
                "intent-race",
                &SessionCompressionIntent::cancelled("intent-a", Some("cancelled".to_string())),
            )
            .await
            .unwrap();
        assert_eq!(
            inactive,
            SessionCompressionIntentTransitionOutcome::NotActive
        );
        assert_eq!(
            memory.load_transcript("intent-race").unwrap().entries.len(),
            entries_before
        );

        memory
            .set_active_leaf_target("intent-race", SessionLeafTarget::entry(queued_leaf))
            .await
            .unwrap();
        let first = Arc::clone(&memory);
        let second = Arc::clone(&memory);
        let terminal =
            SessionCompressionIntent::cancelled("intent-a", Some("cancelled".to_string()));
        let (left, right) = tokio::join!(
            first.terminalize_compression_intent("intent-race", &terminal),
            second.terminalize_compression_intent("intent-race", &terminal),
        );
        let outcomes = [left.unwrap(), right.unwrap()];
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| matches!(
                    outcome,
                    SessionCompressionIntentTransitionOutcome::Appended(_)
                ))
                .count(),
            1
        );
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| matches!(
                    outcome,
                    SessionCompressionIntentTransitionOutcome::AlreadyResolved(
                        CompressionIntentStatus::Cancelled
                    )
                ))
                .count(),
            1
        );
    }
}
