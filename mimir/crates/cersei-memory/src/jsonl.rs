//! JSONL memory backend.

use crate::session_tree::{
    ProjectedMessage, SessionBranchSummary, SessionCompaction, SessionEntry,
    SessionFileContextRecord, SessionHeader, SessionLeafTarget, SessionPlanLifecycle,
    SessionPromptCommand, SessionRunLifecycle, SessionTranscript, TREE_SESSION_VERSION, parse_tree,
};
use crate::{Memory, is_valid_session_id};
use async_trait::async_trait;
use cersei_types::{CerseiError, MemoryEntry, Message, ModeSelection, Result, Role, SessionInfo};
use parking_lot::Mutex;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::AsyncWriteExt;

/// File-based memory backend using tree-shaped JSONL.
///
/// Each session is stored as a `.jsonl` file with a session header followed by
/// append-only typed entries linked through `parentId`.
pub struct JsonlMemory {
    dir: PathBuf,
    cwd: String,
    persisted: Arc<Mutex<HashMap<String, PersistedSession>>>,
}

impl JsonlMemory {
    /// Creates JSONL memory rooted at `dir`.
    ///
    /// The current process directory is recorded in new session headers.
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let cwd = std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .display()
            .to_string();
        Self {
            dir: dir.into(),
            cwd,
            persisted: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Creates JSONL memory rooted at `dir` for `cwd`.
    ///
    /// New session headers record `cwd`, while session files are still stored
    /// directly in `dir`.
    #[must_use]
    pub fn with_cwd(dir: impl Into<PathBuf>, cwd: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.into(),
            cwd: cwd.as_ref().display().to_string(),
            persisted: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Returns the JSONL path for a session.
    #[must_use]
    pub fn session_path(&self, session_id: &str) -> PathBuf {
        self.dir.join(format!("{session_id}.jsonl"))
    }

    fn checked_session_path(&self, session_id: &str) -> Result<PathBuf> {
        if is_valid_session_id(session_id) {
            Ok(self.session_path(session_id))
        } else {
            Err(CerseiError::Config(format!(
                "Invalid session id '{session_id}'"
            )))
        }
    }

    async fn load_tree(&self, session_id: &str) -> Result<SessionTranscript> {
        let path = self.checked_session_path(session_id)?;
        if !tokio::fs::try_exists(&path).await? {
            return Ok(SessionTranscript::default());
        }

        let content = tokio::fs::read_to_string(&path).await?;
        let mut transcript = parse_tree(&content)?;
        validate_header_session_id(&transcript, session_id)?;
        transcript.path = Some(path);
        Ok(transcript)
    }

    async fn load_append_state(&self, session_id: &str) -> Result<AppendState> {
        let path = self.checked_session_path(session_id)?;
        if !tokio::fs::try_exists(&path).await? {
            return Ok(AppendState::default());
        }

        let content = tokio::fs::read_to_string(path).await?;
        let transcript = parse_tree(&content)?;
        validate_header_session_id(&transcript, session_id)?;
        let active_leaf = transcript.active_leaf_target();
        let leaf_id = active_leaf.resolved_entry_id(&transcript);
        Ok(AppendState {
            header_present: transcript.header.is_some(),
            entry_count: transcript.entries.len(),
            leaf_id,
        })
    }

    /// Loads the full tree-shaped transcript for a session.
    ///
    /// # Errors
    /// Returns an error if the session file cannot be read or parsed.
    pub async fn load_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        self.load_tree(session_id).await
    }

    /// Loads only the active root-to-leaf path for a session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or the active path is invalid.
    pub async fn load_active_path(&self, session_id: &str) -> Result<Vec<Message>> {
        let loaded = self.load_tree(session_id).await?;
        let active_leaf = self.persisted.lock().get(session_id).map_or_else(
            || loaded.active_leaf_target(),
            |session| session.active_leaf.clone(),
        );
        if matches!(active_leaf, SessionLeafTarget::Root) {
            return Ok(Vec::new());
        }
        let path = loaded.active_path_entries(&active_leaf)?;
        let messages = loaded.active_model_messages(&active_leaf)?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::from_path(path.last().map(|entry| entry.id())),
            },
        );
        Ok(messages)
    }

    /// Returns the active leaf target for a session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or parsed.
    pub async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget> {
        if let Some(target) = self
            .persisted
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
        {
            return Ok(target);
        }

        Ok(self.load_tree(session_id).await?.active_leaf_target())
    }

    /// Sets the in-memory active leaf target for future active-path loads/stores.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or the target is invalid.
    pub async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        let loaded = self.load_tree(session_id).await?;
        let active_path = loaded.active_path_entries(&target)?;
        let active_leaf = SessionLeafTarget::from_path(active_path.last().map(|entry| entry.id()));
        self.ensure_header(session_id, loaded.header.is_some())
            .await?;
        self.append_stored_active_leaf(session_id, active_leaf.resolved_entry_id(&loaded))
            .await?;
        self.persisted
            .lock()
            .insert(session_id.to_string(), PersistedSession { active_leaf });
        Ok(())
    }

    /// Creates a new session containing only a selected active path.
    ///
    /// # Errors
    /// Returns an error if the target exists or the source transcript cannot be copied.
    pub async fn create_branched_session(
        &self,
        source_session_id: &str,
        target_session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        let source_path = self.checked_session_path(source_session_id)?;
        let target_path = self.checked_session_path(target_session_id)?;
        if !tokio::fs::try_exists(source_path).await? {
            return Err(CerseiError::Config(format!(
                "Source session '{source_session_id}' does not exist"
            )));
        }
        if tokio::fs::try_exists(target_path).await?
            || self.persisted.lock().contains_key(target_session_id)
        {
            return Err(CerseiError::Config(format!(
                "Target session '{target_session_id}' already exists"
            )));
        }

        let loaded = self.load_tree(source_session_id).await?;
        let active_path = loaded.active_path_entries(&target)?;
        let active_leaf = SessionLeafTarget::from_path(active_path.last().map(|entry| entry.id()));
        self.ensure_header(target_session_id, false).await?;

        for entry in &active_path {
            let entry = (*entry).clone();
            self.append_entry(target_session_id, &entry).await?;
        }

        self.persisted.lock().insert(
            target_session_id.to_string(),
            PersistedSession { active_leaf },
        );
        Ok(())
    }

    async fn append_entry<T>(&self, session_id: &str, entry: &T) -> Result<()>
    where
        T: Serialize + Sync,
    {
        tokio::fs::create_dir_all(&self.dir).await?;
        let path = self.checked_session_path(session_id)?;
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .await?;
        let line = serde_json::to_string(entry)?;
        file.write_all(line.as_bytes()).await?;
        file.write_all(b"\n").await?;
        Ok(())
    }

    async fn ensure_header(&self, session_id: &str, header_present: bool) -> Result<()> {
        if header_present {
            return Ok(());
        }

        let header = SessionHeader {
            entry_type: "session".to_string(),
            version: TREE_SESSION_VERSION,
            id: session_id.to_string(),
            timestamp: timestamp(),
            cwd: self.cwd.clone(),
        };
        self.append_entry(session_id, &header).await
    }

    async fn append_stored_message(
        &self,
        session_id: &str,
        message: Message,
        parent_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_message(id.clone(), parent_id, timestamp(), message);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    async fn append_stored_compaction(
        &self,
        session_id: &str,
        compaction: SessionCompaction,
        parent_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_compaction(id.clone(), parent_id, timestamp(), compaction);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    async fn append_stored_file_context(
        &self,
        session_id: &str,
        context: SessionFileContextRecord,
        parent_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_file_context(id.clone(), parent_id, timestamp(), context);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    async fn append_stored_branch_summary(
        &self,
        session_id: &str,
        summary: SessionBranchSummary,
        parent_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_branch_summary(id.clone(), parent_id, timestamp(), summary);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    async fn append_stored_mode_selection(
        &self,
        session_id: &str,
        selection: ModeSelection,
        parent_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_mode_selection(id.clone(), parent_id, timestamp(), selection);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    async fn append_stored_prompt_command(
        &self,
        session_id: &str,
        command: SessionPromptCommand,
        parent_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_prompt_command(id.clone(), parent_id, timestamp(), command);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    async fn append_stored_run_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionRunLifecycle,
        parent_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_run_lifecycle(id.clone(), parent_id, timestamp(), lifecycle);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    async fn append_stored_plan_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionPlanLifecycle,
        parent_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_plan_lifecycle(id.clone(), parent_id, timestamp(), lifecycle);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    async fn append_stored_active_leaf(
        &self,
        session_id: &str,
        target_leaf_id: Option<String>,
    ) -> Result<String> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_active_leaf(id.clone(), timestamp(), target_leaf_id);
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    /// Append one message to a session transcript and return its entry id.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or the message cannot be written.
    pub async fn append_message(
        &self,
        session_id: &str,
        message: Message,
        parent_id: Option<&str>,
    ) -> Result<String> {
        let state = self.load_append_state(session_id).await?;
        let active_leaf = self
            .persisted
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .unwrap_or_default();

        let parent_id = parent_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(ToString::to_string)
            .or_else(|| active_leaf.entry_id_or_else(|| state.leaf_id.clone()));
        if let Some(parent) = parent_id.as_deref() {
            self.load_tree(session_id)
                .await?
                .active_path_entries(&SessionLeafTarget::entry(parent))?;
        }
        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_message(session_id, message, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::Entry(id.clone()),
            },
        );

        Ok(id)
    }

    /// Append one compaction entry to a session transcript and return its entry id.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn append_compaction(
        &self,
        session_id: &str,
        compaction: SessionCompaction,
        parent_id: Option<&str>,
    ) -> Result<String> {
        let state = self.load_append_state(session_id).await?;
        let active_leaf = self
            .persisted
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .unwrap_or_default();
        let parent_id = parent_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(ToString::to_string)
            .or_else(|| active_leaf.entry_id_or_else(|| state.leaf_id.clone()));

        let loaded = self.load_tree(session_id).await?;
        let active_path =
            loaded.active_path_entries(&SessionLeafTarget::from_owned(parent_id.clone()))?;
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

        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_compaction(session_id, compaction, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::Entry(id.clone()),
            },
        );

        Ok(id)
    }

    /// Append one file-context entry to a session transcript and return its entry id.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn append_file_context(
        &self,
        session_id: &str,
        context: SessionFileContextRecord,
    ) -> Result<String> {
        validate_file_context_record(&context)?;
        let state = self.load_append_state(session_id).await?;
        let active_leaf = self
            .persisted
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| state.leaf_id.clone());

        if let Some(parent_id) = parent_id.as_deref() {
            self.load_tree(session_id)
                .await?
                .active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }
        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_file_context(session_id, context, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::Entry(id.clone()),
            },
        );

        Ok(id)
    }

    /// Append one branch summary entry to a session transcript and return its entry id.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn append_branch_summary(
        &self,
        session_id: &str,
        summary: SessionBranchSummary,
        parent: SessionLeafTarget,
    ) -> Result<String> {
        let state = self.load_append_state(session_id).await?;
        let parent_id = parent.clone().entry_id_or_else(|| state.leaf_id.clone());

        let loaded = self.load_tree(session_id).await?;
        if let Some(parent_id) = parent_id.as_deref() {
            loaded.active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }
        loaded.active_path_entries(&SessionLeafTarget::entry(&summary.source_leaf_id))?;
        loaded.active_path_entries(&SessionLeafTarget::from_owned(
            summary.target_leaf_id.clone(),
        ))?;

        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_branch_summary(session_id, summary, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::Entry(id.clone()),
            },
        );

        Ok(id)
    }

    /// Append one mode selection entry to a session transcript and return its entry id.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn append_mode_selection(
        &self,
        session_id: &str,
        selection: ModeSelection,
    ) -> Result<String> {
        selection
            .validate()
            .map_err(|message| CerseiError::Config(format!("invalid mode selection: {message}")))?;
        let state = self.load_append_state(session_id).await?;
        let active_leaf = self
            .persisted
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| state.leaf_id.clone());

        if let Some(parent_id) = parent_id.as_deref() {
            self.load_tree(session_id)
                .await?
                .active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }
        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_mode_selection(session_id, selection, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::Entry(id.clone()),
            },
        );

        Ok(id)
    }

    /// Append one prompt command lifecycle entry to a session transcript.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn append_prompt_command(
        &self,
        session_id: &str,
        command: SessionPromptCommand,
    ) -> Result<String> {
        validate_prompt_command(&command)?;
        let state = self.load_append_state(session_id).await?;
        let active_leaf = self
            .persisted
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| state.leaf_id.clone());
        if let Some(parent_id) = parent_id.as_deref() {
            self.load_tree(session_id)
                .await?
                .active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }
        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_prompt_command(session_id, command, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::Entry(id.clone()),
            },
        );
        Ok(id)
    }

    /// Append one run lifecycle entry to a session transcript.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn append_run_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionRunLifecycle,
    ) -> Result<String> {
        validate_run_lifecycle(&lifecycle)?;
        let state = self.load_append_state(session_id).await?;
        let active_leaf = self
            .persisted
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| state.leaf_id.clone());
        if let Some(parent_id) = parent_id.as_deref() {
            self.load_tree(session_id)
                .await?
                .active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }
        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_run_lifecycle(session_id, lifecycle, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::Entry(id.clone()),
            },
        );
        Ok(id)
    }

    /// Append one plan lifecycle entry to a session transcript.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn append_plan_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionPlanLifecycle,
    ) -> Result<String> {
        validate_plan_lifecycle(&lifecycle)?;
        let state = self.load_append_state(session_id).await?;
        let active_leaf = self
            .persisted
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .unwrap_or_default();
        let parent_id = active_leaf.entry_id_or_else(|| state.leaf_id.clone());
        if let Some(parent_id) = parent_id.as_deref() {
            self.load_tree(session_id)
                .await?
                .active_path_entries(&SessionLeafTarget::entry(parent_id))?;
        }
        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_plan_lifecycle(session_id, lifecycle, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::Entry(id.clone()),
            },
        );
        Ok(id)
    }
}

#[async_trait]
impl Memory for JsonlMemory {
    fn supports_ordered_transcripts(&self) -> bool {
        true
    }

    async fn store(&self, session_id: &str, messages: &[Message]) -> Result<()> {
        if messages.is_empty() {
            if tokio::fs::try_exists(self.checked_session_path(session_id)?).await? {
                self.load_tree(session_id).await?;
            }
            return Ok(());
        }

        let state = self.load_append_state(session_id).await?;
        let persisted = self.persisted.lock().get(session_id).cloned();
        let (common_len, mut parent_id) = if state.entry_count == 0 {
            self.ensure_header(session_id, state.header_present).await?;
            (0, None)
        } else {
            let loaded = self.load_tree(session_id).await?;
            self.ensure_header(session_id, loaded.header.is_some())
                .await?;
            let active_leaf_id = persisted
                .map(|session| session.active_leaf)
                .unwrap_or_default()
                .entry_id_or_else(|| loaded.default_leaf_id());
            let active_target = SessionLeafTarget::from_owned(active_leaf_id.clone());
            loaded.active_path_entries(&active_target)?;
            let existing_messages = loaded.active_projection(&active_target)?;
            let common_len = common_prefix_len(&existing_messages, messages);
            if common_len < existing_messages.len() {
                return Err(CerseiError::Config(
                    "Session store cannot rewrite the active projected transcript".to_string(),
                ));
            }
            (common_len, active_leaf_id)
        };

        if common_len == messages.len() {
            self.persisted.lock().insert(
                session_id.to_string(),
                PersistedSession {
                    active_leaf: SessionLeafTarget::from_owned(parent_id),
                },
            );
            return Ok(());
        }

        for message in &messages[common_len..] {
            parent_id = Some(
                self.append_stored_message(session_id, message.clone(), parent_id)
                    .await?,
            );
        }

        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf: SessionLeafTarget::from_owned(
                    parent_id.filter(|id| !id.trim().is_empty()),
                ),
            },
        );

        Ok(())
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        self.load_active_path(session_id).await
    }

    async fn append_compaction(
        &self,
        session_id: &str,
        compaction: SessionCompaction,
    ) -> Result<String> {
        JsonlMemory::append_compaction(self, session_id, compaction, None).await
    }

    async fn append_file_context(
        &self,
        session_id: &str,
        context: SessionFileContextRecord,
    ) -> Result<String> {
        JsonlMemory::append_file_context(self, session_id, context).await
    }

    async fn append_branch_summary(
        &self,
        session_id: &str,
        summary: SessionBranchSummary,
        parent: SessionLeafTarget,
    ) -> Result<String> {
        JsonlMemory::append_branch_summary(self, session_id, summary, parent).await
    }

    async fn append_mode_selection(
        &self,
        session_id: &str,
        selection: ModeSelection,
    ) -> Result<String> {
        JsonlMemory::append_mode_selection(self, session_id, selection).await
    }

    async fn append_prompt_command(
        &self,
        session_id: &str,
        command: SessionPromptCommand,
    ) -> Result<String> {
        JsonlMemory::append_prompt_command(self, session_id, command).await
    }

    async fn append_run_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionRunLifecycle,
    ) -> Result<String> {
        JsonlMemory::append_run_lifecycle(self, session_id, lifecycle).await
    }

    async fn append_plan_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionPlanLifecycle,
    ) -> Result<String> {
        JsonlMemory::append_plan_lifecycle(self, session_id, lifecycle).await
    }

    async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget> {
        JsonlMemory::active_leaf_target(self, session_id).await
    }

    async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        JsonlMemory::set_active_leaf_target(self, session_id, target).await
    }

    async fn load_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        JsonlMemory::load_transcript(self, session_id).await
    }

    async fn search(&self, _query: &str, _limit: usize) -> Result<Vec<MemoryEntry>> {
        // JSONL memory doesn't support semantic search
        Ok(Vec::new())
    }

    async fn sessions(&self) -> Result<Vec<SessionInfo>> {
        let mut sessions = Vec::new();
        if !self.dir.exists() {
            return Ok(sessions);
        }
        let mut entries = tokio::fs::read_dir(&self.dir).await?;
        while let Some(entry) = entries.next_entry().await? {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                let id = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string();
                if !is_valid_session_id(&id) {
                    continue;
                }
                let metadata = tokio::fs::metadata(&path).await?;
                let created_at = metadata.created().ok().and_then(system_time_to_utc);
                let modified_at = metadata.modified().ok().and_then(system_time_to_utc);
                sessions.push(session_info_from_file(id, &path, created_at, modified_at).await?);
                tokio::task::yield_now().await;
            }
        }
        sessions.sort_by_key(|session| std::cmp::Reverse(session.updated_at));
        Ok(sessions)
    }

    async fn delete(&self, session_id: &str) -> Result<()> {
        let path = self.checked_session_path(session_id)?;
        if path.exists() {
            tokio::fs::remove_file(&path).await?;
        }
        self.persisted.lock().remove(session_id);
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct PersistedSession {
    active_leaf: SessionLeafTarget,
}

#[derive(Debug, Clone, Default)]
struct AppendState {
    header_present: bool,
    entry_count: usize,
    leaf_id: Option<String>,
}

fn common_prefix_len(existing: &[ProjectedMessage], messages: &[Message]) -> usize {
    existing
        .iter()
        .zip(messages.iter())
        .take_while(|(entry, message)| messages_match(&entry.message, message))
        .count()
}

fn messages_match(left: &Message, right: &Message) -> bool {
    left == right
}

fn timestamp() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn parse_timestamp(timestamp: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    chrono::DateTime::parse_from_rfc3339(timestamp)
        .ok()
        .map(|value| value.with_timezone(&chrono::Utc))
}

fn system_time_to_utc(time: std::time::SystemTime) -> Option<chrono::DateTime<chrono::Utc>> {
    let duration = time.duration_since(std::time::UNIX_EPOCH).ok()?;
    chrono::DateTime::from_timestamp(i64::try_from(duration.as_secs()).ok()?, 0)
}

async fn session_info_from_file(
    id: String,
    path: &Path,
    file_created_at: Option<chrono::DateTime<chrono::Utc>>,
    file_updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<SessionInfo> {
    let content = tokio::fs::read_to_string(path).await?;
    match session_info_from_jsonl(&id, path, &content, file_created_at, file_updated_at) {
        Ok(info) => Ok(info),
        Err(_) => {
            let transcript = parse_tree(&content)?;
            validate_header_session_id(&transcript, &id)?;
            session_info_from_transcript(id, path, &transcript, file_created_at, file_updated_at)
        }
    }
}

#[derive(Debug)]
struct SessionSummaryEntry {
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    projection: Option<SessionSummaryProjection>,
}

#[derive(Debug)]
enum SessionSummaryProjection {
    Message(Message),
    UserSummary(String),
    Compaction {
        summary: String,
        first_kept_entry_id: Option<String>,
    },
}

fn session_info_from_jsonl(
    id: &str,
    path: &Path,
    content: &str,
    file_created_at: Option<chrono::DateTime<chrono::Utc>>,
    file_updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<SessionInfo> {
    let (header, entries) = parse_session_summary_entries(content)?;
    if header.id != id {
        return Err(CerseiError::Config(format!(
            "Session transcript header id '{}' does not match session id '{id}'",
            header.id
        )));
    }

    let active_path = active_summary_path(&entries)?;
    let projected = projected_summary_entries(&active_path)?;
    let header_created_at = parse_timestamp(&header.timestamp);
    let created_at = header_created_at
        .or(file_created_at)
        .unwrap_or_else(chrono::Utc::now);
    let latest_entry_at = active_path
        .iter()
        .filter_map(|entry| parse_timestamp(&entry.timestamp))
        .max();
    let updated_at = latest_entry_at
        .or(header_created_at)
        .or(file_updated_at)
        .unwrap_or(created_at);
    let title = projected
        .iter()
        .find_map(|projection| projection.title())
        .unwrap_or_else(|| "Untitled session".to_string());
    let model = projected
        .iter()
        .filter_map(|projection| projection.model())
        .next_back();
    let cwd = (!header.cwd.trim().is_empty()).then(|| PathBuf::from(header.cwd.trim()));

    Ok(SessionInfo {
        id: id.to_string(),
        path: Some(path.to_path_buf()),
        cwd,
        created_at,
        updated_at,
        title,
        message_count: projected.len(),
        model,
    })
}

fn parse_session_summary_entries(
    content: &str,
) -> Result<(SessionHeader, Vec<SessionSummaryEntry>)> {
    let mut header = None;
    let mut entries = Vec::new();
    let mut non_empty_line_count = 0usize;

    for (line_number, line) in content
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
    {
        non_empty_line_count = non_empty_line_count.saturating_add(1);
        let value: serde_json::Value = serde_json::from_str(line)?;
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("session") => {
                if header.is_some() || non_empty_line_count != 1 {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has an invalid session header",
                        line_number.saturating_add(1)
                    )));
                }
                let parsed: SessionHeader = serde_json::from_value(value)?;
                if parsed.version != TREE_SESSION_VERSION {
                    return Err(CerseiError::Config(format!(
                        "Session transcript version {} is not supported",
                        parsed.version
                    )));
                }
                header = Some(parsed);
            }
            Some("active_leaf") => {}
            Some("message") => entries.push(summary_message_entry(value)?),
            Some("compaction") => entries.push(summary_compaction_entry(value)?),
            Some("branch_summary") => entries.push(summary_branch_summary_entry(value)?),
            Some(
                "file_context" | "mode_selection" | "prompt_command" | "run_lifecycle"
                | "plan_lifecycle",
            ) => entries.push(summary_non_projected_entry(value)?),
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

    let header = header.ok_or_else(|| {
        CerseiError::Config("Session transcript entries require a session header".to_string())
    })?;
    Ok((header, entries))
}

fn summary_message_entry(value: serde_json::Value) -> Result<SessionSummaryEntry> {
    let id = required_json_string(&value, "id")?;
    let parent_id = optional_json_string(&value, "parentId");
    let timestamp = required_json_string(&value, "timestamp")?;
    let message = serde_json::from_value(
        value
            .get("message")
            .cloned()
            .ok_or_else(|| CerseiError::Config("Message entry missing message".to_string()))?,
    )?;
    Ok(SessionSummaryEntry {
        id,
        parent_id,
        timestamp,
        projection: Some(SessionSummaryProjection::Message(message)),
    })
}

fn summary_compaction_entry(value: serde_json::Value) -> Result<SessionSummaryEntry> {
    Ok(SessionSummaryEntry {
        id: required_json_string(&value, "id")?,
        parent_id: optional_json_string(&value, "parentId"),
        timestamp: required_json_string(&value, "timestamp")?,
        projection: Some(SessionSummaryProjection::Compaction {
            summary: required_json_string(&value, "summary")?,
            first_kept_entry_id: optional_json_string(&value, "firstKeptEntryId"),
        }),
    })
}

fn summary_branch_summary_entry(value: serde_json::Value) -> Result<SessionSummaryEntry> {
    Ok(SessionSummaryEntry {
        id: required_json_string(&value, "id")?,
        parent_id: optional_json_string(&value, "parentId"),
        timestamp: required_json_string(&value, "timestamp")?,
        projection: Some(SessionSummaryProjection::UserSummary(required_json_string(
            &value, "summary",
        )?)),
    })
}

fn summary_non_projected_entry(value: serde_json::Value) -> Result<SessionSummaryEntry> {
    Ok(SessionSummaryEntry {
        id: required_json_string(&value, "id")?,
        parent_id: optional_json_string(&value, "parentId"),
        timestamp: required_json_string(&value, "timestamp")?,
        projection: None,
    })
}

fn required_json_string(value: &serde_json::Value, key: &str) -> Result<String> {
    value
        .get(key)
        .and_then(serde_json::Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(ToString::to_string)
        .ok_or_else(|| CerseiError::Config(format!("Session entry missing {key}")))
}

fn optional_json_string(value: &serde_json::Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(ToString::to_string)
}

fn active_summary_path(entries: &[SessionSummaryEntry]) -> Result<Vec<&SessionSummaryEntry>> {
    let Some(leaf) = entries.last() else {
        return Ok(Vec::new());
    };
    let mut by_id = HashMap::new();
    for entry in entries {
        if by_id.insert(entry.id.as_str(), entry).is_some() {
            return Err(CerseiError::Config(format!(
                "Session transcript contains duplicate entry id '{}'",
                entry.id
            )));
        }
    }

    let mut path = Vec::new();
    let mut current_id = Some(leaf.id.as_str());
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

fn projected_summary_entries<'a>(
    path: &'a [&'a SessionSummaryEntry],
) -> Result<Vec<&'a SessionSummaryProjection>> {
    let Some((compaction_index, compaction)) =
        path.iter().enumerate().rev().find_map(|(index, entry)| {
            match entry.projection.as_ref()? {
                projection @ SessionSummaryProjection::Compaction { .. } => {
                    Some((index, projection))
                }
                SessionSummaryProjection::Message(_) | SessionSummaryProjection::UserSummary(_) => {
                    None
                }
            }
        })
    else {
        return Ok(path
            .iter()
            .filter_map(|entry| entry.projection.as_ref())
            .collect());
    };

    let mut projected = vec![compaction];
    let first_kept_entry_id = match compaction {
        SessionSummaryProjection::Compaction {
            first_kept_entry_id,
            ..
        } => first_kept_entry_id.as_deref(),
        SessionSummaryProjection::Message(_) | SessionSummaryProjection::UserSummary(_) => None,
    };
    let start_index = if let Some(first_kept_entry_id) = first_kept_entry_id {
        path.iter()
            .position(|entry| entry.id == first_kept_entry_id)
            .ok_or_else(|| {
                CerseiError::Config(format!(
                    "Compaction references missing firstKeptEntryId '{first_kept_entry_id}'"
                ))
            })?
    } else {
        compaction_index.saturating_add(1)
    };

    if start_index < compaction_index {
        projected.extend(
            path[start_index..compaction_index]
                .iter()
                .filter_map(|entry| entry.projection.as_ref())
                .filter(|projection| {
                    !matches!(projection, SessionSummaryProjection::Compaction { .. })
                }),
        );
    }
    projected.extend(
        path[compaction_index.saturating_add(1)..]
            .iter()
            .filter_map(|entry| entry.projection.as_ref())
            .filter(|projection| {
                !matches!(projection, SessionSummaryProjection::Compaction { .. })
            }),
    );
    Ok(projected)
}

impl SessionSummaryProjection {
    fn title(&self) -> Option<String> {
        match self {
            Self::Message(message) => title_from_message(message),
            Self::UserSummary(summary) | Self::Compaction { summary, .. } => {
                let title = summary.split_whitespace().collect::<Vec<_>>().join(" ");
                (!title.is_empty()).then_some(title)
            }
        }
    }

    fn model(&self) -> Option<String> {
        match self {
            Self::Message(message) => message.metadata().and_then(|metadata| metadata.model),
            Self::UserSummary(_) | Self::Compaction { .. } => None,
        }
    }
}

fn session_info_from_transcript(
    id: String,
    path: &Path,
    transcript: &SessionTranscript,
    file_created_at: Option<chrono::DateTime<chrono::Utc>>,
    file_updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<SessionInfo> {
    let active_path = transcript.active_path_entries(&SessionLeafTarget::Default)?;
    let projected = transcript.active_model_messages(&SessionLeafTarget::Default)?;
    let header_created_at = transcript
        .header
        .as_ref()
        .and_then(|header| parse_timestamp(&header.timestamp));
    let created_at = header_created_at
        .or(file_created_at)
        .unwrap_or_else(chrono::Utc::now);
    let latest_entry_at = active_path
        .iter()
        .filter_map(|entry| parse_timestamp(entry.timestamp()))
        .max();
    let updated_at = latest_entry_at
        .or(header_created_at)
        .or(file_updated_at)
        .unwrap_or(created_at);
    let title = projected
        .iter()
        .find_map(title_from_message)
        .unwrap_or_else(|| "Untitled session".to_string());
    let model = projected
        .iter()
        .filter_map(Message::metadata)
        .filter_map(|metadata| metadata.model.clone())
        .next_back();
    let cwd = transcript
        .header
        .as_ref()
        .map(|header| header.cwd.trim())
        .filter(|cwd| !cwd.is_empty())
        .map(PathBuf::from);

    Ok(SessionInfo {
        id,
        path: Some(path.to_path_buf()),
        cwd,
        created_at,
        updated_at,
        title,
        message_count: projected.len(),
        model,
    })
}

fn validate_header_session_id(transcript: &SessionTranscript, session_id: &str) -> Result<()> {
    let Some(header) = transcript.header.as_ref() else {
        return Ok(());
    };
    if header.id == session_id {
        return Ok(());
    }

    Err(CerseiError::Config(format!(
        "Session transcript header id '{}' does not match session id '{session_id}'",
        header.id
    )))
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

fn validate_prompt_command(command: &SessionPromptCommand) -> Result<()> {
    if command.command_id.trim().is_empty() {
        return Err(CerseiError::Config(
            "Prompt command id cannot be empty".to_string(),
        ));
    }
    if command.text.trim().is_empty() {
        return Err(CerseiError::Config(
            "Prompt command text cannot be empty".to_string(),
        ));
    }
    Ok(())
}

fn validate_run_lifecycle(lifecycle: &SessionRunLifecycle) -> Result<()> {
    if lifecycle.run_id.trim().is_empty() {
        return Err(CerseiError::Config(
            "Run lifecycle id cannot be empty".to_string(),
        ));
    }
    Ok(())
}

fn validate_plan_lifecycle(lifecycle: &SessionPlanLifecycle) -> Result<()> {
    if lifecycle.artifact.plan_id.trim().is_empty() {
        return Err(CerseiError::Config(
            "Plan lifecycle artifact id cannot be empty".to_string(),
        ));
    }
    if lifecycle.artifact.path.as_os_str().is_empty() {
        return Err(CerseiError::Config(
            "Plan lifecycle artifact path cannot be empty".to_string(),
        ));
    }
    if lifecycle.artifact.slug.trim().is_empty() {
        return Err(CerseiError::Config(
            "Plan lifecycle artifact slug cannot be empty".to_string(),
        ));
    }
    if lifecycle.artifact.display_name.trim().is_empty() {
        return Err(CerseiError::Config(
            "Plan lifecycle artifact display name cannot be empty".to_string(),
        ));
    }
    Ok(())
}

fn title_from_message(message: &Message) -> Option<String> {
    if message.role() != Role::User {
        return None;
    }

    let title = message.display_text();
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    (!title.is_empty()).then_some(title)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SessionCompactionDetails, new_session_id, sanitize_session_cwd};
    use serde_json::json;

    fn jsonl_lines(lines: impl IntoIterator<Item = serde_json::Value>) -> String {
        format!(
            "{}\n",
            lines
                .into_iter()
                .map(|value| value.to_string())
                .collect::<Vec<_>>()
                .join("\n")
        )
    }

    fn canonical_header() -> serde_json::Value {
        json!({
            "type": "session",
            "version": TREE_SESSION_VERSION,
            "id": "session-a",
            "timestamp": "2026-06-02T08:23:48.917Z",
            "cwd": "/workspace/app"
        })
    }

    fn canonical_message(id: &str, parent_id: Option<&str>, text: &str) -> serde_json::Value {
        json!({
            "type": "message",
            "id": id,
            "parentId": parent_id,
            "timestamp": "2026-06-02T08:23:49.000Z",
            "message": Message::user(text)
        })
    }

    async fn append_message_rejects_without_rewriting(raw: String, expected_error: &str) {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .append_message("session-a", Message::user("new"), None)
            .await
            .expect_err("append should reject noncanonical JSONL");

        assert!(error.to_string().contains(expected_error));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
    }

    #[test]
    fn sanitizes_cwd_with_wrapping_hyphens() {
        let folder = sanitize_session_cwd(Path::new("/home/alice/code/unsloth"));

        assert_eq!(folder, "--home-alice-code-unsloth--");
    }

    #[test]
    fn creates_timestamped_session_id() {
        let session_id = new_session_id();

        assert_ne!(
            Path::new(&session_id)
                .extension()
                .and_then(|extension| extension.to_str()),
            Some("jsonl")
        );
        assert_eq!(session_id.len(), "2026-06-02T08-23-48-917Z_".len() + 36);
        assert!(session_id.chars().nth(4).is_some_and(|ch| ch == '-'));
        assert!(session_id.contains('Z'));
        assert!(session_id.contains('_'));
    }

    #[tokio::test]
    async fn store_creates_tree_jsonl() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
            )
            .await
            .unwrap();

        let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        let lines = content
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();

        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["type"], "session");
        assert_eq!(lines[0]["version"], TREE_SESSION_VERSION);
        assert_eq!(lines[0]["id"], "session-a");
        assert_eq!(lines[0]["cwd"], "/workspace/app");
        assert_eq!(lines[1]["type"], "message");
        assert_eq!(lines[1]["parentId"], serde_json::Value::Null);
        assert_eq!(lines[1]["message"]["role"], "user");
        assert_eq!(lines[2]["parentId"], lines[1]["id"]);
        assert_eq!(lines[2]["message"]["role"], "assistant");
    }

    #[tokio::test]
    async fn store_appends_only_new_messages() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store("session-a", &[Message::user("hello")])
            .await
            .unwrap();
        memory
            .store(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
            )
            .await
            .unwrap();

        let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();

        assert_eq!(content.lines().count(), 3);
        assert_eq!(content.matches("\"type\":\"session\"").count(), 1);
        assert_eq!(content.matches("\"type\":\"message\"").count(), 2);
    }

    #[tokio::test]
    async fn mode_selection_persists_on_active_branch_without_model_message() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let selection = ModeSelection::code_task();

        memory
            .store("session-a", &[Message::user("hello")])
            .await
            .unwrap();
        let selection_id = memory
            .append_mode_selection("session-a", selection.clone())
            .await
            .unwrap();

        let after_selection = memory.load("session-a").await.unwrap();
        assert_eq!(after_selection.len(), 1);
        assert_eq!(after_selection[0].display_text(), "hello");
        let transcript = memory.load_transcript("session-a").await.unwrap();
        assert_eq!(
            transcript
                .active_mode_selection(&SessionLeafTarget::Default)
                .unwrap(),
            Some(selection.clone())
        );
        assert_eq!(
            transcript.default_leaf_id().as_deref(),
            Some(selection_id.as_str())
        );

        memory
            .append_message("session-a", Message::assistant("hi"), None)
            .await
            .unwrap();

        let messages = memory.load("session-a").await.unwrap();
        assert_eq!(
            messages
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["hello", "hi"]
        );
        let transcript = memory.load_transcript("session-a").await.unwrap();
        assert_eq!(
            transcript
                .active_mode_selection(&SessionLeafTarget::Default)
                .unwrap(),
            Some(selection)
        );
    }

    #[tokio::test]
    async fn file_context_persists_on_active_branch_without_model_message() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store("session-a", &[Message::user("hello")])
            .await
            .unwrap();
        let context_id = memory
            .append_file_context(
                "session-a",
                SessionFileContextRecord {
                    path: "/workspace/app/src/lib.rs".to_string(),
                    content_fingerprint: "hash-a".to_string(),
                    source: crate::SessionFileContextSource::ReadTool,
                    observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                    requires_reread: false,
                },
            )
            .await
            .unwrap();

        let messages = memory.load("session-a").await.unwrap();
        let transcript = memory.load_transcript("session-a").await.unwrap();
        let stored = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].display_text(), "hello");
        assert_eq!(
            transcript.default_leaf_id().as_deref(),
            Some(context_id.as_str())
        );
        assert_eq!(
            transcript
                .entries
                .last()
                .and_then(SessionEntry::file_context)
                .map(|context| context.path.as_str()),
            Some("/workspace/app/src/lib.rs")
        );
        assert!(stored.contains("\"type\":\"file_context\""));
        assert!(stored.contains("\"source\":\"read_tool\""));
        assert!(stored.contains("\"requiresReread\":false"));
    }

    #[tokio::test]
    async fn store_rejects_active_projection_rewrite() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
            )
            .await
            .unwrap();
        let error = memory
            .store(
                "session-a",
                &[
                    Message::user("hello after local truncation"),
                    Message::assistant("hi"),
                    Message::user("next"),
                ],
            )
            .await
            .expect_err("store should reject active projection rewrites");

        assert!(error.to_string().contains("cannot rewrite"));
    }

    #[tokio::test]
    async fn load_returns_latest_active_path_by_default() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let content = [
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "session-a",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            json!({
                "type": "message",
                "id": "root",
                "parentId": null,
                "timestamp": "2026-06-02T08:23:49.000Z",
                "message": Message::user("root")
            }),
            json!({
                "type": "message",
                "id": "old-leaf",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "message": Message::assistant("old")
            }),
            json!({
                "type": "message",
                "id": "new-leaf",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:51.000Z",
                "message": Message::assistant("new")
            }),
        ]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        tokio::fs::write(&path, format!("{content}\n"))
            .await
            .unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let messages = memory.load("session-a").await.unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].display_text(), "root");
        assert_eq!(messages[1].display_text(), "new");
        let transcript = memory.load_transcript("session-a").await.unwrap();
        assert_eq!(transcript.entries[0].id(), "root");
        assert_eq!(transcript.entries[1].id(), "old-leaf");
        assert_eq!(transcript.entries[2].id(), "new-leaf");
    }

    #[tokio::test]
    async fn set_active_leaf_replays_selected_branch_only() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let content = [
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "session-a",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            json!({
                "type": "message",
                "id": "root",
                "parentId": null,
                "timestamp": "2026-06-02T08:23:49.000Z",
                "message": Message::user("root")
            }),
            json!({
                "type": "message",
                "id": "old-leaf",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "message": Message::assistant("old")
            }),
            json!({
                "type": "message",
                "id": "new-leaf",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:51.000Z",
                "message": Message::assistant("new")
            }),
        ]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        tokio::fs::write(&path, format!("{content}\n"))
            .await
            .unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        memory
            .set_active_leaf_target(
                "session-a",
                SessionLeafTarget::Entry("old-leaf".to_string()),
            )
            .await
            .unwrap();

        let messages = memory.load("session-a").await.unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].display_text(), "root");
        assert_eq!(messages[1].display_text(), "old");
    }

    #[tokio::test]
    async fn create_branched_session_writes_selected_path_only() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let root = memory
            .append_message("source", Message::user("root"), None)
            .await
            .unwrap();
        let _old_leaf = memory
            .append_message("source", Message::assistant("old"), Some(&root))
            .await
            .unwrap();
        let context = memory
            .append_file_context(
                "source",
                SessionFileContextRecord {
                    path: "/workspace/app/src/lib.rs".to_string(),
                    content_fingerprint: "hash-a".to_string(),
                    source: crate::SessionFileContextSource::FileMentioned,
                    observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                    requires_reread: false,
                },
            )
            .await
            .unwrap();
        let _new_leaf = memory
            .append_message("source", Message::assistant("new"), Some(&root))
            .await
            .unwrap();

        memory
            .create_branched_session(
                "source",
                "target",
                SessionLeafTarget::Entry(context.clone()),
            )
            .await
            .unwrap();

        let messages = memory.load("target").await.unwrap();
        let transcript = memory.load_transcript("target").await.unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].display_text(), "root");
        assert_eq!(messages[1].display_text(), "old");
        assert!(
            transcript
                .entries
                .iter()
                .any(|entry| entry.file_context().is_some())
        );
        assert_eq!(
            transcript.default_leaf_id().as_deref(),
            Some(context.as_str())
        );
    }

    #[tokio::test]
    async fn create_branched_session_preserves_tool_output_artifact_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let root = memory
            .append_message("source", Message::user("run command"), None)
            .await
            .unwrap();
        let assistant = memory
            .append_message(
                "source",
                Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                    id: "tool-1".to_string(),
                    name: "bash".to_string(),
                    arguments: json!({ "command": "printf lots" }),
                    provider_data: serde_json::Value::Null,
                }]),
                Some(&root),
            )
            .await
            .unwrap();
        let artifact = json!({
            "path": "artifacts/tool-output/ab/hash.txt",
            "sha256": "hash",
            "bytes": 123_456,
            "strategy": "llm-summary"
        });
        let tool_result = memory
            .append_message(
                "source",
                Message::tool_result_with_details(
                    "tool-1",
                    "bash",
                    cersei_types::ToolResultContent::Text("summary plus pointer".to_string()),
                    false,
                    json!({ "raw_output_artifact": artifact.clone() }),
                ),
                Some(&assistant),
            )
            .await
            .unwrap();

        memory
            .create_branched_session("source", "target", SessionLeafTarget::Entry(tool_result))
            .await
            .unwrap();

        let messages = memory.load("target").await.unwrap();
        let stored_artifact = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == "tool-1")
            .map(|result| result.details["raw_output_artifact"].clone())
            .expect("tool result artifact metadata should be present");

        assert_eq!(stored_artifact, artifact);
    }

    #[tokio::test]
    async fn create_branched_session_preserves_compaction_entry() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("source", Message::user("old request"), None)
            .await
            .unwrap();
        memory
            .append_message("source", Message::assistant("old answer"), None)
            .await
            .unwrap();
        let kept = memory
            .append_message("source", Message::user("kept request"), None)
            .await
            .unwrap();
        let compaction = memory
            .append_compaction(
                "source",
                SessionCompaction {
                    summary: "summary of old request".to_string(),
                    first_kept_entry_id: Some(kept),
                    tokens_before: 456,
                    details: Some(SessionCompactionDetails {
                        status: Some(cersei_types::ContextCompactionStatus::Succeeded),
                        ..Default::default()
                    }),
                },
                None,
            )
            .await
            .unwrap();

        memory
            .create_branched_session(
                "source",
                "target",
                SessionLeafTarget::Entry(compaction.clone()),
            )
            .await
            .unwrap();

        let messages = memory.load("target").await.unwrap();
        let transcript = memory.load_transcript("target").await.unwrap();
        let stored = tokio::fs::read_to_string(temp.path().join("target.jsonl"))
            .await
            .unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].display_text(), "summary of old request");
        assert_eq!(messages[1].display_text(), "kept request");
        assert_eq!(transcript.entries.len(), 4);
        assert_eq!(transcript.entries[3].id(), compaction);
        assert_eq!(stored.matches("\"type\":\"message\"").count(), 3);
        assert_eq!(stored.matches("\"type\":\"compaction\"").count(), 1);
        assert!(stored.contains("\"firstKeptEntryId\""));
    }

    #[tokio::test]
    async fn create_branched_session_preserves_summary_with_external_source_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let root = memory
            .append_message("source", Message::user("root"), None)
            .await
            .unwrap();
        let abandoned = memory
            .append_message("source", Message::assistant("abandoned"), Some(&root))
            .await
            .unwrap();
        let summary = memory
            .append_branch_summary(
                "source",
                SessionBranchSummary {
                    summary: "[BRANCH_SUMMARY]\nabandoned branch context".to_string(),
                    source_leaf_id: abandoned,
                    target_leaf_id: Some(root.clone()),
                    message_count: 1,
                    custom_prompt: None,
                },
                SessionLeafTarget::Entry(root),
            )
            .await
            .unwrap();

        memory
            .create_branched_session(
                "source",
                "target",
                SessionLeafTarget::Entry(summary.clone()),
            )
            .await
            .unwrap();

        let messages = memory.load("target").await.unwrap();
        let transcript = memory.load_transcript("target").await.unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].display_text(), "root");
        assert_eq!(
            messages[1].display_text(),
            "[BRANCH_SUMMARY]\nabandoned branch context"
        );
        assert_eq!(
            transcript.entries.last().map(SessionEntry::id),
            Some(summary.as_str())
        );
    }

    #[tokio::test]
    async fn create_branched_session_rejects_existing_target_session() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("source", Message::user("root"), None)
            .await
            .unwrap();
        memory
            .append_message("target", Message::user("existing"), None)
            .await
            .unwrap();

        let error = memory
            .create_branched_session("source", "target", SessionLeafTarget::Default)
            .await
            .expect_err("branch target collision should be rejected");

        assert!(error.to_string().contains("already exists"));
        let messages = memory.load("target").await.unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].display_text(), "existing");
    }

    #[tokio::test]
    async fn create_branched_session_rejects_missing_source() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let error = memory
            .create_branched_session("missing", "target", SessionLeafTarget::Default)
            .await
            .expect_err("missing source should be rejected");

        assert!(error.to_string().contains("does not exist"));
        assert!(!temp.path().join("target.jsonl").exists());
    }

    #[tokio::test]
    async fn append_with_invalid_parent_does_not_create_header_only_session() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let error = memory
            .append_message("session-a", Message::user("orphan"), Some("missing-parent"))
            .await
            .expect_err("missing parent should be rejected");

        assert!(error.to_string().contains("missing-parent"));
        assert!(!temp.path().join("session-a.jsonl").exists());
    }

    #[tokio::test]
    async fn invalid_session_id_is_rejected_before_disk_access() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let error = memory
            .append_message("../outside", Message::user("bad"), None)
            .await
            .expect_err("path-like session id should be rejected");

        assert!(error.to_string().contains("Invalid session id"));
        assert!(!temp.path().join("..").join("outside.jsonl").exists());
    }

    #[tokio::test]
    async fn missing_active_leaf_returns_error() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("session-a", Message::user("root"), None)
            .await
            .unwrap();

        let error = memory
            .set_active_leaf_target(
                "session-a",
                SessionLeafTarget::Entry("missing-leaf".to_string()),
            )
            .await
            .expect_err("missing leaf should not silently produce an empty branch");

        assert!(error.to_string().contains("missing-leaf"));
    }

    #[tokio::test]
    async fn parent_cycle_returns_error() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let content = [
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "session-a",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            json!({
                "type": "message",
                "id": "a",
                "parentId": "b",
                "timestamp": "2026-06-02T08:23:49.000Z",
                "message": Message::user("a")
            }),
            json!({
                "type": "message",
                "id": "b",
                "parentId": "a",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "message": Message::assistant("b")
            }),
        ]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        tokio::fs::write(&path, format!("{content}\n"))
            .await
            .unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry("a".to_string()))
            .await
            .expect_err("parent cycles should be rejected");

        assert!(error.to_string().contains("parentId"));
    }

    #[tokio::test]
    async fn delete_clears_cached_active_leaf() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("session-a", Message::user("root"), None)
            .await
            .unwrap();
        let old_leaf = memory
            .append_message("session-a", Message::assistant("old"), None)
            .await
            .unwrap();
        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(old_leaf))
            .await
            .unwrap();
        memory.delete("session-a").await.unwrap();
        memory
            .append_message("session-a", Message::user("new root"), None)
            .await
            .unwrap();

        let messages = memory.load("session-a").await.unwrap();

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].display_text(), "new root");
    }

    #[tokio::test]
    async fn active_leaf_selection_persists_across_memory_reload() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let root = memory
            .append_message("session-a", Message::user("root"), None)
            .await
            .unwrap();
        memory
            .append_message("session-a", Message::assistant("new branch"), None)
            .await
            .unwrap();
        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(root.clone()))
            .await
            .unwrap();

        let reloaded = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        assert_eq!(
            reloaded.active_leaf_target("session-a").await.unwrap(),
            SessionLeafTarget::Entry(root)
        );
        let messages = reloaded.load("session-a").await.unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].display_text(), "root");
        let transcript = reloaded.load_transcript("session-a").await.unwrap();
        assert!(
            transcript
                .entries
                .iter()
                .any(|entry| matches!(entry, SessionEntry::ActiveLeaf { .. }))
        );
    }

    #[tokio::test]
    async fn active_leaf_selection_advances_to_appended_descendant_on_reload() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store(
                "session-a",
                &[Message::user("plan"), Message::assistant("draft")],
            )
            .await
            .unwrap();
        let selected_leaf = memory
            .load_transcript("session-a")
            .await
            .unwrap()
            .default_leaf_id()
            .unwrap();
        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(selected_leaf))
            .await
            .unwrap();
        memory
            .append_message("session-a", Message::user("continue"), None)
            .await
            .unwrap();
        let selection_id = memory
            .append_mode_selection(
                "session-a",
                ModeSelection::default_for_session_mode(cersei_types::SessionMode::Plan),
            )
            .await
            .unwrap();

        let reloaded = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let messages = reloaded.load("session-a").await.unwrap();

        assert_eq!(
            reloaded.active_leaf_target("session-a").await.unwrap(),
            SessionLeafTarget::Entry(selection_id)
        );
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[2].display_text(), "continue");
        reloaded
            .store(
                "session-a",
                &[
                    Message::user("plan"),
                    Message::assistant("draft"),
                    Message::user("continue"),
                    Message::assistant("continued"),
                ],
            )
            .await
            .expect("store should append to descendant selected after active leaf marker");
    }

    #[tokio::test]
    async fn load_transcript_exposes_entry_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
            )
            .await
            .unwrap();

        let transcript = memory.load_transcript("session-a").await.unwrap();

        assert_eq!(transcript.header.as_ref().unwrap().cwd, "/workspace/app");
        assert_eq!(transcript.entries.len(), 2);
        assert_eq!(
            transcript.entries[1].parent_id(),
            Some(transcript.entries[0].id())
        );
        assert_eq!(
            transcript.path.as_ref().unwrap(),
            &temp.path().join("session-a.jsonl")
        );
    }

    #[tokio::test]
    async fn append_message_links_to_existing_leaf() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let user_id = memory
            .append_message("session-a", Message::user("hello"), None)
            .await
            .unwrap();
        let assistant_id = memory
            .append_message("session-a", Message::assistant("hi"), None)
            .await
            .unwrap();

        let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        let lines = content
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();

        assert_eq!(lines.len(), 3);
        assert_eq!(lines[1]["id"], user_id);
        assert_eq!(lines[2]["id"], assistant_id);
        assert_eq!(lines[2]["parentId"], user_id);
    }

    #[tokio::test]
    async fn store_keeps_entry_ids_outside_messages() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store("session-a", &[Message::user("hello")])
            .await
            .unwrap();

        let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        let message = content
            .lines()
            .find(|line| line.contains("\"type\":\"message\""))
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .expect("message line should be stored");

        assert!(message["id"].as_str().is_some_and(|id| !id.is_empty()));
        assert!(message["message"].get("id").is_none());
    }

    #[tokio::test]
    async fn compaction_entry_projects_active_messages() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("session-a", Message::user("old request"), None)
            .await
            .unwrap();
        memory
            .append_message("session-a", Message::assistant("old answer"), None)
            .await
            .unwrap();
        let kept = memory
            .append_message("session-a", Message::user("kept request"), None)
            .await
            .unwrap();
        let compaction = memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "summary of old request".to_string(),
                    first_kept_entry_id: Some(kept.clone()),
                    tokens_before: 123,
                    details: Some(SessionCompactionDetails {
                        strategy: Some(cersei_types::ContextCompactionStrategy::LlmSummary),
                        read_files: vec!["crates/lib.rs:1-5".to_string()],
                        ..Default::default()
                    }),
                },
                None,
            )
            .await
            .unwrap();

        let messages = memory.load("session-a").await.unwrap();
        let transcript = memory.load_transcript("session-a").await.unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].display_text(), "summary of old request");
        assert_eq!(messages[1].display_text(), "kept request");
        assert_eq!(transcript.entries.len(), 4);
        assert_eq!(transcript.entries[3].id(), compaction);
        let persisted = transcript.entries[3]
            .compaction()
            .expect("compaction entry should be typed");
        assert_eq!(persisted.first_kept_entry_id, Some(kept.as_str()));
        assert_eq!(
            persisted
                .details
                .map(|details| details.read_files.clone())
                .unwrap_or_default(),
            vec!["crates/lib.rs:1-5".to_string()]
        );
        let stored = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        assert_eq!(stored.matches("\"type\":\"message\"").count(), 3);
        assert_eq!(stored.matches("\"type\":\"compaction\"").count(), 1);
        assert!(stored.contains("\"firstKeptEntryId\""));
        assert!(!stored.contains("\"retainedUserContext\""));
        assert!(stored.contains("kept request"));
        assert!(stored.contains("\"readFiles\":[\"crates/lib.rs:1-5\"]"));
    }

    #[tokio::test]
    async fn store_after_compaction_attaches_to_compaction_leaf() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("session-a", Message::user("old request"), None)
            .await
            .unwrap();
        let kept = memory
            .append_message("session-a", Message::assistant("kept answer"), None)
            .await
            .unwrap();
        let compaction = memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "summary".to_string(),
                    first_kept_entry_id: Some(kept),
                    tokens_before: 50,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();
        let mut projected = memory.load("session-a").await.unwrap();
        projected.push(Message::user("next request"));

        memory.store("session-a", &projected).await.unwrap();

        let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        let lines = content
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(lines.last().unwrap()["type"], "message");
        assert_eq!(lines.last().unwrap()["parentId"], compaction);

        let restored = memory.load("session-a").await.unwrap();
        assert_eq!(
            restored
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["summary", "kept answer", "next request"]
        );
    }

    #[tokio::test]
    async fn summary_only_compaction_projects_summary_then_later_messages() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("session-a", Message::user("old request"), None)
            .await
            .unwrap();
        memory
            .append_message("session-a", Message::assistant("old answer"), None)
            .await
            .unwrap();
        let compaction = memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "checkpoint summary".to_string(),
                    first_kept_entry_id: None,
                    tokens_before: 50,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();
        memory
            .append_message("session-a", Message::user("next request"), None)
            .await
            .unwrap();

        let restored = memory.load("session-a").await.unwrap();
        let transcript = memory.load_transcript("session-a").await.unwrap();
        let rows = transcript
            .tree_rows(&SessionLeafTarget::Default)
            .expect("tree rows should load");

        assert_eq!(
            restored
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["checkpoint summary", "next request"]
        );
        assert!(matches!(
            rows.iter()
                .find(|row| row.entry_id == compaction)
                .map(|row| row.kind),
            Some(crate::session_tree::SessionTreeRowKind::Compaction)
        ));
        assert!(rows.iter().any(|row| row.snippet == "old request"));
    }

    #[tokio::test]
    async fn store_after_summary_only_compaction_attaches_to_compaction_leaf() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("session-a", Message::user("old request"), None)
            .await
            .unwrap();
        let compaction = memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "summary".to_string(),
                    first_kept_entry_id: None,
                    tokens_before: 50,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();
        let mut projected = memory.load("session-a").await.unwrap();
        projected.push(Message::user("next request"));

        memory.store("session-a", &projected).await.unwrap();

        let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        let lines = content
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(lines.last().unwrap()["type"], "message");
        assert_eq!(lines.last().unwrap()["parentId"], compaction);

        let restored = memory.load("session-a").await.unwrap();
        assert_eq!(
            restored
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["summary", "next request"]
        );
    }

    #[tokio::test]
    async fn repeated_compaction_replaces_previous_checkpoint_projection() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let first_kept = memory
            .append_message("session-a", Message::user("old request"), None)
            .await
            .unwrap();
        memory
            .append_message("session-a", Message::assistant("kept answer"), None)
            .await
            .unwrap();
        memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "first summary".to_string(),
                    first_kept_entry_id: Some(first_kept),
                    tokens_before: 50,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();
        let second_kept = memory
            .append_message("session-a", Message::user("next request"), None)
            .await
            .unwrap();
        memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "second summary".to_string(),
                    first_kept_entry_id: Some(second_kept),
                    tokens_before: 80,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();

        let restored = memory.load("session-a").await.unwrap();

        assert_eq!(
            restored
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["second summary", "next request"]
        );
    }

    #[tokio::test]
    async fn compaction_first_kept_entry_can_be_assistant_message() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("session-a", Message::user("old request"), None)
            .await
            .unwrap();
        let kept = memory
            .append_message("session-a", Message::assistant("kept answer"), None)
            .await
            .unwrap();

        memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "summary".to_string(),
                    first_kept_entry_id: Some(kept),
                    tokens_before: 50,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();

        let restored = memory.load("session-a").await.unwrap();

        assert_eq!(
            restored
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["summary", "kept answer"]
        );
    }

    #[tokio::test]
    async fn compaction_first_kept_entry_can_be_branch_summary() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let root = memory
            .append_message("session-a", Message::user("root request"), None)
            .await
            .unwrap();
        let abandoned = memory
            .append_message(
                "session-a",
                Message::assistant("abandoned answer"),
                Some(&root),
            )
            .await
            .unwrap();
        let summary = memory
            .append_branch_summary(
                "session-a",
                SessionBranchSummary {
                    summary: "branch summary context".to_string(),
                    source_leaf_id: abandoned,
                    target_leaf_id: Some(root.clone()),
                    message_count: 1,
                    custom_prompt: None,
                },
                SessionLeafTarget::Entry(root),
            )
            .await
            .unwrap();

        memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "compacted root".to_string(),
                    first_kept_entry_id: Some(summary),
                    tokens_before: 50,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();

        let restored = memory.load("session-a").await.unwrap();

        assert_eq!(
            restored
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["compacted root", "branch summary context"]
        );
    }

    #[tokio::test]
    async fn compaction_first_kept_entry_rejects_compaction_entry() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let kept = memory
            .append_message("session-a", Message::user("kept request"), None)
            .await
            .unwrap();
        let previous_compaction = memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "first summary".to_string(),
                    first_kept_entry_id: Some(kept),
                    tokens_before: 50,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();

        let error = memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "second summary".to_string(),
                    first_kept_entry_id: Some(previous_compaction),
                    tokens_before: 80,
                    details: None,
                },
                None,
            )
            .await
            .expect_err("compaction boundary should point at an original suffix entry");

        assert!(
            error
                .to_string()
                .contains("reference a message or branch summary")
        );
    }

    #[tokio::test]
    async fn store_rejects_rewrite_inside_compacted_projection() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .append_message("session-a", Message::user("old request"), None)
            .await
            .unwrap();
        memory
            .append_message("session-a", Message::assistant("kept answer"), None)
            .await
            .unwrap();
        let later_kept = memory
            .append_message("session-a", Message::user("later kept"), None)
            .await
            .unwrap();
        memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "summary".to_string(),
                    first_kept_entry_id: Some(later_kept),
                    tokens_before: 50,
                    details: None,
                },
                None,
            )
            .await
            .unwrap();

        let error = memory
            .store(
                "session-a",
                &[
                    Message::user("summary"),
                    Message::assistant("kept answer"),
                    Message::user("different branch"),
                ],
            )
            .await
            .expect_err("store should reject rewrites inside compacted projections");

        assert!(error.to_string().contains("cannot rewrite"));
    }

    #[tokio::test]
    async fn null_first_kept_entry_id_loads_as_summary_only_compaction() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let content = [
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "session-a",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            json!({
                "type": "message",
                "id": "root",
                "parentId": null,
                "timestamp": "2026-06-02T08:23:49.000Z",
                "message": Message::user("root")
            }),
            json!({
                "type": "compaction",
                "id": "compact",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "summary": "summary",
                "firstKeptEntryId": null,
                "tokensBefore": 10
            }),
        ]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        tokio::fs::write(&path, format!("{content}\n"))
            .await
            .unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let messages = memory.load("session-a").await.unwrap();

        assert_eq!(
            messages
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["summary"]
        );
    }

    #[tokio::test]
    async fn untyped_jsonl_returns_error() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        tokio::fs::write(
            &path,
            format!("{}\n", json!({ "role": "user", "content": "untyped" })),
        )
        .await
        .unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .load("session-a")
            .await
            .expect_err("untyped JSONL should not be accepted");

        assert!(error.to_string().contains("typed entry kind"));
    }

    #[tokio::test]
    async fn untyped_jsonl_append_rejects_without_rewriting() {
        append_message_rejects_without_rewriting(
            format!("{}\n", json!({ "role": "user", "content": "untyped" })),
            "typed entry kind",
        )
        .await;
    }

    #[tokio::test]
    async fn untyped_jsonl_store_rejects_without_rewriting() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let raw = format!("{}\n", json!({ "role": "user", "content": "untyped" }));
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .store("session-a", &[Message::user("new")])
            .await
            .expect_err("store should reject untyped JSONL before writing");

        assert!(error.to_string().contains("typed entry kind"));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
    }

    #[tokio::test]
    async fn untyped_jsonl_empty_store_rejects_without_rewriting() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let raw = format!("{}\n", json!({ "role": "user", "content": "untyped" }));
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .store("session-a", &[])
            .await
            .expect_err("empty store should still reject untyped JSONL");

        assert!(error.to_string().contains("typed entry kind"));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
    }

    #[tokio::test]
    async fn header_id_mismatch_append_rejects_without_rewriting() {
        let raw = jsonl_lines([
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "other-session",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            canonical_message("root", None, "root"),
        ]);

        append_message_rejects_without_rewriting(raw, "does not match session id").await;
    }

    #[tokio::test]
    async fn header_id_mismatch_empty_store_rejects_without_rewriting() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let raw = jsonl_lines([
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "other-session",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            canonical_message("root", None, "root"),
        ]);
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .store("session-a", &[])
            .await
            .expect_err("empty store should reject header/session mismatch");

        assert!(error.to_string().contains("does not match session id"));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
    }

    #[tokio::test]
    async fn header_id_mismatch_branch_rejects_without_creating_target() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("source.jsonl");
        let raw = jsonl_lines([
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "other-session",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            canonical_message("root", None, "root"),
        ]);
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .create_branched_session("source", "target", SessionLeafTarget::Default)
            .await
            .expect_err("branching should reject header/session mismatch");

        assert!(error.to_string().contains("does not match session id"));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
        assert!(!temp.path().join("target.jsonl").exists());
    }

    #[tokio::test]
    async fn empty_existing_jsonl_append_rejects_without_rewriting() {
        append_message_rejects_without_rewriting(String::new(), "empty").await;
    }

    #[tokio::test]
    async fn header_after_entry_append_rejects_without_rewriting() {
        append_message_rejects_without_rewriting(
            jsonl_lines([canonical_message("root", None, "root"), canonical_header()]),
            "before the session header",
        )
        .await;
    }

    #[tokio::test]
    async fn duplicate_header_append_rejects_without_rewriting() {
        append_message_rejects_without_rewriting(
            jsonl_lines([canonical_header(), canonical_header()]),
            "duplicate session header",
        )
        .await;
    }

    #[tokio::test]
    async fn empty_entry_id_append_rejects_without_rewriting() {
        append_message_rejects_without_rewriting(
            jsonl_lines([canonical_header(), canonical_message("", None, "root")]),
            "empty id",
        )
        .await;
    }

    #[tokio::test]
    async fn malformed_compaction_append_rejects_without_rewriting() {
        append_message_rejects_without_rewriting(
            jsonl_lines([
                canonical_header(),
                canonical_message("root", None, "root"),
                json!({
                    "type": "compaction",
                    "id": "compact",
                    "parentId": "root",
                    "timestamp": "2026-06-02T08:23:50.000Z",
                    "summary": "summary",
                    "firstKeptEntryId": "missing",
                    "tokensBefore": 10
                }),
            ]),
            "missing firstKeptEntryId",
        )
        .await;
    }

    #[tokio::test]
    async fn malformed_compaction_branch_rejects_without_creating_target() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("source.jsonl");
        let raw = jsonl_lines([
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "source",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            canonical_message("root", None, "root"),
            json!({
                "type": "compaction",
                "id": "compact",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "summary": "summary",
                "firstKeptEntryId": "missing",
                "tokensBefore": 10
            }),
        ]);
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .create_branched_session("source", "target", SessionLeafTarget::Default)
            .await
            .expect_err("branching should reject malformed source JSONL");

        assert!(error.to_string().contains("missing firstKeptEntryId"));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
        assert!(!temp.path().join("target.jsonl").exists());
    }

    #[tokio::test]
    async fn sessions_counts_message_entries() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
            )
            .await
            .unwrap();

        let sessions = memory.sessions().await.unwrap();

        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].id, "session-a");
        assert_eq!(sessions[0].title, "hello");
        assert_eq!(sessions[0].message_count, 2);
        assert_eq!(
            sessions[0].cwd.as_deref(),
            Some(Path::new("/workspace/app"))
        );
        assert_eq!(
            sessions[0].path.as_ref().unwrap(),
            &temp.path().join("session-a.jsonl")
        );
    }

    #[tokio::test]
    async fn sessions_use_active_projection_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let content = [
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION,
                "id": "session-a",
                "timestamp": "2026-06-02T08:23:48.000Z",
                "cwd": "/workspace/app"
            }),
            json!({
                "type": "message",
                "id": "old",
                "parentId": null,
                "timestamp": "2026-06-02T08:23:49.000Z",
                "message": Message::user("old request")
            }),
            json!({
                "type": "message",
                "id": "old-answer",
                "parentId": "old",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "message": Message::assistant("old answer")
            }),
            json!({
                "type": "message",
                "id": "kept",
                "parentId": "old-answer",
                "timestamp": "2026-06-02T08:23:51.000Z",
                "message": Message::assistant("kept answer")
            }),
            json!({
                "type": "compaction",
                "id": "compact",
                "parentId": "kept",
                "timestamp": "2026-06-02T08:23:52.000Z",
                "summary": "summary title",
                "firstKeptEntryId": "kept",
                "tokensBefore": 100
            }),
        ]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        tokio::fs::write(&path, format!("{content}\n"))
            .await
            .unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let sessions = memory.sessions().await.unwrap();

        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].message_count, 2);
        assert_eq!(sessions[0].title, "summary title");
        assert_eq!(
            sessions[0]
                .updated_at
                .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            "2026-06-02T08:23:52.000Z"
        );
    }
}
