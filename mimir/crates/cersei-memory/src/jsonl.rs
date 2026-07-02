//! JSONL memory backend.

use crate::session_tree::{
    ProjectedMessage, SessionBranchSummary, SessionEntry, SessionFileContextRecord, SessionHeader,
    SessionLeafTarget, SessionMoveOutcome, SessionProjectionSnapshot, SessionTranscript,
    SessionTreeSnapshot, TREE_SESSION_VERSION, parse_tree,
};
use crate::{
    Memory, SessionAppendItem, SessionAppendOutcome, SessionAppendParent, SessionAppendResult,
    SessionCheckpointError, SessionCheckpointOutcome, SessionCheckpointResult,
    append::{append_error, build_append_entries},
    is_valid_session_id,
};
use async_trait::async_trait;
use cersei_types::{CerseiError, MemoryEntry, Message, Result, Role, SessionInfo};
use parking_lot::Mutex;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::{io::AsyncWriteExt, sync::Mutex as AsyncMutex};

/// File-based memory backend using tree-shaped JSONL.
///
/// Each session is stored as a `.jsonl` file with a session header followed by
/// append-only typed entries linked through `parentId`.
#[derive(Clone)]
pub struct JsonlMemory {
    dir: PathBuf,
    cwd: String,
    cached: Arc<Mutex<HashMap<String, CachedSession>>>,
    session_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
}

impl std::fmt::Debug for JsonlMemory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("JsonlMemory")
            .field("dir", &self.dir)
            .field("cwd", &self.cwd)
            .finish_non_exhaustive()
    }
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
            cached: Arc::new(Mutex::new(HashMap::new())),
            session_locks: Arc::new(Mutex::new(HashMap::new())),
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
            cached: Arc::new(Mutex::new(HashMap::new())),
            session_locks: Arc::new(Mutex::new(HashMap::new())),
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

    fn session_lock(&self, session_id: &str) -> Arc<AsyncMutex<()>> {
        self.session_locks
            .lock()
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(AsyncMutex::new(())))
            .clone()
    }

    fn validate_session_id(&self, session_id: &str) -> Result<()> {
        self.checked_session_path(session_id).map(|_| ())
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

    async fn ensure_cached(&self, session_id: &str) -> Result<()> {
        if self.cached.lock().contains_key(session_id) {
            return Ok(());
        }

        let transcript = self.load_tree(session_id).await?;
        let active_leaf = transcript.active_leaf_target();
        self.cached.lock().insert(
            session_id.to_string(),
            CachedSession {
                transcript,
                active_leaf,
                generation: 0,
            },
        );
        Ok(())
    }

    fn cached_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        self.cached
            .lock()
            .get(session_id)
            .map(|session| session.transcript.clone())
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))
    }

    fn cached_active_leaf(&self, session_id: &str) -> Result<SessionLeafTarget> {
        self.cached
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))
    }

    fn cached_generation(&self, session_id: &str) -> Result<u64> {
        self.cached
            .lock()
            .get(session_id)
            .map(|session| session.generation)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))
    }

    fn cache_header(&self, session_id: &str, header: SessionHeader) {
        if let Some(session) = self.cached.lock().get_mut(session_id) {
            session.transcript.header = Some(header);
            if session.transcript.path.is_none() {
                session.transcript.path = Some(self.session_path(session_id));
            }
        }
    }

    fn cache_entry(&self, session_id: &str, entry: SessionEntry) {
        let active_leaf = entry
            .active_leaf_target()
            .unwrap_or_else(|| SessionLeafTarget::Entry(entry.id().to_string()));
        if let Some(session) = self.cached.lock().get_mut(session_id) {
            session.transcript.entries.push(entry);
            session.active_leaf = active_leaf;
            session.generation = session.generation.saturating_add(1);
        }
    }

    fn cache_active_leaf(&self, session_id: &str, active_leaf: SessionLeafTarget) {
        if let Some(session) = self.cached.lock().get_mut(session_id) {
            session.active_leaf = active_leaf;
        }
    }

    fn cached_projection(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))?;
        Ok(Arc::new(SessionProjectionSnapshot::from_transcript(
            session_id.to_string(),
            session.generation,
            &session.transcript,
            active_leaf,
        )?))
    }

    fn normalize_cached_target(
        &self,
        session_id: &str,
        target: &SessionLeafTarget,
    ) -> Result<SessionLeafTarget> {
        let transcript = self.cached_transcript(session_id)?;
        normalize_target(&transcript, target)
    }

    fn new_header(&self, session_id: &str) -> SessionHeader {
        SessionHeader {
            entry_type: "session".to_string(),
            version: TREE_SESSION_VERSION,
            id: session_id.to_string(),
            timestamp: timestamp(),
            cwd: self.cwd.clone(),
        }
    }

    /// Loads the full tree-shaped transcript for a session.
    ///
    /// # Errors
    /// Returns an error if the session file cannot be read or parsed.
    pub async fn load_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.ensure_cached(session_id).await?;
        self.cached_transcript(session_id)
    }

    /// Loads only the active root-to-leaf path for a session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or the active path is invalid.
    pub async fn load_active_path(&self, session_id: &str) -> Result<Vec<Message>> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.load_active_path_locked(session_id).await
    }

    async fn load_active_path_locked(&self, session_id: &str) -> Result<Vec<Message>> {
        self.ensure_cached(session_id).await?;
        let loaded = self.cached_transcript(session_id)?;
        let active_leaf = self.cached_active_leaf(session_id)?;
        if matches!(active_leaf, SessionLeafTarget::Root) {
            return Ok(Vec::new());
        }
        let path = loaded.active_path_entries(&active_leaf)?;
        let messages = loaded.active_model_messages(&active_leaf)?;
        self.cache_active_leaf(
            session_id,
            SessionLeafTarget::from_path(path.last().map(|entry| entry.id())),
        );
        Ok(messages)
    }

    /// Returns the active leaf target for a session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or parsed.
    pub async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.active_leaf_target_locked(session_id).await
    }

    async fn active_leaf_target_locked(&self, session_id: &str) -> Result<SessionLeafTarget> {
        self.ensure_cached(session_id).await?;
        self.cached_active_leaf(session_id)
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
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.set_active_leaf_target_locked(session_id, target).await
    }

    async fn set_active_leaf_target_locked(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        self.ensure_cached(session_id).await?;
        let loaded = self.cached_transcript(session_id)?;
        let active_path = loaded.active_path_entries(&target)?;
        let active_leaf = SessionLeafTarget::from_path(active_path.last().map(|entry| entry.id()));
        if loaded.header.is_none() {
            let header = self.new_header(session_id);
            self.append_entry(session_id, &header).await?;
            self.cache_header(session_id, header);
        }
        let entry = self
            .append_stored_active_leaf(session_id, active_leaf.resolved_entry_id(&loaded))
            .await?;
        self.cache_entry(session_id, entry);
        self.cache_active_leaf(session_id, active_leaf);
        Ok(())
    }

    /// Builds indexed tree rows for a live session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or the active target is invalid.
    pub async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionTreeSnapshot>> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.ensure_cached(session_id).await?;
        let active_leaf = self.normalize_cached_target(session_id, &active_leaf)?;
        let transcript = self.cached_transcript(session_id)?;
        let generation = self.cached_generation(session_id)?;
        Ok(Arc::new(SessionTreeSnapshot::from_transcript(
            session_id.to_string(),
            generation,
            &transcript,
            active_leaf,
        )?))
    }

    /// Builds the model-visible active projection for a live session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or projected.
    pub async fn project_session(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.ensure_cached(session_id).await?;
        let active_leaf = self.normalize_cached_target(session_id, &active_leaf)?;
        self.cached_projection(session_id, active_leaf)
    }

    /// Moves the active leaf and returns the resulting live projection.
    ///
    /// # Errors
    /// Returns an error if the target is invalid or persistence fails.
    pub async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<SessionBranchSummary>,
    ) -> Result<SessionMoveOutcome> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.ensure_cached(session_id).await?;
        self.move_active_leaf_locked(session_id, new_leaf, summary)
            .await
    }

    async fn move_active_leaf_locked(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<SessionBranchSummary>,
    ) -> Result<SessionMoveOutcome> {
        let loaded = self.cached_transcript(session_id)?;
        let active_leaf = normalize_target(&loaded, &new_leaf)?;
        let current_leaf = self.cached_active_leaf(session_id)?;
        let summary = summary.filter(|summary| !summary.summary.trim().is_empty());
        let changed = current_leaf != active_leaf || summary.is_some();
        if changed {
            if loaded.header.is_none() {
                let header = self.new_header(session_id);
                self.append_entry(session_id, &header).await?;
                self.cache_header(session_id, header);
            }
            let parent_id = active_leaf.resolved_entry_id(&loaded);
            let active_entry = self
                .append_stored_active_leaf(session_id, parent_id.clone())
                .await?;
            self.cache_entry(session_id, active_entry);
            self.cache_active_leaf(session_id, active_leaf.clone());

            if let Some(summary) = summary {
                let id = uuid::Uuid::new_v4().to_string();
                let entry = SessionEntry::new_branch_summary(id, parent_id, timestamp(), summary);
                self.append_entry(session_id, &entry).await?;
                self.cache_entry(session_id, entry);
            }
        }
        let active_leaf = self.cached_active_leaf(session_id)?;
        let projection = self.cached_projection(session_id, active_leaf)?;
        Ok(SessionMoveOutcome {
            changed,
            projection,
        })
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
        self.validate_session_id(source_session_id)?;
        self.validate_session_id(target_session_id)?;
        let (first_id, second_id) = if source_session_id <= target_session_id {
            (source_session_id, target_session_id)
        } else {
            (target_session_id, source_session_id)
        };
        let first_lock = self.session_lock(first_id);
        let second_lock = (first_id != second_id).then(|| self.session_lock(second_id));
        let _first_guard = first_lock.lock().await;
        let _second_guard = match &second_lock {
            Some(lock) => Some(lock.lock().await),
            None => None,
        };

        let source_path = self.checked_session_path(source_session_id)?;
        let target_path = self.checked_session_path(target_session_id)?;
        if !tokio::fs::try_exists(source_path).await? {
            return Err(CerseiError::Config(format!(
                "Source session '{source_session_id}' does not exist"
            )));
        }
        if tokio::fs::try_exists(&target_path).await?
            || self.cached.lock().contains_key(target_session_id)
        {
            return Err(CerseiError::Config(format!(
                "Target session '{target_session_id}' already exists"
            )));
        }

        self.ensure_cached(source_session_id).await?;
        let loaded = self.cached_transcript(source_session_id)?;
        let active_path = loaded.active_path_entries(&target)?;
        let active_leaf = SessionLeafTarget::from_path(active_path.last().map(|entry| entry.id()));
        let header = self.new_header(target_session_id);
        self.append_entry(target_session_id, &header).await?;

        let mut target_entries = Vec::with_capacity(active_path.len());
        for entry in &active_path {
            let entry = (*entry).clone();
            self.append_entry(target_session_id, &entry).await?;
            target_entries.push(entry);
        }

        self.cached.lock().insert(
            target_session_id.to_string(),
            CachedSession {
                transcript: SessionTranscript {
                    header: Some(header),
                    entries: target_entries,
                    path: Some(target_path),
                },
                active_leaf,
                generation: 1,
            },
        );
        Ok(())
    }

    async fn open_append_file(&self, session_id: &str) -> Result<tokio::fs::File> {
        tokio::fs::create_dir_all(&self.dir).await?;
        let path = self.checked_session_path(session_id)?;
        Ok(tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .await?)
    }

    async fn write_json_line<T>(file: &mut tokio::fs::File, entry: &T) -> Result<()>
    where
        T: Serialize + Sync,
    {
        let mut line = serde_json::to_string(entry)?;
        line.push('\n');
        file.write_all(line.as_bytes()).await?;
        Ok(())
    }

    async fn append_entry<T>(&self, session_id: &str, entry: &T) -> Result<()>
    where
        T: Serialize + Sync,
    {
        let mut file = self.open_append_file(session_id).await?;
        Self::write_json_line(&mut file, entry).await
    }

    async fn append_stored_active_leaf(
        &self,
        session_id: &str,
        target_leaf_id: Option<String>,
    ) -> Result<SessionEntry> {
        let id = uuid::Uuid::new_v4().to_string();
        let entry = SessionEntry::new_active_leaf(id.clone(), timestamp(), target_leaf_id);
        self.append_entry(session_id, &entry).await?;
        Ok(entry)
    }

    /// Append typed entries to a session transcript.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> SessionAppendResult {
        self.validate_session_id(session_id)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.append_entries_locked(session_id, parent, items).await
    }

    async fn append_entries_locked(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> SessionAppendResult {
        self.ensure_cached(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let (header_present, entries) = {
            let cached = self.cached.lock();
            let session = cached.get(session_id).ok_or_else(|| {
                append_error(
                    0,
                    Vec::new(),
                    CerseiError::Config(format!("Session '{session_id}' is not loaded")),
                )
            })?;
            (
                session.transcript.header.is_some(),
                build_append_entries(
                    &session.transcript,
                    session.active_leaf.clone(),
                    parent,
                    items,
                    || uuid::Uuid::new_v4().to_string(),
                    timestamp,
                )
                .map_err(|source| append_error(0, Vec::new(), source))?,
            )
        };
        if entries.is_empty() {
            return Ok(SessionAppendOutcome::default());
        }

        let mut file = self
            .open_append_file(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        if !header_present {
            let header = self.new_header(session_id);
            Self::write_json_line(&mut file, &header)
                .await
                .map_err(|source| append_error(0, Vec::new(), source))?;
            self.cache_header(session_id, header);
        }

        let mut entry_ids = Vec::with_capacity(entries.len());
        for entry in &entries {
            if let Err(source) = Self::write_json_line(&mut file, entry).await {
                return Err(append_error(entry_ids.len(), entry_ids, source));
            }
            entry_ids.push(entry.id().to_string());
            self.cache_entry(session_id, entry.clone());
        }

        Ok(SessionAppendOutcome { entry_ids })
    }

    /// Checkpoint messages and file context records for a session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read, validated, or written.
    pub async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        self.validate_session_id(session_id)
            .map_err(|source| checkpoint_error(0, 0, source))?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        self.checkpoint_locked(session_id, messages, file_contexts)
            .await
    }

    #[allow(clippy::too_many_lines)]
    async fn checkpoint_locked(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        self.ensure_cached(session_id)
            .await
            .map_err(|source| checkpoint_error(0, 0, source))?;
        let (header_present, active_leaf_id, existing_messages) = {
            let cached = self.cached.lock();
            let session = cached.get(session_id).ok_or_else(|| {
                checkpoint_error(
                    0,
                    0,
                    CerseiError::Config(format!("Session '{session_id}' is not loaded")),
                )
            })?;
            let active_leaf_id = session
                .active_leaf
                .clone()
                .entry_id_or_else(|| session.transcript.default_leaf_id());
            let active_target = SessionLeafTarget::from_owned(active_leaf_id.clone());
            session
                .transcript
                .active_path_entries(&active_target)
                .map_err(|source| checkpoint_error(0, 0, source))?;
            let existing_messages = session
                .transcript
                .active_projection(&active_target)
                .map_err(|source| checkpoint_error(0, 0, source))?;
            (
                session.transcript.header.is_some(),
                active_leaf_id,
                existing_messages,
            )
        };
        let common_len = common_prefix_len(&existing_messages, messages);
        if common_len < existing_messages.len() {
            return Err(checkpoint_error(
                0,
                0,
                CerseiError::Config(
                    "Session checkpoint cannot rewrite the active projected transcript".to_string(),
                ),
            ));
        }

        if header_present && common_len == messages.len() && file_contexts.is_empty() {
            return Ok(SessionCheckpointOutcome::default());
        }

        let mut file = self
            .open_append_file(session_id)
            .await
            .map_err(|source| checkpoint_error(0, 0, source))?;
        if !header_present {
            let header = self.new_header(session_id);
            Self::write_json_line(&mut file, &header)
                .await
                .map_err(|source| checkpoint_error(0, 0, source))?;
            self.cache_header(session_id, header);
        }

        let mut parent_id = active_leaf_id;
        let mut appended_messages = 0usize;
        let mut appended_file_contexts = 0usize;

        for message in &messages[common_len..] {
            let id = uuid::Uuid::new_v4().to_string();
            let entry = SessionEntry::new_message(
                id.clone(),
                parent_id.clone(),
                timestamp(),
                message.clone(),
            );
            if let Err(source) = Self::write_json_line(&mut file, &entry).await {
                return Err(checkpoint_error(
                    appended_messages,
                    appended_file_contexts,
                    source,
                ));
            }
            parent_id = Some(id);
            self.cache_entry(session_id, entry);
            appended_messages = appended_messages.saturating_add(1);
        }

        for context in file_contexts {
            if let Err(source) = validate_file_context_record(context) {
                return Err(checkpoint_error(
                    appended_messages,
                    appended_file_contexts,
                    source,
                ));
            }
            let id = uuid::Uuid::new_v4().to_string();
            let entry = SessionEntry::new_file_context(
                id.clone(),
                parent_id.clone(),
                timestamp(),
                context.clone(),
            );
            if let Err(source) = Self::write_json_line(&mut file, &entry).await {
                return Err(checkpoint_error(
                    appended_messages,
                    appended_file_contexts,
                    source,
                ));
            }
            parent_id = Some(id);
            self.cache_entry(session_id, entry);
            appended_file_contexts = appended_file_contexts.saturating_add(1);
        }

        Ok(SessionCheckpointOutcome {
            appended_messages,
            appended_file_contexts,
        })
    }
}

#[async_trait]
impl Memory for JsonlMemory {
    async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        JsonlMemory::checkpoint(self, session_id, messages, file_contexts).await
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        self.load_active_path(session_id).await
    }

    async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        entries: &[SessionAppendItem],
    ) -> SessionAppendResult {
        JsonlMemory::append_entries(self, session_id, parent, entries).await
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

    async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionTreeSnapshot>> {
        JsonlMemory::tree_snapshot(self, session_id, active_leaf).await
    }

    async fn project_session(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        JsonlMemory::project_session(self, session_id, active_leaf).await
    }

    async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<SessionBranchSummary>,
    ) -> Result<SessionMoveOutcome> {
        JsonlMemory::move_active_leaf(self, session_id, new_leaf, summary).await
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
                let session_lock = self.session_lock(&id);
                let _guard = session_lock.lock().await;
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
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        let path = self.checked_session_path(session_id)?;
        if path.exists() {
            tokio::fs::remove_file(&path).await?;
        }
        self.cached.lock().remove(session_id);
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct CachedSession {
    transcript: SessionTranscript,
    active_leaf: SessionLeafTarget,
    generation: u64,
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
    if let Ok(info) = session_info_from_jsonl(&id, path, &content, file_created_at, file_updated_at)
    {
        return Ok(info);
    }

    let transcript = parse_tree(&content)?;
    validate_header_session_id(&transcript, &id)?;
    session_info_from_transcript(id, path, &transcript, file_created_at, file_updated_at)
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
            Some("message") => entries.push(summary_message_entry(&value)?),
            Some("compaction") => entries.push(summary_compaction_entry(&value)?),
            Some("branch_summary") => entries.push(summary_branch_summary_entry(&value)?),
            Some(
                "file_context" | "mode_selection" | "prompt_command" | "run_lifecycle"
                | "plan_lifecycle",
            ) => entries.push(summary_non_projected_entry(&value)?),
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

fn summary_message_entry(value: &serde_json::Value) -> Result<SessionSummaryEntry> {
    let id = required_json_string(value, "id")?;
    let parent_id = optional_json_string(value, "parentId");
    let timestamp = required_json_string(value, "timestamp")?;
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

fn summary_compaction_entry(value: &serde_json::Value) -> Result<SessionSummaryEntry> {
    Ok(SessionSummaryEntry {
        id: required_json_string(value, "id")?,
        parent_id: optional_json_string(value, "parentId"),
        timestamp: required_json_string(value, "timestamp")?,
        projection: Some(SessionSummaryProjection::Compaction {
            summary: required_json_string(value, "summary")?,
            first_kept_entry_id: optional_json_string(value, "firstKeptEntryId"),
        }),
    })
}

fn summary_branch_summary_entry(value: &serde_json::Value) -> Result<SessionSummaryEntry> {
    Ok(SessionSummaryEntry {
        id: required_json_string(value, "id")?,
        parent_id: optional_json_string(value, "parentId"),
        timestamp: required_json_string(value, "timestamp")?,
        projection: Some(SessionSummaryProjection::UserSummary(required_json_string(
            value, "summary",
        )?)),
    })
}

fn summary_non_projected_entry(value: &serde_json::Value) -> Result<SessionSummaryEntry> {
    Ok(SessionSummaryEntry {
        id: required_json_string(value, "id")?,
        parent_id: optional_json_string(value, "parentId"),
        timestamp: required_json_string(value, "timestamp")?,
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
    use crate::{
        SessionBranchSummary, SessionCompaction, SessionCompactionDetails, new_session_id,
        sanitize_session_cwd,
    };
    use cersei_types::ModeSelection;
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

    fn first_test_entry_id(outcome: SessionAppendOutcome) -> Result<String> {
        outcome
            .entry_ids
            .into_iter()
            .next()
            .ok_or_else(|| CerseiError::Config("test append did not write an entry".to_string()))
    }

    async fn write_test_message_entry(
        memory: &JsonlMemory,
        session_id: &str,
        message: Message,
        parent_id: Option<&str>,
    ) -> Result<String> {
        let parent = parent_id.map_or(SessionAppendParent::Active, |id| {
            SessionAppendParent::Target(SessionLeafTarget::entry(id))
        });
        first_test_entry_id(
            memory
                .append_entries(session_id, parent, &[SessionAppendItem::Message(message)])
                .await?,
        )
    }

    async fn write_test_compaction_entry(
        memory: &JsonlMemory,
        session_id: &str,
        compaction: SessionCompaction,
        parent_id: Option<&str>,
    ) -> Result<String> {
        let parent = parent_id.map_or(SessionAppendParent::Active, |id| {
            SessionAppendParent::Target(SessionLeafTarget::entry(id))
        });
        first_test_entry_id(
            memory
                .append_entries(
                    session_id,
                    parent,
                    &[SessionAppendItem::Compaction(compaction)],
                )
                .await?,
        )
    }

    async fn write_test_branch_summary_entry(
        memory: &JsonlMemory,
        session_id: &str,
        summary: SessionBranchSummary,
        parent: SessionLeafTarget,
    ) -> Result<String> {
        first_test_entry_id(
            memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Target(parent),
                    &[SessionAppendItem::BranchSummary(summary)],
                )
                .await?,
        )
    }

    async fn write_test_mode_selection_entry(
        memory: &JsonlMemory,
        session_id: &str,
        selection: ModeSelection,
    ) -> Result<String> {
        first_test_entry_id(
            memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::ModeSelection(selection)],
                )
                .await?,
        )
    }

    async fn append_message_rejects_without_rewriting(raw: String, expected_error: &str) {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = write_test_message_entry(&memory, "session-a", Message::user("new"), None)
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
    async fn checkpoint_creates_tree_jsonl() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .checkpoint(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
                &[],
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
    async fn checkpoint_appends_only_new_messages() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .checkpoint("session-a", &[Message::user("hello")], &[])
            .await
            .unwrap();
        memory
            .checkpoint(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
                &[],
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
            .checkpoint("session-a", &[Message::user("hello")], &[])
            .await
            .unwrap();
        let selection_id = write_test_mode_selection_entry(&memory, "session-a", selection.clone())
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

        write_test_message_entry(&memory, "session-a", Message::assistant("hi"), None)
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
    async fn checkpoint_writes_messages_and_file_contexts_on_active_chain() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let outcome = memory
            .checkpoint(
                "session-a",
                &[Message::user("hello")],
                &[
                    SessionFileContextRecord {
                        path: "/workspace/app/src/lib.rs".to_string(),
                        content_fingerprint: "hash-a".to_string(),
                        source: crate::SessionFileContextSource::ReadTool,
                        observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                        requires_reread: false,
                    },
                    SessionFileContextRecord {
                        path: "/workspace/app/src/main.rs".to_string(),
                        content_fingerprint: "hash-b".to_string(),
                        source: crate::SessionFileContextSource::FileMentioned,
                        observed_at: "2026-06-24T12:02:00.000Z".to_string(),
                        requires_reread: true,
                    },
                ],
            )
            .await
            .unwrap();

        let messages = memory.load("session-a").await.unwrap();
        let transcript = memory.load_transcript("session-a").await.unwrap();
        let stored = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();

        assert_eq!(outcome.appended_messages, 1);
        assert_eq!(outcome.appended_file_contexts, 2);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].display_text(), "hello");
        assert_eq!(transcript.entries.len(), 3);
        assert_eq!(
            transcript.entries[1].parent_id(),
            Some(transcript.entries[0].id())
        );
        assert_eq!(
            transcript.entries[2].parent_id(),
            Some(transcript.entries[1].id())
        );
        assert_eq!(
            transcript
                .entries
                .last()
                .and_then(SessionEntry::file_context)
                .map(|context| context.path.as_str()),
            Some("/workspace/app/src/main.rs")
        );
        assert_eq!(
            transcript.default_leaf_id().as_deref(),
            Some(transcript.entries[2].id())
        );
        assert!(stored.contains("\"type\":\"file_context\""));
        assert!(stored.contains("\"source\":\"read_tool\""));
        assert!(stored.contains("\"source\":\"file_mentioned\""));
        assert!(stored.contains("\"requiresReread\":true"));
    }

    #[tokio::test]
    async fn append_entries_writes_mixed_batch_on_one_active_chain() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let outcome = memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("inspect src/lib.rs")),
                    SessionAppendItem::FileContext(SessionFileContextRecord {
                        path: "/workspace/app/src/lib.rs".to_string(),
                        content_fingerprint: "hash-a".to_string(),
                        source: crate::SessionFileContextSource::ReadTool,
                        observed_at: "2026-06-24T12:03:00.000Z".to_string(),
                        requires_reread: false,
                    }),
                    SessionAppendItem::Message(Message::assistant("found it")),
                ],
            )
            .await
            .unwrap();

        let transcript = memory.load_transcript("session-a").await.unwrap();
        let active_path = transcript
            .active_path_entries(&SessionLeafTarget::Default)
            .unwrap();

        assert_eq!(outcome.entry_ids.len(), 3);
        assert_eq!(transcript.entries.len(), 3);
        assert_eq!(
            active_path
                .iter()
                .map(|entry| entry.id().to_string())
                .collect::<Vec<_>>(),
            outcome.entry_ids
        );
        assert_eq!(
            transcript.entries[1].parent_id(),
            Some(transcript.entries[0].id())
        );
        assert_eq!(
            transcript.entries[2].parent_id(),
            Some(transcript.entries[1].id())
        );
        assert_eq!(
            transcript
                .entries
                .get(1)
                .and_then(SessionEntry::file_context)
                .map(|context| context.path.as_str()),
            Some("/workspace/app/src/lib.rs")
        );
    }

    #[tokio::test]
    async fn cached_append_does_not_reload_corrupted_live_file() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        write_test_message_entry(&memory, "session-a", Message::user("first"), None)
            .await
            .unwrap();
        let cached = memory.load_transcript("session-a").await.unwrap();
        assert_eq!(cached.entries.len(), 1);

        let path = temp.path().join("session-a.jsonl");
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .await
            .unwrap();
        file.write_all(b"{not valid json\n").await.unwrap();

        write_test_message_entry(&memory, "session-a", Message::assistant("second"), None)
            .await
            .expect("cached session appends should not reparse the live file");
        let transcript = memory.load_transcript("session-a").await.unwrap();
        let messages = transcript
            .active_model_messages(&SessionLeafTarget::Default)
            .unwrap();

        assert_eq!(transcript.entries.len(), 2);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].display_text(), "second");
    }

    #[tokio::test]
    async fn append_entries_validation_failure_writes_nothing() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let error = memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("before invalid context")),
                    SessionAppendItem::FileContext(SessionFileContextRecord {
                        path: String::new(),
                        content_fingerprint: "hash-a".to_string(),
                        source: crate::SessionFileContextSource::ReadTool,
                        observed_at: "2026-06-24T12:03:00.000Z".to_string(),
                        requires_reread: false,
                    }),
                ],
            )
            .await
            .expect_err("invalid batch should reject before writing");

        assert_eq!(error.appended_entries, 0);
        assert!(error.entry_ids.is_empty());
        assert!(error.to_string().contains("has an empty path"));
        assert!(!temp.path().join("session-a.jsonl").exists());
    }

    #[tokio::test]
    async fn concurrent_append_entries_share_one_active_chain() {
        let temp = tempfile::tempdir().unwrap();
        let memory = std::sync::Arc::new(JsonlMemory::with_cwd(temp.path(), "/workspace/app"));
        let first_memory = std::sync::Arc::clone(&memory);
        let second_memory = std::sync::Arc::clone(&memory);

        let first = tokio::spawn(async move {
            let entries = [SessionAppendItem::Message(Message::user("first"))];
            first_memory
                .append_entries("session-a", SessionAppendParent::Active, &entries)
                .await
                .unwrap()
        });
        let second = tokio::spawn(async move {
            let entries = [SessionAppendItem::Message(Message::user("second"))];
            second_memory
                .append_entries("session-a", SessionAppendParent::Active, &entries)
                .await
                .unwrap()
        });

        let (first, second) = tokio::join!(first, second);
        first.unwrap();
        second.unwrap();

        let transcript = memory.load_transcript("session-a").await.unwrap();
        let active_path = transcript
            .active_path_entries(&SessionLeafTarget::Default)
            .unwrap();
        let mut texts = active_path
            .iter()
            .filter_map(|entry| entry.message())
            .map(Message::display_text)
            .collect::<Vec<_>>();
        texts.sort();

        assert_eq!(active_path.len(), 2);
        assert_eq!(
            active_path[1].parent_id(),
            Some(active_path[0].id()),
            "concurrent appends should serialize onto one branch"
        );
        assert_eq!(texts, ["first", "second"]);
    }

    #[tokio::test]
    async fn checkpoint_rejects_active_projection_rewrite() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .checkpoint(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
                &[],
            )
            .await
            .unwrap();
        let error = memory
            .checkpoint(
                "session-a",
                &[
                    Message::user("hello after local truncation"),
                    Message::assistant("hi"),
                    Message::user("next"),
                ],
                &[],
            )
            .await
            .expect_err("checkpoint should reject active projection rewrites");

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

        let root = write_test_message_entry(&memory, "source", Message::user("root"), None)
            .await
            .unwrap();
        let _old_leaf =
            write_test_message_entry(&memory, "source", Message::assistant("old"), Some(&root))
                .await
                .unwrap();
        let current = memory.load("source").await.unwrap();
        memory
            .checkpoint(
                "source",
                &current,
                &[SessionFileContextRecord {
                    path: "/workspace/app/src/lib.rs".to_string(),
                    content_fingerprint: "hash-a".to_string(),
                    source: crate::SessionFileContextSource::FileMentioned,
                    observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                    requires_reread: false,
                }],
            )
            .await
            .unwrap();
        let context = memory
            .load_transcript("source")
            .await
            .unwrap()
            .default_leaf_id()
            .unwrap();
        let _new_leaf =
            write_test_message_entry(&memory, "source", Message::assistant("new"), Some(&root))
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

        let root = write_test_message_entry(&memory, "source", Message::user("run command"), None)
            .await
            .unwrap();
        let assistant = write_test_message_entry(
            &memory,
            "source",
            Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                id: "tool-1".to_string(),
                name: "shell".to_string(),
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
        let tool_result = write_test_message_entry(
            &memory,
            "source",
            Message::tool_result_with_details(
                "tool-1",
                "shell",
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

        write_test_message_entry(&memory, "source", Message::user("old request"), None)
            .await
            .unwrap();
        write_test_message_entry(&memory, "source", Message::assistant("old answer"), None)
            .await
            .unwrap();
        let kept = write_test_message_entry(&memory, "source", Message::user("kept request"), None)
            .await
            .unwrap();
        let compaction = write_test_compaction_entry(
            &memory,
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

        let root = write_test_message_entry(&memory, "source", Message::user("root"), None)
            .await
            .unwrap();
        let abandoned = write_test_message_entry(
            &memory,
            "source",
            Message::assistant("abandoned"),
            Some(&root),
        )
        .await
        .unwrap();
        let summary = write_test_branch_summary_entry(
            &memory,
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

        write_test_message_entry(&memory, "source", Message::user("root"), None)
            .await
            .unwrap();
        write_test_message_entry(&memory, "target", Message::user("existing"), None)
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

        let error = write_test_message_entry(
            &memory,
            "session-a",
            Message::user("orphan"),
            Some("missing-parent"),
        )
        .await
        .expect_err("missing parent should be rejected");

        assert!(error.to_string().contains("missing-parent"));
        assert!(!temp.path().join("session-a.jsonl").exists());
    }

    #[tokio::test]
    async fn invalid_session_id_is_rejected_before_disk_access() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let error = write_test_message_entry(&memory, "../outside", Message::user("bad"), None)
            .await
            .expect_err("path-like session id should be rejected");

        assert!(error.to_string().contains("Invalid session id"));
        assert!(!temp.path().join("..").join("outside.jsonl").exists());
    }

    #[tokio::test]
    async fn missing_active_leaf_returns_error() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        write_test_message_entry(&memory, "session-a", Message::user("root"), None)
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

        write_test_message_entry(&memory, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        let old_leaf =
            write_test_message_entry(&memory, "session-a", Message::assistant("old"), None)
                .await
                .unwrap();
        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(old_leaf))
            .await
            .unwrap();
        memory.delete("session-a").await.unwrap();
        write_test_message_entry(&memory, "session-a", Message::user("new root"), None)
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

        let root = write_test_message_entry(&memory, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        write_test_message_entry(&memory, "session-a", Message::assistant("new branch"), None)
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
            .checkpoint(
                "session-a",
                &[Message::user("plan"), Message::assistant("draft")],
                &[],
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
        write_test_message_entry(&memory, "session-a", Message::user("continue"), None)
            .await
            .unwrap();
        let selection_id = write_test_mode_selection_entry(
            &memory,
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
            .checkpoint(
                "session-a",
                &[
                    Message::user("plan"),
                    Message::assistant("draft"),
                    Message::user("continue"),
                    Message::assistant("continued"),
                ],
                &[],
            )
            .await
            .expect("checkpoint should append to descendant selected after active leaf marker");
    }

    #[tokio::test]
    async fn load_transcript_exposes_entry_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .checkpoint(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
                &[],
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

        let user_id = write_test_message_entry(&memory, "session-a", Message::user("hello"), None)
            .await
            .unwrap();
        let assistant_id =
            write_test_message_entry(&memory, "session-a", Message::assistant("hi"), None)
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
    async fn checkpoint_keeps_entry_ids_outside_messages() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .checkpoint("session-a", &[Message::user("hello")], &[])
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

        write_test_message_entry(&memory, "session-a", Message::user("old request"), None)
            .await
            .unwrap();
        write_test_message_entry(&memory, "session-a", Message::assistant("old answer"), None)
            .await
            .unwrap();
        let kept =
            write_test_message_entry(&memory, "session-a", Message::user("kept request"), None)
                .await
                .unwrap();
        let compaction = write_test_compaction_entry(
            &memory,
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
    async fn checkpoint_after_compaction_attaches_to_compaction_leaf() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        write_test_message_entry(&memory, "session-a", Message::user("old request"), None)
            .await
            .unwrap();
        let kept = write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("kept answer"),
            None,
        )
        .await
        .unwrap();
        let compaction = write_test_compaction_entry(
            &memory,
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

        memory
            .checkpoint("session-a", &projected, &[])
            .await
            .unwrap();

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

        write_test_message_entry(&memory, "session-a", Message::user("old request"), None)
            .await
            .unwrap();
        write_test_message_entry(&memory, "session-a", Message::assistant("old answer"), None)
            .await
            .unwrap();
        let compaction = write_test_compaction_entry(
            &memory,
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
        write_test_message_entry(&memory, "session-a", Message::user("next request"), None)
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
    async fn checkpoint_after_summary_only_compaction_attaches_to_compaction_leaf() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        write_test_message_entry(&memory, "session-a", Message::user("old request"), None)
            .await
            .unwrap();
        let compaction = write_test_compaction_entry(
            &memory,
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

        memory
            .checkpoint("session-a", &projected, &[])
            .await
            .unwrap();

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

        let first_kept =
            write_test_message_entry(&memory, "session-a", Message::user("old request"), None)
                .await
                .unwrap();
        write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("kept answer"),
            None,
        )
        .await
        .unwrap();
        write_test_compaction_entry(
            &memory,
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
        let second_kept =
            write_test_message_entry(&memory, "session-a", Message::user("next request"), None)
                .await
                .unwrap();
        write_test_compaction_entry(
            &memory,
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

        write_test_message_entry(&memory, "session-a", Message::user("old request"), None)
            .await
            .unwrap();
        let kept = write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("kept answer"),
            None,
        )
        .await
        .unwrap();

        write_test_compaction_entry(
            &memory,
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

        let root =
            write_test_message_entry(&memory, "session-a", Message::user("root request"), None)
                .await
                .unwrap();
        let abandoned = write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("abandoned answer"),
            Some(&root),
        )
        .await
        .unwrap();
        let summary = write_test_branch_summary_entry(
            &memory,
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

        write_test_compaction_entry(
            &memory,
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

        let kept =
            write_test_message_entry(&memory, "session-a", Message::user("kept request"), None)
                .await
                .unwrap();
        let previous_compaction = write_test_compaction_entry(
            &memory,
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

        let error = write_test_compaction_entry(
            &memory,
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
    async fn checkpoint_rejects_rewrite_inside_compacted_projection() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        write_test_message_entry(&memory, "session-a", Message::user("old request"), None)
            .await
            .unwrap();
        write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("kept answer"),
            None,
        )
        .await
        .unwrap();
        let later_kept =
            write_test_message_entry(&memory, "session-a", Message::user("later kept"), None)
                .await
                .unwrap();
        write_test_compaction_entry(
            &memory,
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
            .checkpoint(
                "session-a",
                &[
                    Message::user("summary"),
                    Message::assistant("kept answer"),
                    Message::user("different branch"),
                ],
                &[],
            )
            .await
            .expect_err("checkpoint should reject rewrites inside compacted projections");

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
    async fn untyped_jsonl_checkpoint_rejects_without_rewriting() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let raw = format!("{}\n", json!({ "role": "user", "content": "untyped" }));
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .checkpoint("session-a", &[Message::user("new")], &[])
            .await
            .expect_err("checkpoint should reject untyped JSONL before writing");

        assert!(error.to_string().contains("typed entry kind"));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
    }

    #[tokio::test]
    async fn untyped_jsonl_empty_checkpoint_rejects_without_rewriting() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("session-a.jsonl");
        let raw = format!("{}\n", json!({ "role": "user", "content": "untyped" }));
        tokio::fs::write(&path, &raw).await.unwrap();

        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .checkpoint("session-a", &[], &[])
            .await
            .expect_err("empty checkpoint should still reject untyped JSONL");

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
    async fn header_id_mismatch_empty_checkpoint_rejects_without_rewriting() {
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
            .checkpoint("session-a", &[], &[])
            .await
            .expect_err("empty checkpoint should reject header/session mismatch");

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
            .checkpoint(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
                &[],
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
