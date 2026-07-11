//! JSONL session store.

use crate::session_tree::{
    CanonicalEntryValidator, CompressionIntentStatus, ProjectedMessage, PromptCommandStatus,
    SessionBranchSummary, SessionCompressionIntent, SessionEntry, SessionFileContextRecord,
    SessionForkOrigin, SessionHeader, SessionLeafTarget, SessionMoveOutcome, SessionPathIndex,
    SessionProjectionSnapshot, SessionRevision, SessionRevisionLeaf, SessionSelection,
    SessionTranscript, SessionTreeSnapshot, TREE_SESSION_VERSION,
    branch_messages_after_common_ancestor, parse_entry_line as parse_session_entry_line,
    parse_tree, summary::parse_header_line as parse_session_header_line,
};
use crate::{
    SessionAppendItem, SessionAppendOutcome, SessionAppendParent, SessionAppendResult,
    SessionCheckpointError, SessionCheckpointOutcome, SessionCheckpointResult,
    SessionCompressionIntentTransitionOutcome, SessionFileDiagnostic, SessionListing,
    SessionRevisionAppendOutcome, SessionStore,
    append::{
        SessionAppendContext, append_error, build_append_entries,
        reject_unconditional_queued_intents, validate_queued_intent_revision,
    },
    contained_fs::ContainedDir,
    is_valid_session_id,
};
use async_trait::async_trait;
use cersei_types::{CerseiError, Message, Result, Role, SessionInfo};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    sync::Mutex as AsyncMutex,
};

/// File-based session store using tree-shaped JSONL.
///
/// Each session is stored as a `.jsonl` file with a session header followed by
/// append-only typed entries linked through `parentId`.
#[derive(Clone)]
pub struct JsonlSessionStore {
    dir: PathBuf,
    root: Arc<Mutex<Option<ContainedDir>>>,
    cwd: String,
    cached: Arc<Mutex<HashMap<String, CachedSession>>>,
    session_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    #[cfg(test)]
    fail_next_finalize: Arc<Mutex<bool>>,
}

#[cfg(test)]
const INJECTED_FINALIZE_ERROR: &str = "injected session mutation finalize failure";

impl std::fmt::Debug for JsonlSessionStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("JsonlSessionStore")
            .field("dir", &self.dir)
            .field("cwd", &self.cwd)
            .finish_non_exhaustive()
    }
}

impl JsonlSessionStore {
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
            root: Arc::new(Mutex::new(None)),
            cwd,
            cached: Arc::new(Mutex::new(HashMap::new())),
            session_locks: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(test)]
            fail_next_finalize: Arc::new(Mutex::new(false)),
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
            root: Arc::new(Mutex::new(None)),
            cwd: cwd.as_ref().display().to_string(),
            cached: Arc::new(Mutex::new(HashMap::new())),
            session_locks: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(test)]
            fail_next_finalize: Arc::new(Mutex::new(false)),
        }
    }

    /// Returns the JSONL path for a session.
    #[must_use]
    pub fn session_path(&self, session_id: &str) -> PathBuf {
        self.dir.join(format!("{session_id}.jsonl"))
    }

    fn session_file_name(&self, session_id: &str) -> Result<String> {
        crate::validate_session_id(session_id)?;
        Ok(format!("{session_id}.jsonl"))
    }

    fn session_write_lock_name(&self, session_id: &str) -> Result<String> {
        crate::validate_session_id(session_id)?;
        Ok(format!("{session_id}.jsonl.lock"))
    }

    #[cfg(test)]
    fn session_write_lock_path(&self, session_id: &str) -> Result<PathBuf> {
        Ok(self.dir.join(self.session_write_lock_name(session_id)?))
    }

    fn root(&self, create: bool) -> Result<Option<ContainedDir>> {
        if let Some(root) = self.root.lock().as_ref() {
            root.ensure_still_named()?;
            return Ok(Some(root.clone()));
        }
        let opened = ContainedDir::open(&self.dir, create)?;
        if let Some(root) = opened.as_ref() {
            root.ensure_still_named()?;
            *self.root.lock() = Some(root.clone());
        }
        Ok(opened)
    }

    fn checked_session_path(&self, session_id: &str) -> Result<PathBuf> {
        self.session_file_name(session_id)?;
        Ok(self.session_path(session_id))
    }

    async fn lock_session_write(&self, session_id: &str) -> Result<SessionWriteGuard> {
        let root = self
            .root(true)?
            .ok_or_else(|| CerseiError::Config("Session root could not be created".to_string()))?;
        let name = self.session_write_lock_name(session_id)?;
        tokio::task::spawn_blocking(move || {
            let file = root.open_lock(name)?;
            fs2::FileExt::lock_exclusive(&file)?;
            Ok(SessionWriteGuard { file })
        })
        .await
        .map_err(|error| CerseiError::Config(format!("Session write lock task failed: {error}")))?
    }

    fn session_lock(&self, session_id: &str) -> Arc<AsyncMutex<()>> {
        self.session_locks
            .lock()
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(AsyncMutex::new(())))
            .clone()
    }

    fn validate_session_id(&self, session_id: &str) -> Result<()> {
        self.session_file_name(session_id).map(|_| ())
    }

    async fn open_session_read(&self, session_id: &str) -> Result<Option<tokio::fs::File>> {
        let Some(root) = self.root(false)? else {
            return Ok(None);
        };
        let name = self.session_file_name(session_id)?;
        let file = tokio::task::spawn_blocking(move || root.open_read(name))
            .await
            .map_err(|error| CerseiError::Config(format!("Session read task failed: {error}")))?;
        match file {
            Ok(file) => Ok(Some(tokio::fs::File::from_std(file))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    async fn session_metadata(&self, session_id: &str) -> Result<Option<std::fs::Metadata>> {
        let Some(root) = self.root(false)? else {
            return Ok(None);
        };
        let name = self.session_file_name(session_id)?;
        let metadata = tokio::task::spawn_blocking(move || root.open_read(name)?.metadata())
            .await
            .map_err(|error| {
                CerseiError::Config(format!("Session metadata task failed: {error}"))
            })?;
        match metadata {
            Ok(metadata) => Ok(Some(metadata)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    async fn read_session_summary(&self, session_id: &str) -> Result<SessionSummary> {
        let file = self
            .open_session_read(session_id)
            .await?
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' does not exist")))?;
        read_session_summary_file(file).await
    }

    async fn durable_file_stamp(&self, session_id: &str) -> Result<Option<DurableFileStamp>> {
        Ok(self
            .session_metadata(session_id)
            .await?
            .map(|metadata| DurableFileStamp {
                len: metadata.len(),
                modified: metadata.modified().ok(),
            }))
    }

    async fn load_tree(&self, session_id: &str) -> Result<SessionTranscript> {
        let path = self.checked_session_path(session_id)?;
        let Some(mut file) = self.open_session_read(session_id).await? else {
            return Ok(SessionTranscript::default());
        };
        let mut content = String::new();
        tokio::io::AsyncReadExt::read_to_string(&mut file, &mut content).await?;
        let mut transcript = parse_tree(&content)?;
        validate_header_session_id(&transcript, session_id)?;
        transcript.path = Some(path);
        Ok(transcript)
    }

    async fn ensure_cached(&self, session_id: &str) -> Result<()> {
        if self.cached.lock().contains_key(session_id) {
            return Ok(());
        }

        let durable_stamp = self.durable_file_stamp(session_id).await?;
        let transcript = self.load_tree(session_id).await?;
        let generation = u64::try_from(transcript.entries.len()).unwrap_or(u64::MAX);
        let active_leaf = transcript.active_leaf_target();
        self.cached.lock().insert(
            session_id.to_string(),
            CachedSession::from_transcript(transcript, active_leaf, generation, durable_stamp)?,
        );
        Ok(())
    }

    async fn refresh_cached_from_durable(&self, session_id: &str) -> Result<()> {
        let cached_stamp = self
            .cached
            .lock()
            .get(session_id)
            .map(|session| session.durable_stamp.clone());
        let Some(cached_stamp) = cached_stamp else {
            return Ok(());
        };

        let durable_stamp = self.durable_file_stamp(session_id).await?;
        if cached_stamp == durable_stamp {
            return Ok(());
        }
        let Some(durable_stamp) = durable_stamp else {
            self.cached.lock().remove(session_id);
            return Ok(());
        };

        let transcript = self.load_tree(session_id).await?;
        let generation = u64::try_from(transcript.entries.len()).unwrap_or(u64::MAX);
        let active_leaf = transcript.active_leaf_target();
        self.cached.lock().insert(
            session_id.to_string(),
            CachedSession::from_transcript(
                transcript,
                active_leaf,
                generation,
                Some(durable_stamp),
            )?,
        );
        Ok(())
    }

    async fn lock_session_read(&self, session_id: &str) -> Result<SessionWriteGuard> {
        let guard = self.lock_session_write(session_id).await?;
        self.refresh_cached_from_durable(session_id).await?;
        Ok(guard)
    }

    fn cached_active_leaf(&self, session_id: &str) -> Result<SessionLeafTarget> {
        self.cached
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))
    }

    fn cache_header(&self, session_id: &str, header: SessionHeader) {
        if let Some(session) = self.cached.lock().get_mut(session_id) {
            session.set_header(header, self.session_path(session_id));
        }
    }

    fn cache_entry(&self, session_id: &str, entry: SessionEntry) {
        let active_leaf = entry
            .active_leaf_target()
            .unwrap_or_else(|| SessionLeafTarget::Entry(entry.id().to_string()));
        if let Some(session) = self.cached.lock().get_mut(session_id) {
            session.push_entry(entry, active_leaf);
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
        session.projection(session_id, active_leaf)
    }

    fn normalize_cached_target(
        &self,
        session_id: &str,
        target: &SessionLeafTarget,
    ) -> Result<SessionLeafTarget> {
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))?;
        session.normalize_target(target)
    }

    fn new_header(&self, session_id: &str, origin: Option<SessionForkOrigin>) -> SessionHeader {
        SessionHeader {
            entry_type: "session".to_string(),
            version: TREE_SESSION_VERSION,
            id: session_id.to_string(),
            timestamp: timestamp(),
            cwd: self.cwd.clone(),
            origin,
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

        let _read_guard = self.lock_session_read(session_id).await?;
        if let Some(transcript) = self
            .cached
            .lock()
            .get(session_id)
            .map(CachedSession::to_transcript)
        {
            return Ok(transcript);
        }
        self.load_tree(session_id).await
    }

    /// Loads only the active root-to-leaf path for a session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or the active path is invalid.
    pub async fn load_active_path(&self, session_id: &str) -> Result<Vec<Message>> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.load_active_path_locked(session_id).await
    }

    async fn load_active_path_locked(&self, session_id: &str) -> Result<Vec<Message>> {
        if !self.cached.lock().contains_key(session_id) {
            if self.session_metadata(session_id).await?.is_none() {
                return Ok(Vec::new());
            }
            let summary = self.read_session_summary(session_id).await?;
            validate_summary_header_session_id(&summary.header, session_id)?;
            let active_leaf =
                active_summary_target(&summary.entries, summary.active_leaf.as_ref())?;
            let hydration_file = self.open_session_read(session_id).await?.ok_or_else(|| {
                CerseiError::Config(format!(
                    "Session '{session_id}' disappeared during projection"
                ))
            })?;
            return project_session_from_summary_file(
                session_id,
                hydration_file,
                active_leaf,
                summary,
            )
            .await
            .map(|projection| projection.model_messages.clone());
        }
        self.ensure_cached(session_id).await?;
        let mut cached = self.cached.lock();
        let session = cached
            .get_mut(session_id)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))?;
        let active_leaf = session.active_leaf.clone();
        let (messages, active_leaf) = if matches!(active_leaf, SessionLeafTarget::Root) {
            (Vec::new(), SessionLeafTarget::Root)
        } else {
            let active_leaf = session.normalize_target(&active_leaf)?;
            let messages = session
                .active_projection(&active_leaf)?
                .into_iter()
                .map(|projected| projected.message)
                .collect();
            (messages, active_leaf)
        };
        session.active_leaf = active_leaf;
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

        let _read_guard = self.lock_session_read(session_id).await?;
        self.active_leaf_target_locked(session_id).await
    }

    async fn active_leaf_target_locked(&self, session_id: &str) -> Result<SessionLeafTarget> {
        if let Some(active_leaf) = self
            .cached
            .lock()
            .get(session_id)
            .map(|session| session.active_leaf.clone())
        {
            return Ok(active_leaf);
        }
        if self.session_metadata(session_id).await?.is_none() {
            return Ok(SessionLeafTarget::Root);
        }
        let summary = self.read_session_summary(session_id).await?;
        validate_summary_header_session_id(&summary.header, session_id)?;
        active_summary_target(&summary.entries, summary.active_leaf.as_ref())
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

        let _write_guard = self.lock_session_write(session_id).await?;
        self.refresh_cached_from_durable(session_id).await?;
        self.set_active_leaf_target_locked(session_id, target).await
    }

    async fn set_active_leaf_target_locked(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        self.ensure_cached(session_id).await?;
        let (active_leaf, current_leaf, parent_id, header_present) = {
            let cached = self.cached.lock();
            let session = cached.get(session_id).ok_or_else(|| {
                CerseiError::Config(format!("Session '{session_id}' is not loaded"))
            })?;
            let active_path = session.active_path_entries(&target)?;
            let active_leaf =
                SessionLeafTarget::from_path(active_path.last().map(|entry| entry.id()));
            (
                active_leaf.clone(),
                session.active_leaf.clone(),
                session.resolved_entry_id(&active_leaf),
                session.header.is_some(),
            )
        };
        if current_leaf == active_leaf {
            return Ok(());
        }
        if !header_present {
            let header = self.new_header(session_id, None);
            self.append_entry(session_id, &header).await?;
            self.cache_header(session_id, header);
        }
        let entry = self
            .append_stored_active_leaf(session_id, parent_id)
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

        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))?;
        let active_leaf = session.normalize_target(&active_leaf)?;
        session.tree_snapshot(session_id, active_leaf)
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

        let _read_guard = self.lock_session_read(session_id).await?;
        if self.cached.lock().contains_key(session_id) {
            let active_leaf = self.normalize_cached_target(session_id, &active_leaf)?;
            return self.cached_projection(session_id, active_leaf);
        }
        if self.session_metadata(session_id).await?.is_none() {
            return Ok(Arc::new(SessionProjectionSnapshot::from_active_path(
                session_id.to_string(),
                0,
                SessionLeafTarget::Root,
                &[],
            )?));
        }
        let summary = self.read_session_summary(session_id).await?;
        validate_summary_header_session_id(&summary.header, session_id)?;
        let hydration_file = self.open_session_read(session_id).await?.ok_or_else(|| {
            CerseiError::Config(format!(
                "Session '{session_id}' disappeared during projection"
            ))
        })?;
        project_session_from_summary_file(session_id, hydration_file, active_leaf, summary).await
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

        let _write_guard = self.lock_session_write(session_id).await?;
        self.refresh_cached_from_durable(session_id).await?;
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
        let (active_leaf, current_leaf, header_present, parent_id) = {
            let cached = self.cached.lock();
            let session = cached.get(session_id).ok_or_else(|| {
                CerseiError::Config(format!("Session '{session_id}' is not loaded"))
            })?;
            let active_leaf = session.normalize_target(&new_leaf)?;
            (
                active_leaf.clone(),
                session.active_leaf.clone(),
                session.header.is_some(),
                session.resolved_entry_id(&active_leaf),
            )
        };
        let summary = summary.filter(|summary| !summary.summary.trim().is_empty());
        let changed = current_leaf != active_leaf || summary.is_some();
        if changed {
            if !header_present {
                let header = self.new_header(session_id, None);
                self.append_entry(session_id, &header).await?;
                self.cache_header(session_id, header);
            }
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

    /// Resolve a tree entry selection for navigation or fork.
    ///
    /// # Errors
    /// Returns an error if the selected entry is missing.
    pub async fn resolve_session_selection(
        &self,
        session_id: &str,
        selected_entry_id: &str,
    ) -> Result<SessionSelection> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))?;
        session.resolve_selection(selected_entry_id)
    }

    /// Return abandoned branch messages for optional branch summarization.
    ///
    /// # Errors
    /// Returns an error if either branch target is invalid.
    pub async fn abandoned_branch_messages(
        &self,
        session_id: &str,
        from_leaf_id: &str,
        to_target: SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| CerseiError::Config(format!("Session '{session_id}' is not loaded")))?;
        session.abandoned_branch_messages(from_leaf_id, &to_target)
    }

    /// Creates a new session containing only a selected active path.
    ///
    /// # Errors
    /// Returns an error if the target exists or the source transcript cannot be copied.
    pub async fn fork(
        &self,
        source_session_id: &str,
        source_entry_id: &str,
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

        let _first_write_guard = self.lock_session_write(first_id).await?;
        let _second_write_guard = if first_id != second_id {
            Some(self.lock_session_write(second_id).await?)
        } else {
            None
        };
        self.refresh_cached_from_durable(source_session_id).await?;
        if source_session_id != target_session_id {
            self.refresh_cached_from_durable(target_session_id).await?;
        }

        let target_path = self.checked_session_path(target_session_id)?;
        if self.session_metadata(source_session_id).await?.is_none() {
            return Err(CerseiError::Config(format!(
                "Source session '{source_session_id}' does not exist"
            )));
        }
        if self.session_metadata(target_session_id).await?.is_some() {
            return Err(CerseiError::Config(format!(
                "Target session '{target_session_id}' already exists"
            )));
        }

        self.ensure_cached(source_session_id).await?;
        let (active_leaf, target_entries) = {
            let cached = self.cached.lock();
            let session = cached.get(source_session_id).ok_or_else(|| {
                CerseiError::Config(format!("Session '{source_session_id}' is not loaded"))
            })?;
            if session.entry(source_entry_id).is_none() {
                return Err(CerseiError::Config(format!(
                    "Fork source entry '{source_entry_id}' does not exist"
                )));
            }
            let active_path = session.active_path_entries(&target)?;
            (
                SessionLeafTarget::from_path(active_path.last().map(|entry| entry.id())),
                active_path.into_iter().cloned().collect::<Vec<_>>(),
            )
        };
        let header = self.new_header(
            target_session_id,
            Some(SessionForkOrigin {
                session_id: source_session_id.to_string(),
                entry_id: source_entry_id.to_string(),
            }),
        );
        self.append_entry(target_session_id, &header).await?;

        for entry in &target_entries {
            self.append_entry(target_session_id, &entry).await?;
        }
        let generation = u64::try_from(target_entries.len()).unwrap_or(u64::MAX);

        let durable_stamp = self.durable_file_stamp(target_session_id).await?;

        self.cached.lock().insert(
            target_session_id.to_string(),
            CachedSession::new(
                Some(header),
                target_entries,
                Some(target_path),
                active_leaf,
                generation,
                durable_stamp,
            )?,
        );
        Ok(())
    }

    async fn session_revision_locked(&self, session_id: &str) -> Result<SessionRevision> {
        if let Some(session) = self.cached.lock().get(session_id) {
            return Ok(SessionRevision::new(
                session.generation,
                SessionRevisionLeaf::from_normalized_target(session.active_leaf.clone()),
            ));
        }

        if self.session_metadata(session_id).await?.is_none() {
            return Ok(SessionRevision::new(0, SessionRevisionLeaf::Root));
        }
        let summary = self.read_session_summary(session_id).await?;
        validate_summary_header_session_id(&summary.header, session_id)?;
        let active_leaf = active_summary_target(&summary.entries, summary.active_leaf.as_ref())?;
        Ok(SessionRevision::new(
            summary.generation,
            SessionRevisionLeaf::from_normalized_target(active_leaf),
        ))
    }

    async fn rollback_conditional_append(
        &self,
        session_id: &str,
        path_existed: bool,
        original_len: u64,
        cached: Option<CachedSession>,
    ) -> Result<()> {
        let root = self
            .root(true)?
            .ok_or_else(|| CerseiError::Config("Session root could not be created".to_string()))?;
        let name = self.session_file_name(session_id)?;
        if path_existed {
            let open_root = root.clone();
            let file = tokio::task::spawn_blocking(move || open_root.open_write(name))
                .await
                .map_err(|error| {
                    CerseiError::Config(format!("Session rollback task failed: {error}"))
                })??;
            let file = tokio::fs::File::from_std(file);
            file.set_len(original_len).await?;
            file.sync_data().await?;
            let file = file.into_std().await;
            root.validate_mutable_file(&file)?;
        } else {
            let removal_root = root.clone();
            let removal = tokio::task::spawn_blocking(move || removal_root.remove_file(name))
                .await
                .map_err(|error| {
                    CerseiError::Config(format!("Session rollback task failed: {error}"))
                })?;
            match removal {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        root.ensure_still_named()?;
        let mut cache = self.cached.lock();
        if let Some(cached) = cached {
            cache.insert(session_id.to_string(), cached);
        } else {
            cache.remove(session_id);
        }
        Ok(())
    }

    async fn open_append_file(&self, session_id: &str) -> Result<tokio::fs::File> {
        let root = self
            .root(true)?
            .ok_or_else(|| CerseiError::Config("Session root could not be created".to_string()))?;
        let name = self.session_file_name(session_id)?;
        let file = tokio::task::spawn_blocking(move || root.open_append(name))
            .await
            .map_err(|error| {
                CerseiError::Config(format!("Session append task failed: {error}"))
            })??;
        Ok(tokio::fs::File::from_std(file))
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

    async fn finalize_mutation(
        &self,
        root: &ContainedDir,
        mut file: tokio::fs::File,
    ) -> Result<()> {
        file.flush().await?;
        file.sync_data().await?;
        let file = file.into_std().await;
        root.validate_mutable_file(&file)?;
        #[cfg(test)]
        if std::mem::take(&mut *self.fail_next_finalize.lock()) {
            return Err(CerseiError::Config(INJECTED_FINALIZE_ERROR.to_string()));
        }
        Ok(())
    }

    #[cfg(test)]
    fn inject_finalize_failure(&self) {
        *self.fail_next_finalize.lock() = true;
    }

    async fn append_entry<T>(&self, session_id: &str, entry: &T) -> Result<()>
    where
        T: Serialize + Sync,
    {
        let root = self
            .root(true)?
            .ok_or_else(|| CerseiError::Config("Session root could not be created".to_string()))?;
        let mut file = self.open_append_file(session_id).await?;
        Self::write_json_line(&mut file, entry).await?;
        self.finalize_mutation(&root, file).await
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
        reject_unconditional_queued_intents(items)
            .map_err(|source| append_error(0, Vec::new(), source))?;

        self.validate_session_id(session_id)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _write_guard = self
            .lock_session_write(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        self.refresh_cached_from_durable(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        self.append_entries_locked(session_id, parent, items).await
    }
    /// Append a batch only if the live session revision still matches.
    ///
    /// # Errors
    /// Returns an error if validation, persistence, or rollback fails.
    pub async fn append_entries_if_revision(
        &self,
        session_id: &str,
        expected: &SessionRevision,
        items: &[SessionAppendItem],
    ) -> std::result::Result<SessionRevisionAppendOutcome, crate::SessionAppendError> {
        self.validate_session_id(session_id)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        validate_queued_intent_revision(expected, items)
            .map_err(|source| append_error(0, Vec::new(), source))?;

        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _write_guard = self
            .lock_session_write(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        self.refresh_cached_from_durable(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let current = self
            .session_revision_locked(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        if &current != expected {
            return Ok(SessionRevisionAppendOutcome::Stale { current });
        }

        let metadata = self
            .session_metadata(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let path_existed = metadata.is_some();
        let original_len = metadata.map_or(0, |metadata| metadata.len());
        let cached = self.cached.lock().get(session_id).cloned();
        match self
            .append_entries_locked(session_id, SessionAppendParent::Active, items)
            .await
        {
            Ok(outcome) => Ok(SessionRevisionAppendOutcome::Appended(outcome)),
            Err(error) => {
                if let Err(source) = self
                    .rollback_conditional_append(session_id, path_existed, original_len, cached)
                    .await
                {
                    return Err(append_error(
                        error.appended_entries,
                        error.entry_ids,
                        CerseiError::Config(format!(
                            "Conditional session append rollback failed: {source}"
                        )),
                    ));
                }
                Err(append_error(0, Vec::new(), error.source))
            }
        }
    }

    /// Atomically terminalizes an exact queued intent on the current active branch.
    ///
    /// # Errors
    /// Returns an error if validation or durable append fails.
    pub async fn terminalize_compression_intent(
        &self,
        session_id: &str,
        terminal: &SessionCompressionIntent,
    ) -> std::result::Result<SessionCompressionIntentTransitionOutcome, crate::SessionAppendError>
    {
        self.validate_session_id(session_id)
            .map_err(|source| append_error(0, Vec::new(), source))?;
        if !terminal.status.is_terminal() {
            return Err(append_error(
                0,
                Vec::new(),
                CerseiError::Config(
                    "Compression intent terminalization requires a terminal status".to_string(),
                ),
            ));
        }
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        let _write_guard = self
            .lock_session_write(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        self.refresh_cached_from_durable(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        self.ensure_cached(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let status = {
            let cached = self.cached.lock();
            let session = cached.get(session_id).ok_or_else(|| {
                append_error(
                    0,
                    Vec::new(),
                    CerseiError::Config(format!("Session '{session_id}' is not loaded")),
                )
            })?;
            session
                .active_path_entries(&session.active_leaf)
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
                .await
                .map(SessionCompressionIntentTransitionOutcome::Appended),
            Some(status) => Ok(SessionCompressionIntentTransitionOutcome::AlreadyResolved(
                status,
            )),
            None => Ok(SessionCompressionIntentTransitionOutcome::NotActive),
        }
    }

    /// Returns the current concrete live session revision.
    ///
    /// # Errors
    /// Returns an error if the session cannot be read or parsed.
    pub async fn session_revision(&self, session_id: &str) -> Result<SessionRevision> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;

        let _read_guard = self.lock_session_read(session_id).await?;
        self.session_revision_locked(session_id).await
    }

    async fn append_entries_locked(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        items: &[SessionAppendItem],
    ) -> SessionAppendResult {
        let cached_present = self.cached.lock().contains_key(session_id);
        let (header_present, entries, cache_writes) = if cached_present {
            let cached = self.cached.lock();
            let session = cached.get(session_id).ok_or_else(|| {
                append_error(
                    0,
                    Vec::new(),
                    CerseiError::Config(format!("Session '{session_id}' is not loaded")),
                )
            })?;
            let entries = build_append_entries(
                session,
                session.active_leaf.clone(),
                parent,
                items,
                || uuid::Uuid::new_v4().to_string(),
                timestamp,
            )
            .map_err(|source| append_error(0, Vec::new(), source))?;
            (session.header.is_some(), entries, true)
        } else {
            if self
                .session_metadata(session_id)
                .await
                .map_err(|source| append_error(0, Vec::new(), source))?
                .is_some()
            {
                let summary = self
                    .read_session_summary(session_id)
                    .await
                    .map_err(|source| append_error(0, Vec::new(), source))?;
                validate_summary_header_session_id(&summary.header, session_id)
                    .map_err(|source| append_error(0, Vec::new(), source))?;
                let active_leaf =
                    active_summary_target(&summary.entries, summary.active_leaf.as_ref())
                        .map_err(|source| append_error(0, Vec::new(), source))?;
                let context = SessionSummaryAppendContext {
                    entries: &summary.entries,
                };
                let entries = build_append_entries(
                    &context,
                    active_leaf,
                    parent,
                    items,
                    || uuid::Uuid::new_v4().to_string(),
                    timestamp,
                )
                .map_err(|source| append_error(0, Vec::new(), source))?;
                (true, entries, false)
            } else {
                self.ensure_cached(session_id)
                    .await
                    .map_err(|source| append_error(0, Vec::new(), source))?;
                let cached = self.cached.lock();
                let session = cached.get(session_id).ok_or_else(|| {
                    append_error(
                        0,
                        Vec::new(),
                        CerseiError::Config(format!("Session '{session_id}' is not loaded")),
                    )
                })?;
                let entries = build_append_entries(
                    session,
                    session.active_leaf.clone(),
                    parent,
                    items,
                    || uuid::Uuid::new_v4().to_string(),
                    timestamp,
                )
                .map_err(|source| append_error(0, Vec::new(), source))?;
                (session.header.is_some(), entries, true)
            }
        };
        if entries.is_empty() {
            return Ok(SessionAppendOutcome::default());
        }

        let root = self
            .root(true)
            .map_err(|source| append_error(0, Vec::new(), source))?
            .ok_or_else(|| {
                append_error(
                    0,
                    Vec::new(),
                    CerseiError::Config("Session root could not be created".to_string()),
                )
            })?;
        let mut file = self
            .open_append_file(session_id)
            .await
            .map_err(|source| append_error(0, Vec::new(), source))?;
        let header = if !header_present {
            let header = self.new_header(session_id, None);
            Self::write_json_line(&mut file, &header)
                .await
                .map_err(|source| append_error(0, Vec::new(), source))?;
            Some(header)
        } else {
            None
        };

        let mut entry_ids = Vec::with_capacity(entries.len());
        for entry in &entries {
            if let Err(source) = Self::write_json_line(&mut file, entry).await {
                return Err(append_error(entry_ids.len(), entry_ids, source));
            }
            entry_ids.push(entry.id().to_string());
        }
        self.finalize_mutation(&root, file)
            .await
            .map_err(|source| append_error(entry_ids.len(), entry_ids.clone(), source))?;

        if let Some(header) = header {
            self.cache_header(session_id, header);
        }
        if cache_writes {
            for entry in &entries {
                self.cache_entry(session_id, entry.clone());
            }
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

        let _write_guard = self
            .lock_session_write(session_id)
            .await
            .map_err(|source| checkpoint_error(0, 0, source))?;
        self.refresh_cached_from_durable(session_id)
            .await
            .map_err(|source| checkpoint_error(0, 0, source))?;
        self.checkpoint_locked(session_id, messages, file_contexts)
            .await
    }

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
            let active_target = session
                .normalize_target(&session.active_leaf)
                .map_err(|source| checkpoint_error(0, 0, source))?;
            let active_leaf_id = session.resolved_entry_id(&active_target);
            let existing_messages = session
                .active_projection(&active_target)
                .map_err(|source| checkpoint_error(0, 0, source))?;
            (session.header.is_some(), active_leaf_id, existing_messages)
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

        let root = self
            .root(true)
            .map_err(|source| checkpoint_error(0, 0, source))?
            .ok_or_else(|| {
                checkpoint_error(
                    0,
                    0,
                    CerseiError::Config("Session root could not be created".to_string()),
                )
            })?;
        let mut file = self
            .open_append_file(session_id)
            .await
            .map_err(|source| checkpoint_error(0, 0, source))?;
        let header = if !header_present {
            let header = self.new_header(session_id, None);
            Self::write_json_line(&mut file, &header)
                .await
                .map_err(|source| checkpoint_error(0, 0, source))?;
            Some(header)
        } else {
            None
        };

        let mut parent_id = active_leaf_id;
        let mut appended_messages = 0usize;
        let mut appended_file_contexts = 0usize;
        let mut entries = Vec::with_capacity(messages.len() - common_len + file_contexts.len());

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
            entries.push(entry);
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
            entries.push(entry);
            appended_file_contexts = appended_file_contexts.saturating_add(1);
        }

        self.finalize_mutation(&root, file)
            .await
            .map_err(|source| {
                checkpoint_error(appended_messages, appended_file_contexts, source)
            })?;

        if let Some(header) = header {
            self.cache_header(session_id, header);
        }
        for entry in entries {
            self.cache_entry(session_id, entry);
        }

        Ok(SessionCheckpointOutcome {
            appended_messages,
            appended_file_contexts,
        })
    }
}

#[async_trait]
impl SessionStore for JsonlSessionStore {
    async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult {
        JsonlSessionStore::checkpoint(self, session_id, messages, file_contexts).await
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        self.load_active_path(session_id).await
    }

    async fn session_entries(&self, session_id: &str) -> Result<Vec<SessionEntry>> {
        Ok(self.load_transcript(session_id).await?.entries)
    }

    async fn delete_session(&self, session_id: &str) -> Result<()> {
        self.validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        let _write_guard = self.lock_session_write(session_id).await?;
        let root = self
            .root(true)?
            .ok_or_else(|| CerseiError::Config("Session root could not be created".to_string()))?;
        let name = self.session_file_name(session_id)?;
        let removal = tokio::task::spawn_blocking(move || root.remove_file(name))
            .await
            .map_err(|error| CerseiError::Config(format!("Session delete task failed: {error}")))?;
        match removal {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        self.cached.lock().remove(session_id);
        Ok(())
    }

    async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        entries: &[SessionAppendItem],
    ) -> SessionAppendResult {
        JsonlSessionStore::append_entries(self, session_id, parent, entries).await
    }

    async fn append_entries_if_revision(
        &self,
        session_id: &str,
        expected: &SessionRevision,
        entries: &[SessionAppendItem],
    ) -> std::result::Result<SessionRevisionAppendOutcome, crate::SessionAppendError> {
        JsonlSessionStore::append_entries_if_revision(self, session_id, expected, entries).await
    }

    async fn terminalize_compression_intent(
        &self,
        session_id: &str,
        terminal: &SessionCompressionIntent,
    ) -> std::result::Result<SessionCompressionIntentTransitionOutcome, crate::SessionAppendError>
    {
        JsonlSessionStore::terminalize_compression_intent(self, session_id, terminal).await
    }

    async fn session_revision(&self, session_id: &str) -> Result<SessionRevision> {
        JsonlSessionStore::session_revision(self, session_id).await
    }

    async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget> {
        JsonlSessionStore::active_leaf_target(self, session_id).await
    }

    async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        JsonlSessionStore::set_active_leaf_target(self, session_id, target).await
    }

    async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionTreeSnapshot>> {
        JsonlSessionStore::tree_snapshot(self, session_id, active_leaf).await
    }

    async fn project_session(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        JsonlSessionStore::project_session(self, session_id, active_leaf).await
    }

    async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<SessionBranchSummary>,
    ) -> Result<SessionMoveOutcome> {
        JsonlSessionStore::move_active_leaf(self, session_id, new_leaf, summary).await
    }

    async fn resolve_session_selection(
        &self,
        session_id: &str,
        selected_entry_id: &str,
    ) -> Result<SessionSelection> {
        JsonlSessionStore::resolve_session_selection(self, session_id, selected_entry_id).await
    }

    async fn abandoned_branch_messages(
        &self,
        session_id: &str,
        from_leaf_id: &str,
        to_target: SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        JsonlSessionStore::abandoned_branch_messages(self, session_id, from_leaf_id, to_target)
            .await
    }

    async fn sessions(&self) -> Result<SessionListing> {
        let mut listing = SessionListing::default();
        let Some(root) = self.root(false)? else {
            return Ok(listing);
        };
        let names = tokio::task::spawn_blocking(move || root.entry_names(""))
            .await
            .map_err(|error| {
                CerseiError::Config(format!("Session listing task failed: {error}"))
            })??;
        for name in names {
            let path = PathBuf::from(&name);
            if path.extension().and_then(|extension| extension.to_str()) != Some("jsonl") {
                continue;
            }
            let id = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("")
                .to_string();
            if !is_valid_session_id(&id) {
                continue;
            }
            let diagnostic_path = self.dir.join(&name);
            let session_lock = self.session_lock(&id);
            let _guard = session_lock.lock().await;
            let _read_guard = self.lock_session_read(&id).await?;
            let result = async {
                let metadata = self.session_metadata(&id).await?.ok_or_else(|| {
                    CerseiError::Config(format!("Session '{id}' disappeared during listing"))
                })?;
                let created_at = metadata.created().ok().and_then(system_time_to_utc);
                let modified_at = metadata.modified().ok().and_then(system_time_to_utc);
                let file = self.open_session_read(&id).await?.ok_or_else(|| {
                    CerseiError::Config(format!("Session '{id}' disappeared during listing"))
                })?;
                session_info_from_jsonl_file(&id, &diagnostic_path, file, created_at, modified_at)
                    .await
            }
            .await;
            match result {
                Ok(session) => listing.sessions.push(session),
                Err(error) => listing.diagnostics.push(SessionFileDiagnostic {
                    path: diagnostic_path,
                    message: error.to_string(),
                }),
            }
            tokio::task::yield_now().await;
        }
        listing
            .sessions
            .sort_by_key(|session| std::cmp::Reverse(session.updated_at));
        Ok(listing)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DurableFileStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

#[derive(Debug)]
struct SessionWriteGuard {
    file: std::fs::File,
}

impl Drop for SessionWriteGuard {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.file);
    }
}

#[derive(Debug, Clone)]
struct CachedSession {
    header: Option<SessionHeader>,
    entries: Vec<SessionEntry>,
    path: Option<PathBuf>,
    path_index: SessionPathIndex,
    active_leaf: SessionLeafTarget,
    generation: u64,
    durable_stamp: Option<DurableFileStamp>,
}

impl CachedSession {
    fn new(
        header: Option<SessionHeader>,
        entries: Vec<SessionEntry>,
        path: Option<PathBuf>,
        active_leaf: SessionLeafTarget,
        generation: u64,
        durable_stamp: Option<DurableFileStamp>,
    ) -> Result<Self> {
        let path_index = SessionPathIndex::new(&entries)?;
        Ok(Self {
            header,
            entries,
            path,
            path_index,
            active_leaf,
            generation,
            durable_stamp,
        })
    }

    fn from_transcript(
        transcript: SessionTranscript,
        active_leaf: SessionLeafTarget,
        generation: u64,
        durable_stamp: Option<DurableFileStamp>,
    ) -> Result<Self> {
        Self::new(
            transcript.header,
            transcript.entries,
            transcript.path,
            active_leaf,
            generation,
            durable_stamp,
        )
    }

    fn to_transcript(&self) -> SessionTranscript {
        SessionTranscript {
            header: self.header.clone(),
            entries: self.entries.clone(),
            path: self.path.clone(),
        }
    }

    fn set_header(&mut self, header: SessionHeader, path: PathBuf) {
        self.header = Some(header);
        if self.path.is_none() {
            self.path = Some(path);
        }
    }

    fn push_entry(&mut self, entry: SessionEntry, active_leaf: SessionLeafTarget) {
        self.path_index.insert(&entry, self.entries.len());
        self.entries.push(entry);
        self.active_leaf = active_leaf;
        self.generation = self.generation.saturating_add(1);
    }

    fn default_leaf_id(&self) -> Option<String> {
        SessionPathIndex::resolved_entry_id(&self.entries, &SessionLeafTarget::Default)
    }

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        SessionPathIndex::resolved_entry_id(&self.entries, target)
    }

    fn active_path_entries(&self, target: &SessionLeafTarget) -> Result<Vec<&SessionEntry>> {
        self.path_index.active_path_entries(&self.entries, target)
    }

    fn normalize_target(&self, target: &SessionLeafTarget) -> Result<SessionLeafTarget> {
        self.path_index.normalize_target(&self.entries, target)
    }

    fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionTreeSnapshot>> {
        let active_path = self.active_path_entries(&active_leaf)?;
        Ok(Arc::new(SessionTreeSnapshot::from_active_path(
            session_id.to_string(),
            self.generation,
            &self.entries,
            active_leaf,
            &active_path,
        )))
    }

    fn projection(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        let active_path = self.active_path_entries(&active_leaf)?;
        Ok(Arc::new(SessionProjectionSnapshot::from_active_path(
            session_id.to_string(),
            self.generation,
            active_leaf,
            &active_path,
        )?))
    }

    fn active_projection(&self, target: &SessionLeafTarget) -> Result<Vec<ProjectedMessage>> {
        let active_path = self.active_path_entries(target)?;
        Ok(crate::session_tree::project_entries(&active_path)?
            .into_iter()
            .map(|entry| ProjectedMessage {
                entry_id: entry.entry_id().to_string(),
                message: entry.message(),
            })
            .collect())
    }

    fn resolve_selection(&self, selected_entry_id: &str) -> Result<SessionSelection> {
        let entry = self.entry(selected_entry_id).ok_or_else(|| {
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
        if let Some(selection) = self.prompt_command_ancestor_selection(entry) {
            return Ok(selection);
        }

        Ok(SessionSelection {
            target_leaf: SessionLeafTarget::Entry(entry.id().to_string()),
            editor_text: None,
        })
    }

    fn prompt_command_ancestor_selection(&self, entry: &SessionEntry) -> Option<SessionSelection> {
        let mut current = Some(entry);
        while let Some(entry) = current {
            if let Some(command) = entry.prompt_command()
                && matches!(
                    command.status,
                    PromptCommandStatus::Queued | PromptCommandStatus::Started
                )
            {
                let target_parent_id = entry.parent_id().and_then(|parent_id| {
                    let parent = self.entry(parent_id)?;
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
            current = entry
                .parent_id()
                .and_then(|parent_id| self.entry(parent_id));
        }
        None
    }

    fn abandoned_branch_messages(
        &self,
        from_leaf_id: &str,
        to_target: &SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        let from_path =
            self.active_path_entries(&SessionLeafTarget::Entry(from_leaf_id.to_string()))?;
        let to_path = self.active_path_entries(to_target)?;
        Ok(branch_messages_after_common_ancestor(&from_path, &to_path))
    }

    fn entry(&self, id: &str) -> Option<&SessionEntry> {
        self.path_index.entry(&self.entries, id)
    }
}

impl SessionAppendContext for CachedSession {
    fn default_leaf_id(&self) -> Option<String> {
        Self::default_leaf_id(self)
    }

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        Self::resolved_entry_id(self, target)
    }

    fn compression_intent_statuses(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<HashMap<String, CompressionIntentStatus>> {
        Ok(Self::active_path_entries(self, target)?
            .into_iter()
            .filter_map(|entry| entry.compression_intent())
            .map(|intent| (intent.intent_id.clone(), intent.status))
            .collect())
    }

    fn compaction_boundary_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(Self::active_path_entries(self, target)?
            .into_iter()
            .filter(|entry| entry.can_start_compaction_suffix())
            .map(|entry| entry.id().to_string())
            .collect())
    }

    fn validate_leaf_target(&self, target: &SessionLeafTarget) -> Result<()> {
        Self::active_path_entries(self, target).map(|_| ())
    }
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

struct SessionSummary {
    header: SessionHeader,
    entries: Vec<SessionSummaryEntry>,
    active_leaf: Option<SessionSummaryActiveLeaf>,
    generation: u64,
}

async fn session_info_from_jsonl_file(
    id: &str,
    path: &Path,
    file: tokio::fs::File,
    file_created_at: Option<chrono::DateTime<chrono::Utc>>,
    file_updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<SessionInfo> {
    let summary = read_session_summary_file(file).await?;
    session_info_from_summary(
        id,
        path,
        &summary.header,
        &summary.entries,
        summary.active_leaf.as_ref(),
        file_created_at,
        file_updated_at,
    )
}

async fn read_session_summary_file(file: tokio::fs::File) -> Result<SessionSummary> {
    let mut lines = BufReader::new(file).lines();
    let mut parser = SessionSummaryParser::default();
    let mut line_number = 0usize;

    while let Some(line) = lines.next_line().await? {
        line_number = line_number.saturating_add(1);
        parser.push_line(line_number, &line)?;
    }

    let (header, entries, active_leaf, generation) = parser.finish()?;
    Ok(SessionSummary {
        header,
        entries,
        active_leaf,
        generation,
    })
}

#[derive(Debug)]
struct SessionSummaryEntry {
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    kind: SessionSummaryEntryKind,
    projection: Option<SessionSummaryProjection>,
    compression_intent: Option<SessionCompressionIntent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionSummaryEntryKind {
    Message,
    Compaction,
    CompressionIntent,
    BranchSummary,
    FileContext,
    ModeSelection,
    PromptCommand,
    RunLifecycle,
    PlanLifecycle,
}

#[derive(Debug)]
struct SessionSummaryActiveLeaf {
    entry_count: usize,
    target: SessionLeafTarget,
}

#[derive(Debug)]
enum SessionSummaryProjection {
    Message(SessionSummaryMessage),
    UserSummary,
    Compaction { first_kept_entry_id: Option<String> },
}

#[derive(Debug)]
struct SessionSummaryMessage {
    role: Role,
    title: Option<String>,
    model: Option<String>,
}

fn session_info_from_summary(
    id: &str,
    path: &Path,
    header: &SessionHeader,
    entries: &[SessionSummaryEntry],
    active_leaf: Option<&SessionSummaryActiveLeaf>,
    file_created_at: Option<chrono::DateTime<chrono::Utc>>,
    file_updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<SessionInfo> {
    if header.id != id {
        return Err(CerseiError::Config(format!(
            "Session transcript header id '{}' does not match session id '{id}'",
            header.id
        )));
    }

    let active_path = active_summary_path(entries, active_leaf)?;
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
        .find_map(|projection| projection.user_title())
        .or_else(|| {
            active_path
                .iter()
                .rev()
                .filter_map(|entry| entry.projection.as_ref())
                .find_map(SessionSummaryProjection::user_title)
        })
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

async fn project_session_from_summary_file(
    session_id: &str,
    file: tokio::fs::File,
    requested_leaf: SessionLeafTarget,
    summary: SessionSummary,
) -> Result<Arc<SessionProjectionSnapshot>> {
    let active_path = summary_path_for_target(&summary.entries, &requested_leaf)?;
    let active_leaf =
        SessionLeafTarget::from_path(active_path.last().map(|entry| entry.id.as_str()));
    let needed_ids = projection_hydration_ids(&active_path)?;
    let hydrated_entries = hydrate_summary_entries(file, &needed_ids).await?;
    let hydrated_path = hydrated_entries.iter().collect::<Vec<_>>();
    let generation = summary.generation;
    Ok(Arc::new(SessionProjectionSnapshot::from_active_path(
        session_id.to_string(),
        generation,
        active_leaf,
        &hydrated_path,
    )?))
}

#[derive(Default)]
struct SessionSummaryParser {
    header: Option<SessionHeader>,
    entries: Vec<SessionSummaryEntry>,
    active_leaf: Option<SessionSummaryActiveLeaf>,
    validator: CanonicalEntryValidator,
    non_empty_line_count: usize,
    generation: u64,
}

impl SessionSummaryParser {
    fn push_line(&mut self, line_number: usize, line: &str) -> Result<()> {
        if line.trim().is_empty() {
            return Ok(());
        }
        self.non_empty_line_count = self.non_empty_line_count.saturating_add(1);
        if self.non_empty_line_count == 1 {
            self.header = Some(parse_session_header_line(line, line_number)?);
            return Ok(());
        }

        let entry = parse_session_entry_line(line, line_number)?;
        self.validator.push(&entry)?;
        self.generation = self.generation.saturating_add(1);
        self.push_entry(entry);
        Ok(())
    }

    fn push_entry(&mut self, entry: SessionEntry) {
        match entry {
            SessionEntry::ActiveLeaf { target_leaf_id, .. } => {
                self.push_active_leaf(target_leaf_id);
            }
            SessionEntry::Message {
                id,
                parent_id,
                timestamp,
                message,
            } => self.push_message(id, parent_id, timestamp, &message),
            SessionEntry::Compaction {
                id,
                parent_id,
                timestamp,
                summary: _,
                first_kept_entry_id,
                ..
            } => self.entries.push(SessionSummaryEntry {
                id,
                parent_id,
                timestamp,
                kind: SessionSummaryEntryKind::Compaction,
                projection: Some(SessionSummaryProjection::Compaction {
                    first_kept_entry_id,
                }),
                compression_intent: None,
            }),
            SessionEntry::BranchSummary {
                id,
                parent_id,
                timestamp,
                summary: _,
                ..
            } => self.entries.push(SessionSummaryEntry {
                id,
                parent_id,
                timestamp,
                kind: SessionSummaryEntryKind::BranchSummary,
                projection: Some(SessionSummaryProjection::UserSummary),
                compression_intent: None,
            }),
            SessionEntry::CompressionIntent {
                id,
                parent_id,
                timestamp,
                intent,
            } => self.entries.push(SessionSummaryEntry {
                id,
                parent_id,
                timestamp,
                kind: SessionSummaryEntryKind::CompressionIntent,
                projection: None,
                compression_intent: Some(intent),
            }),

            SessionEntry::PromptCommand {
                id,
                parent_id,
                timestamp,
                ..
            } => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::PromptCommand,
            ),
            SessionEntry::FileContext {
                id,
                parent_id,
                timestamp,
                ..
            } => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::FileContext,
            ),
            SessionEntry::ModeSelection {
                id,
                parent_id,
                timestamp,
                ..
            } => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::ModeSelection,
            ),
            SessionEntry::RunLifecycle {
                id,
                parent_id,
                timestamp,
                ..
            } => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::RunLifecycle,
            ),
            SessionEntry::PlanLifecycle {
                id,
                parent_id,
                timestamp,
                ..
            } => self.push_non_projected(
                id,
                parent_id,
                timestamp,
                SessionSummaryEntryKind::PlanLifecycle,
            ),
        }
    }
    fn push_active_leaf(&mut self, target_leaf_id: Option<String>) {
        self.active_leaf = Some(SessionSummaryActiveLeaf {
            entry_count: self.entries.len(),
            target: SessionLeafTarget::from_owned(target_leaf_id),
        });
    }

    fn push_message(
        &mut self,
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        message: &Message,
    ) {
        let role = message.role();
        let title = (role == Role::User)
            .then(|| {
                let title = message
                    .display_text()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                (!title.is_empty()).then_some(title)
            })
            .flatten();
        let model = (role == Role::Assistant)
            .then(|| message.metadata().and_then(|metadata| metadata.model))
            .flatten()
            .and_then(|model| summary_optional_string(Some(&model)));
        self.entries.push(SessionSummaryEntry {
            id,
            parent_id,
            timestamp,
            kind: SessionSummaryEntryKind::Message,
            projection: Some(SessionSummaryProjection::Message(SessionSummaryMessage {
                role,
                title,
                model,
            })),
            compression_intent: None,
        });
    }

    fn push_non_projected(
        &mut self,
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        kind: SessionSummaryEntryKind,
    ) {
        self.entries.push(SessionSummaryEntry {
            id,
            parent_id,
            timestamp,
            kind,
            projection: None,
            compression_intent: None,
        });
    }

    fn finish(
        self,
    ) -> Result<(
        SessionHeader,
        Vec<SessionSummaryEntry>,
        Option<SessionSummaryActiveLeaf>,
        u64,
    )> {
        if self.non_empty_line_count == 0 {
            return Err(CerseiError::Config(
                "Session transcript is empty".to_string(),
            ));
        }
        let header = self.header.ok_or_else(|| {
            CerseiError::Config("Session transcript entries require a session header".to_string())
        })?;
        Ok((header, self.entries, self.active_leaf, self.generation))
    }
}

fn summary_optional_string(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(ToString::to_string)
}

fn active_summary_path<'a>(
    entries: &'a [SessionSummaryEntry],
    active_leaf: Option<&SessionSummaryActiveLeaf>,
) -> Result<Vec<&'a SessionSummaryEntry>> {
    summary_path_to_leaf(entries, active_summary_leaf_id(entries, active_leaf)?)
}

fn active_summary_target(
    entries: &[SessionSummaryEntry],
    active_leaf: Option<&SessionSummaryActiveLeaf>,
) -> Result<SessionLeafTarget> {
    Ok(SessionLeafTarget::from_owned(active_summary_leaf_id(
        entries,
        active_leaf,
    )?))
}

fn summary_path_for_target<'a>(
    entries: &'a [SessionSummaryEntry],
    target: &SessionLeafTarget,
) -> Result<Vec<&'a SessionSummaryEntry>> {
    summary_path_to_leaf(entries, summary_target_leaf_id(entries, target)?)
}

fn summary_target_leaf_id(
    entries: &[SessionSummaryEntry],
    target: &SessionLeafTarget,
) -> Result<Option<String>> {
    let leaf_id = match target {
        SessionLeafTarget::Default => entries.last().map(|entry| entry.id.clone()),
        SessionLeafTarget::Root => None,
        SessionLeafTarget::Entry(id) => {
            let id = id.trim();
            (!id.is_empty()).then(|| id.to_string())
        }
    };
    if let Some(id) = &leaf_id
        && !entries.iter().any(|entry| entry.id == *id)
    {
        return Err(CerseiError::Config(format!(
            "Session branch references missing entry '{id}'"
        )));
    }
    Ok(leaf_id)
}

fn summary_path_to_leaf(
    entries: &[SessionSummaryEntry],
    leaf_id: Option<String>,
) -> Result<Vec<&SessionSummaryEntry>> {
    let Some(leaf_id) = leaf_id else {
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
        current_id = entry.parent_id.as_deref();
    }
    path.reverse();
    Ok(path)
}

struct SessionSummaryAppendContext<'a> {
    entries: &'a [SessionSummaryEntry],
}

impl SessionAppendContext for SessionSummaryAppendContext<'_> {
    fn default_leaf_id(&self) -> Option<String> {
        self.entries.last().map(|entry| entry.id.clone())
    }
    fn compression_intent_statuses(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<HashMap<String, CompressionIntentStatus>> {
        Ok(summary_path_for_target(self.entries, target)?
            .into_iter()
            .filter_map(|entry| entry.compression_intent.as_ref())
            .map(|intent| (intent.intent_id.clone(), intent.status))
            .collect())
    }

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        match target {
            SessionLeafTarget::Default => self.default_leaf_id(),
            SessionLeafTarget::Root => None,
            SessionLeafTarget::Entry(id) => {
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_string())
            }
        }
    }

    fn compaction_boundary_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(summary_path_for_target(self.entries, target)?
            .into_iter()
            .filter(|entry| summary_entry_can_start_compaction_suffix(entry))
            .map(|entry| entry.id.clone())
            .collect())
    }

    fn validate_leaf_target(&self, target: &SessionLeafTarget) -> Result<()> {
        summary_path_for_target(self.entries, target).map(|_| ())
    }
}

fn summary_entry_can_start_compaction_suffix(entry: &SessionSummaryEntry) -> bool {
    matches!(
        entry.kind,
        SessionSummaryEntryKind::Message | SessionSummaryEntryKind::BranchSummary
    )
}

fn active_summary_leaf_id(
    entries: &[SessionSummaryEntry],
    active_leaf: Option<&SessionSummaryActiveLeaf>,
) -> Result<Option<String>> {
    let Some(active_leaf) = active_leaf else {
        return Ok(entries.last().map(|entry| entry.id.clone()));
    };
    let selected_leaf_id = match &active_leaf.target {
        SessionLeafTarget::Default => entries
            .get(..active_leaf.entry_count)
            .and_then(|entries| entries.last())
            .map(|entry| entry.id.clone()),
        SessionLeafTarget::Root => None,
        SessionLeafTarget::Entry(id) => {
            let id = id.trim();
            (!id.is_empty()).then(|| id.to_string())
        }
    };
    if let Some(id) = &selected_leaf_id
        && !entries
            .get(..active_leaf.entry_count)
            .is_some_and(|entries| entries.iter().any(|entry| entry.id == *id))
    {
        return Err(CerseiError::Config(format!(
            "Active leaf references unknown or later targetLeafId '{id}'"
        )));
    }

    let mut active_ids = selected_leaf_id
        .iter()
        .cloned()
        .collect::<HashSet<String>>();
    let mut latest = None;
    for entry in entries.iter().skip(active_leaf.entry_count) {
        let extends_active_branch = match entry.parent_id.as_deref() {
            Some(parent_id) => active_ids.contains(parent_id),
            None => selected_leaf_id.is_none(),
        };
        if extends_active_branch {
            active_ids.insert(entry.id.clone());
            latest = Some(entry.id.clone());
        }
    }

    Ok(latest.or(selected_leaf_id))
}

fn projection_hydration_ids(path: &[&SessionSummaryEntry]) -> Result<HashSet<String>> {
    Ok(path.iter().map(|entry| entry.id.clone()).collect())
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
                SessionSummaryProjection::Message(_) | SessionSummaryProjection::UserSummary => {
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
        SessionSummaryProjection::Message(_) | SessionSummaryProjection::UserSummary => None,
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
    fn user_title(&self) -> Option<String> {
        match self {
            Self::Message(message) => (message.role == Role::User)
                .then(|| message.title.clone())
                .flatten(),
            Self::UserSummary | Self::Compaction { .. } => None,
        }
    }

    fn model(&self) -> Option<String> {
        match self {
            Self::Message(message) => message.model.clone(),
            Self::UserSummary | Self::Compaction { .. } => None,
        }
    }
}

#[derive(Deserialize)]
struct SessionEntryEnvelope<'a> {
    #[serde(rename = "type", borrow)]
    entry_type: &'a str,
    #[serde(default, borrow)]
    id: Option<&'a str>,
}

async fn hydrate_summary_entries(
    file: tokio::fs::File,
    needed_ids: &HashSet<String>,
) -> Result<Vec<SessionEntry>> {
    if needed_ids.is_empty() {
        return Ok(Vec::new());
    }

    let mut lines = BufReader::new(file).lines();
    let mut line_number = 0usize;
    let mut entries = Vec::with_capacity(needed_ids.len());
    let mut seen = HashSet::with_capacity(needed_ids.len());
    while let Some(line) = lines.next_line().await? {
        line_number = line_number.saturating_add(1);
        if line.trim().is_empty() {
            continue;
        }
        let envelope: SessionEntryEnvelope<'_> = serde_json::from_str(&line).map_err(|source| {
            CerseiError::Config(format!(
                "Session transcript line {line_number} has an invalid entry envelope: {source}"
            ))
        })?;
        if envelope.entry_type == "session" {
            continue;
        }
        let Some(id) = envelope.id else {
            continue;
        };
        if !needed_ids.contains(id) {
            continue;
        }
        entries.push(parse_session_entry_line(&line, line_number)?);
        seen.insert(id.to_string());
    }

    if seen.len() != needed_ids.len() {
        let missing = needed_ids
            .iter()
            .find(|id| !seen.contains(*id))
            .map_or("<unknown>", String::as_str);
        return Err(CerseiError::Config(format!(
            "Session projection references missing entry '{missing}'"
        )));
    }
    Ok(entries)
}

fn validate_summary_header_session_id(header: &SessionHeader, session_id: &str) -> Result<()> {
    if header.id == session_id {
        return Ok(());
    }

    Err(CerseiError::Config(format!(
        "Session transcript header id '{}' does not match session id '{session_id}'",
        header.id
    )))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        SessionBranchSummary, SessionCompaction, SessionCompactionDetails, SessionDisplayItem,
        new_session_id, sanitize_session_cwd,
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

    fn display_item_text_len(item: &SessionDisplayItem) -> usize {
        match item {
            SessionDisplayItem::Message(message) => message.display_text().len(),
            SessionDisplayItem::SubagentCompletions(completions) => completions
                .iter()
                .map(|completion| {
                    completion.description().len() + completion.result_preview().len()
                })
                .sum(),
            SessionDisplayItem::PlanLifecycle(_) => 0,
            SessionDisplayItem::Compaction(_) => 0,
            SessionDisplayItem::BranchSummary(summary) => summary.len(),
        }
    }

    fn first_test_entry_id(outcome: SessionAppendOutcome) -> Result<String> {
        outcome
            .entry_ids
            .into_iter()
            .next()
            .ok_or_else(|| CerseiError::Config("test append did not write an entry".to_string()))
    }

    async fn write_test_message_entry(
        memory: &JsonlSessionStore,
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
        memory: &JsonlSessionStore,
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

    async fn write_large_tool_compaction_cycle(
        memory: &JsonlSessionStore,
        parent: &str,
        index: usize,
        large_output: &str,
    ) -> Result<(String, String)> {
        let assistant = write_test_message_entry(
            memory,
            "session-a",
            Message::assistant(format!("running tool {index}")),
            Some(parent),
        )
        .await?;
        let tool = write_test_message_entry(
            memory,
            "session-a",
            Message::tool_result(
                format!("tool-{index}"),
                "shell",
                large_output.to_string(),
                false,
            ),
            Some(&assistant),
        )
        .await?;
        let kept = write_test_message_entry(
            memory,
            "session-a",
            Message::user(format!("kept request {index}")),
            Some(&tool),
        )
        .await?;
        write_test_compaction_entry(
            memory,
            "session-a",
            SessionCompaction {
                summary: format!("summary {index}"),
                first_kept_entry_id: Some(kept.clone()),
                tokens_before: 1_000_000,
                details: None,
            },
            Some(&kept),
        )
        .await?;
        let after = write_test_message_entry(
            memory,
            "session-a",
            Message::assistant(format!("after compaction {index}")),
            None,
        )
        .await?;
        Ok((after, kept))
    }

    async fn write_test_branch_summary_entry(
        memory: &JsonlSessionStore,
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
        memory: &JsonlSessionStore,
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
    async fn checkpoint_finalize_failure_does_not_promote_cache_and_noop_skips_finalize() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let initial_messages = [Message::user("hello")];
        memory
            .checkpoint("session-a", &initial_messages, &[])
            .await
            .unwrap();

        memory.inject_finalize_failure();
        let noop = memory
            .checkpoint("session-a", &initial_messages, &[])
            .await
            .expect("no-op checkpoint should not finalize the file");
        assert_eq!(noop, SessionCheckpointOutcome::default());

        let error = memory
            .checkpoint(
                "session-a",
                &[Message::user("hello"), Message::assistant("durable tail")],
                &[],
            )
            .await
            .expect_err("injected finalize failure should be returned");
        assert_eq!(error.appended_messages, 1);
        assert_eq!(error.appended_file_contexts, 0);
        assert!(error.to_string().contains(INJECTED_FINALIZE_ERROR));

        {
            let cached = memory.cached.lock();
            let cached = cached.get("session-a").expect("session should stay cached");
            assert_eq!(cached.generation, 1);
            assert_eq!(cached.entries.len(), 1);
            assert_eq!(
                cached
                    .active_projection(&cached.active_leaf)
                    .unwrap()
                    .iter()
                    .map(|projected| projected.message.display_text())
                    .collect::<Vec<_>>(),
                ["hello"]
            );
        }

        let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
            .load_transcript("session-a")
            .await
            .unwrap();
        assert_eq!(reloaded.entries.len(), 2);
        assert_eq!(
            reloaded
                .active_projection(&SessionLeafTarget::Default)
                .unwrap()
                .iter()
                .map(|projected| projected.message.display_text())
                .collect::<Vec<_>>(),
            ["hello", "durable tail"]
        );
    }

    #[tokio::test]
    async fn large_anchored_read_jsonl_persists_one_canonical_copy_without_artifact() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let raw = (0..3_000)
            .map(|line| format!("Anchor{line}§let value_{line} = {line};"))
            .collect::<Vec<_>>()
            .join("\n");
        let details = json!({
            "tool_output_projection": {
                "display_availability": "canonical_message",
                "raw_artifact": null,
                "reductions": [],
                "retention": {
                    "shell": null,
                    "source_reads": [{
                        "path": "src/lib.rs",
                        "include_anchors": true,
                        "start_line": 1,
                        "end_line": 3_000,
                        "total_lines": 3_000,
                        "content_fingerprint": "fingerprint"
                    }],
                    "file_changes": [],
                    "retrieval": null,
                    "failure": {
                        "is_error": false,
                        "retry_policy": "retryable",
                        "critical_lines": []
                    },
                    "summary_eligibility": "source_preserving"
                }
            }
        });
        memory
            .checkpoint(
                "session-a",
                &[
                    Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                        id: "read-1".to_string(),
                        name: "read_file".to_string(),
                        arguments: json!({ "paths": ["src/lib.rs"], "include_anchors": true }),
                        provider_data: serde_json::Value::Null,
                        provider_metadata: cersei_types::ProviderMetadata::default(),
                    }]),
                    Message::tool_result_with_details(
                        "read-1",
                        "read_file",
                        cersei_types::ToolResultContent::Text(raw.clone()),
                        false,
                        details,
                    ),
                ],
                &[],
            )
            .await
            .unwrap();

        fn exact_string_copies(value: &serde_json::Value, expected: &str) -> usize {
            match value {
                serde_json::Value::String(value) => usize::from(value == expected),
                serde_json::Value::Array(values) => values
                    .iter()
                    .map(|value| exact_string_copies(value, expected))
                    .sum(),
                serde_json::Value::Object(values) => values
                    .values()
                    .map(|value| exact_string_copies(value, expected))
                    .sum(),
                _ => 0,
            }
        }

        let jsonl = tokio::fs::read_to_string(memory.session_path("session-a"))
            .await
            .unwrap();
        let copies = jsonl
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .map(|value| exact_string_copies(&value, &raw))
            .sum::<usize>();
        assert_eq!(copies, 1);

        let restored = memory.load("session-a").await.unwrap();
        let result = restored
            .iter()
            .find_map(Message::as_tool_result)
            .expect("tool result should restore");
        assert_eq!(result.display_content_text(), raw);
        let projection = &result.details["tool_output_projection"];
        assert!(projection.get("model_text").is_none());
        assert!(projection.get("display_fallback").is_none());
        assert!(projection["raw_artifact"].is_null());
    }

    #[tokio::test]
    async fn mode_selection_persists_on_active_branch_without_model_message() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let selection = ModeSelection::single(cersei_types::TurnMode::Build(
            cersei_types::BuildSubmode::Code,
        ));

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
    async fn cached_append_rejects_corrupted_durable_file() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

        write_test_message_entry(&memory, "session-a", Message::user("first"), None)
            .await
            .unwrap();
        memory
            .tree_snapshot("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();

        let path = temp.path().join("session-a.jsonl");
        let before = tokio::fs::read(&path).await.unwrap();
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .await
            .unwrap();
        file.write_all(b"{not valid json\n").await.unwrap();

        let error = write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("must not append"),
            None,
        )
        .await
        .expect_err("cached appends must validate the durable JSONL after locking");
        assert!(error.to_string().contains("not valid JSON"));
        let after = tokio::fs::read(&path).await.unwrap();
        assert_eq!(&after[..before.len()], before);
        assert!(
            !String::from_utf8(after)
                .unwrap()
                .contains("must not append")
        );
    }

    #[tokio::test]
    async fn live_projection_keeps_full_display_while_model_and_tree_stay_bounded() {
        const LARGE_OUTPUT_CHARS: usize = 100_000;
        const BOUNDED_MODEL_CHARS: usize = 10_000;
        const BOUNDED_TREE_SNIPPET_CHARS: usize = 10_000;

        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let large_output = "x".repeat(LARGE_OUTPUT_CHARS);

        let mut parent =
            write_test_message_entry(&memory, "session-a", Message::user("start"), None)
                .await
                .unwrap();
        let mut latest_kept = parent.clone();
        for index in 0..3 {
            (parent, latest_kept) =
                write_large_tool_compaction_cycle(&memory, &parent, index, &large_output)
                    .await
                    .unwrap();
        }

        memory
            .tree_snapshot("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();

        let active_leaf = memory.active_leaf_target("session-a").await.unwrap();
        let projection = memory
            .project_session("session-a", active_leaf.clone())
            .await
            .expect("live projection should use the indexed cache");
        let tree = memory
            .tree_snapshot("session-a", active_leaf)
            .await
            .expect("tree snapshot should use the indexed cache");
        let selection = memory
            .resolve_session_selection("session-a", &latest_kept)
            .await
            .expect("selection should use the indexed cache");

        let model_chars: usize = projection
            .model_messages
            .iter()
            .map(|message| message.display_text().len())
            .sum();
        let display_chars: usize = projection
            .display_items
            .iter()
            .map(display_item_text_len)
            .sum();
        let tree_snippet_chars: usize = tree.rows.iter().map(|row| row.snippet.len()).sum();

        assert!(model_chars < BOUNDED_MODEL_CHARS);
        assert!(display_chars >= LARGE_OUTPUT_CHARS);
        assert!(tree_snippet_chars < BOUNDED_TREE_SNIPPET_CHARS);
        assert!(selection.editor_text.is_some());
        assert_eq!(
            projection
                .model_messages
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["summary 2", "kept request 2", "after compaction 2"]
        );
    }

    #[tokio::test]
    async fn cold_resume_projection_and_append_do_not_cache_full_transcript() {
        const LARGE_OUTPUT_CHARS: usize = 100_000;

        let temp = tempfile::tempdir().unwrap();
        let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let large_output = "x".repeat(LARGE_OUTPUT_CHARS);

        let mut parent =
            write_test_message_entry(&writer, "session-a", Message::user("start"), None)
                .await
                .unwrap();
        for index in 0..3 {
            (parent, _) = write_large_tool_compaction_cycle(&writer, &parent, index, &large_output)
                .await
                .unwrap();
        }

        let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let active_leaf = cold.active_leaf_target("session-a").await.unwrap();
        assert!(!cold.cached.lock().contains_key("session-a"));

        let projection = cold
            .project_session("session-a", active_leaf)
            .await
            .expect("cold projection should hydrate the complete active display path");
        assert!(!cold.cached.lock().contains_key("session-a"));

        write_test_message_entry(&cold, "session-a", Message::user("follow up"), None)
            .await
            .expect("cold append should validate from summary without full cache");
        assert!(!cold.cached.lock().contains_key("session-a"));

        let display_chars: usize = projection
            .display_items
            .iter()
            .map(display_item_text_len)
            .sum();
        assert!(display_chars >= LARGE_OUTPUT_CHARS);
        assert!(projection.display_items.iter().any(
            |item| matches!(item, SessionDisplayItem::Message(message) if message.display_text() == "start")
        ));
    }

    #[tokio::test]
    async fn append_entries_validation_failure_writes_nothing() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory =
            std::sync::Arc::new(JsonlSessionStore::with_cwd(temp.path(), "/workspace/app"));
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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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
    async fn fork_writes_selected_path_and_exact_origin() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
            .fork(
                "source",
                &context,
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

        assert_eq!(
            transcript
                .header
                .as_ref()
                .and_then(|header| header.origin.as_ref()),
            Some(&SessionForkOrigin {
                session_id: "source".to_string(),
                entry_id: context,
            })
        );
    }

    #[tokio::test]
    async fn fork_preserves_typed_tool_output_projection_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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

                provider_metadata: cersei_types::ProviderMetadata::default(),
            }]),
            Some(&root),
        )
        .await
        .unwrap();
        let projection = json!({
            "display_fallback": "rich raw output",
            "display_availability": "persisted",
            "raw_artifact": {
                "path": "artifacts/tool-output/ab/hash.txt",
                "sha256": "hash",
                "bytes": 123_456
            },
            "reductions": [{
                "kind": "semantic_shell",
                "strategy": "cargo_test",
                "detail": "cargo test",
                "original_bytes": 123_456,
                "reduced_bytes": 128,
                "lossy": true
            }],
            "retention": {
                "shell": null,
                "source_reads": [],
                "file_changes": [],
                "retrieval": null,
                "failure": {
                    "is_error": false,
                    "retry_policy": "retryable",
                    "critical_lines": []
                },
                "summary_eligibility": "already_semantically_reduced"
            }
        });
        let tool_result = write_test_message_entry(
            &memory,
            "source",
            Message::tool_result_with_details(
                "tool-1",
                "shell",
                cersei_types::ToolResultContent::Text("summary plus pointer".to_string()),
                false,
                json!({ "tool_output_projection": projection.clone() }),
            ),
            Some(&assistant),
        )
        .await
        .unwrap();

        memory
            .fork(
                "source",
                &tool_result,
                "target",
                SessionLeafTarget::Entry(tool_result.clone()),
            )
            .await
            .unwrap();

        let messages = memory.load("target").await.unwrap();
        let stored_projection = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == "tool-1")
            .map(|result| result.details["tool_output_projection"].clone())
            .expect("typed tool output projection should be present");

        assert_eq!(stored_projection, projection);
    }

    #[tokio::test]
    async fn fork_preserves_compaction_entry() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
            .fork(
                "source",
                &compaction,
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
    async fn fork_preserves_summary_with_external_source_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
            .fork(
                "source",
                &summary,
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
    async fn fork_rejects_existing_target_session() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

        let source = write_test_message_entry(&memory, "source", Message::user("root"), None)
            .await
            .unwrap();

        write_test_message_entry(&memory, "target", Message::user("existing"), None)
            .await
            .unwrap();

        let error = memory
            .fork("source", &source, "target", SessionLeafTarget::Default)
            .await
            .expect_err("branch target collision should be rejected");

        assert!(error.to_string().contains("already exists"));
        let messages = memory.load("target").await.unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].display_text(), "existing");
    }

    #[tokio::test]
    async fn fork_rejects_missing_source() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

        let error = memory
            .fork(
                "missing",
                "missing-entry",
                "target",
                SessionLeafTarget::Default,
            )
            .await
            .expect_err("missing source should be rejected");

        assert!(error.to_string().contains("does not exist"));
        assert!(!temp.path().join("target.jsonl").exists());
    }

    #[tokio::test]
    async fn append_with_invalid_parent_does_not_create_header_only_session() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

        let error = write_test_message_entry(&memory, "../outside", Message::user("bad"), None)
            .await
            .expect_err("path-like session id should be rejected");

        assert!(error.to_string().contains("Invalid session id"));
        assert!(!temp.path().join("..").join("outside.jsonl").exists());
    }

    #[tokio::test]
    async fn missing_active_leaf_returns_error() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry("a".to_string()))
            .await
            .expect_err("parent cycles should be rejected");

        assert!(error.to_string().contains("parentId"));
    }

    #[tokio::test]
    async fn active_leaf_selection_persists_across_memory_reload() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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

        let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
    async fn setting_same_active_leaf_is_noop() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(root))
            .await
            .unwrap();

        let transcript = memory.load_transcript("session-a").await.unwrap();
        let active_leaf_entries = transcript
            .entries
            .iter()
            .filter(|entry| matches!(entry, SessionEntry::ActiveLeaf { .. }))
            .count();

        assert_eq!(active_leaf_entries, 1);
    }

    #[tokio::test]
    async fn active_leaf_selection_advances_to_appended_descendant_on_reload() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
            ModeSelection::single(cersei_types::TurnMode::Plan),
        )
        .await
        .unwrap();

        let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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
    async fn compaction_first_kept_entry_must_be_on_active_branch() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

        let root = write_test_message_entry(&memory, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        let abandoned = write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("abandoned"),
            Some(&root),
        )
        .await
        .unwrap();
        let active = write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("active"),
            Some(&root),
        )
        .await
        .unwrap();

        let error = write_test_compaction_entry(
            &memory,
            "session-a",
            SessionCompaction {
                summary: "summary".to_string(),
                first_kept_entry_id: Some(abandoned),
                tokens_before: 80,
                details: None,
            },
            Some(&active),
        )
        .await
        .expect_err("compaction boundary should be on the compacted branch");

        assert!(error.to_string().contains("active path"));
    }

    #[tokio::test]
    async fn checkpoint_rejects_rewrite_inside_compacted_projection() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .fork("source", "root", "target", SessionLeafTarget::Default)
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let error = memory
            .fork("source", "root", "target", SessionLeafTarget::Default)
            .await
            .expect_err("branching should reject malformed source JSONL");

        assert!(error.to_string().contains("missing firstKeptEntryId"));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
        assert!(!temp.path().join("target.jsonl").exists());
    }

    #[tokio::test]
    async fn sessions_counts_message_entries() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

        memory
            .checkpoint(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
                &[],
            )
            .await
            .unwrap();

        let sessions = memory.sessions().await.unwrap().sessions;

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
                "summary": "[CONTINUATION_CHECKPOINT] private checkpoint",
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

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let sessions = memory.sessions().await.unwrap().sessions;

        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].message_count, 2);
        assert_eq!(sessions[0].title, "old request");
        assert!(!sessions[0].title.contains("CONTINUATION_CHECKPOINT"));
        assert_eq!(
            sessions[0]
                .updated_at
                .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            "2026-06-02T08:23:52.000Z"
        );
    }

    #[tokio::test]
    async fn sessions_use_persisted_active_leaf_metadata() {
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
                "id": "root",
                "parentId": null,
                "timestamp": "2026-06-02T08:23:49.000Z",
                "message": Message::user("selected title")
            }),
            json!({
                "type": "message",
                "id": "selected-leaf",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:50.000Z",
                "message": Message::assistant("selected answer")
            }),
            json!({
                "type": "active_leaf",
                "id": "active",
                "timestamp": "2026-06-02T08:23:51.000Z",
                "targetLeafId": "selected-leaf"
            }),
            json!({
                "type": "message",
                "id": "other-leaf",
                "parentId": "root",
                "timestamp": "2026-06-02T08:23:52.000Z",
                "message": Message::user("wrong branch")
            }),
        ]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        tokio::fs::write(&path, format!("{content}\n"))
            .await
            .unwrap();

        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let sessions = memory.sessions().await.unwrap().sessions;

        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].message_count, 2);
        assert_eq!(sessions[0].title, "selected title");
    }

    #[tokio::test]
    async fn sessions_isolate_malformed_files_with_diagnostics() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        memory
            .checkpoint("valid", &[Message::user("valid session")], &[])
            .await
            .unwrap();
        tokio::fs::write(temp.path().join("broken.jsonl"), "{not-json\n")
            .await
            .unwrap();

        let listing = memory.sessions().await.unwrap();

        assert_eq!(listing.sessions.len(), 1);
        assert_eq!(listing.sessions[0].id, "valid");
        assert_eq!(listing.diagnostics.len(), 1);
        assert_eq!(
            listing.diagnostics[0]
                .path
                .file_name()
                .and_then(|name| name.to_str()),
            Some("broken.jsonl")
        );
        assert!(!listing.diagnostics[0].message.trim().is_empty());
    }
    #[tokio::test]
    async fn session_listing_has_canonical_schema_and_invariant_parity() {
        let cases = [
            (
                "missing-source",
                json!({
                    "type": "branch_summary",
                    "id": "summary",
                    "parentId": "root",
                    "timestamp": "2026-06-02T08:23:50.000Z",
                    "summary": "summary",
                    "targetLeafId": "root",
                    "messageCount": 1
                }),
            ),
            (
                "invalid-target",
                json!({
                    "type": "branch_summary",
                    "id": "summary",
                    "parentId": "root",
                    "timestamp": "2026-06-02T08:23:50.000Z",
                    "summary": "summary",
                    "sourceLeafId": "root",
                    "targetLeafId": "",
                    "messageCount": 1
                }),
            ),
            (
                "missing-count",
                json!({
                    "type": "branch_summary",
                    "id": "summary",
                    "parentId": "root",
                    "timestamp": "2026-06-02T08:23:50.000Z",
                    "summary": "summary",
                    "sourceLeafId": "root",
                    "targetLeafId": "root"
                }),
            ),
            (
                "unknown-field",
                json!({
                    "type": "branch_summary",
                    "id": "summary",
                    "parentId": "root",
                    "timestamp": "2026-06-02T08:23:50.000Z",
                    "summary": "summary",
                    "sourceLeafId": "root",
                    "targetLeafId": "root",
                    "messageCount": 1,
                    "unexpected": true
                }),
            ),
            (
                "unknown-active-leaf",
                json!({
                    "type": "active_leaf",
                    "id": "selection",
                    "timestamp": "2026-06-02T08:23:50.000Z",
                    "targetLeafId": "missing"
                }),
            ),
        ];

        for (session_id, malformed_entry) in cases {
            let temp = tempfile::tempdir().unwrap();
            let raw = jsonl_lines([
                json!({
                    "type": "session",
                    "version": TREE_SESSION_VERSION,
                    "id": session_id,
                    "timestamp": "2026-06-02T08:23:48.917Z",
                    "cwd": "/workspace/app"
                }),
                canonical_message("root", None, "root"),
                malformed_entry,
            ]);
            let canonical_error = parse_tree(&raw)
                .expect_err("canonical loading should reject malformed entry")
                .to_string();
            tokio::fs::write(temp.path().join(format!("{session_id}.jsonl")), raw)
                .await
                .unwrap();

            let listing = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
                .sessions()
                .await
                .unwrap();

            assert!(listing.sessions.is_empty(), "{session_id}");
            assert_eq!(listing.diagnostics.len(), 1, "{session_id}");
            assert_eq!(
                listing.diagnostics[0].message, canonical_error,
                "listing and canonical load diverged for {session_id}"
            );
        }
    }

    #[tokio::test]
    async fn rejects_previous_mimir_version_explicitly() {
        let temp = tempfile::tempdir().unwrap();
        let content = jsonl_lines([
            json!({
                "type": "session",
                "version": TREE_SESSION_VERSION - 1,
                "id": "old",
                "timestamp": "2026-06-02T08:23:48.917Z",
                "cwd": "/workspace/app"
            }),
            canonical_message("root", None, "old"),
        ]);
        tokio::fs::write(temp.path().join("old.jsonl"), content)
            .await
            .unwrap();

        let error = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
            .load_transcript("old")
            .await
            .expect_err("previous Mimir version must be rejected");

        assert!(error.to_string().contains("version 5 is not supported"));
        assert!(error.to_string().contains("expected Mimir version 6"));
    }

    #[tokio::test]
    async fn realtime_follow_up_is_one_chronological_tree_row_on_active_branch() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        memory
            .append_entries(
                "live",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("start")),
                    SessionAppendItem::Message(Message::assistant("working")),
                ],
            )
            .await
            .unwrap();
        let command = crate::SessionPromptCommand {
            command_id: "prompt-live".to_string(),
            status: crate::PromptCommandStatus::Queued,
            text: "Live Prompting — steer the agent mid-task".to_string(),
            references: Vec::new(),
            skills: Vec::new(),
            subagents: Vec::new(),
            subagent_completions: Vec::new(),
            images: Vec::new(),
            prompt_intent: cersei_types::PromptIntent::RealtimeFollowUp,
            task_intent: cersei_types::TaskIntent::AutoRoute,
        };
        memory
            .append_entries(
                "live",
                SessionAppendParent::Active,
                &[SessionAppendItem::PromptCommand(command.clone())],
            )
            .await
            .unwrap();
        let mut started = command.clone();
        started.status = crate::PromptCommandStatus::Started;
        memory
            .append_entries(
                "live",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::PromptCommand(started),
                    SessionAppendItem::Message(Message::user(command.text.clone())),
                    SessionAppendItem::Message(Message::assistant("steered")),
                ],
            )
            .await
            .unwrap();
        let mut completed = command;
        completed.status = crate::PromptCommandStatus::Completed;
        memory
            .append_entries(
                "live",
                SessionAppendParent::Active,
                &[SessionAppendItem::PromptCommand(completed)],
            )
            .await
            .unwrap();

        let snapshot = memory
            .tree_snapshot("live", SessionLeafTarget::Default)
            .await
            .unwrap();
        let rows = snapshot
            .rows
            .iter()
            .map(|row| (row.kind, row.snippet.as_str(), row.parent_id.as_deref()))
            .collect::<Vec<_>>();

        assert_eq!(snapshot.rows.len(), 4);
        assert_eq!(
            snapshot
                .rows
                .iter()
                .filter(|row| row.snippet.contains("Live Prompting"))
                .count(),
            1
        );
        assert_eq!(rows[0].1, "start");
        assert_eq!(rows[1].1, "working");
        assert_eq!(rows[2].1, "Live Prompting — steer the agent mid-task");
        assert_eq!(rows[2].2, Some(snapshot.rows[1].entry_id.as_str()));
        assert_eq!(rows[3].1, "steered");
        assert!(snapshot.rows[3].is_active_leaf);
        assert_eq!(
            snapshot.selected_entry_id.as_deref(),
            Some(snapshot.rows[3].entry_id.as_str())
        );
        assert_eq!(
            snapshot
                .rows
                .iter()
                .filter(|row| row.parent_id.is_none())
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn conditional_append_matches_uncached_and_cached_revisions() {
        let temp = tempfile::tempdir().unwrap();
        let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&writer, "session-a", Message::user("root"), None)
            .await
            .unwrap();

        let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let cold_revision = cold.session_revision("session-a").await.unwrap();
        assert!(!cold.cached.lock().contains_key("session-a"));
        assert!(matches!(
            cold_revision.active_leaf,
            SessionRevisionLeaf::Entry { .. }
        ));
        let empty = cold
            .append_entries_if_revision("session-a", &cold_revision, &[])
            .await
            .unwrap();
        assert_eq!(
            empty,
            SessionRevisionAppendOutcome::Appended(SessionAppendOutcome::default())
        );
        assert!(!cold.cached.lock().contains_key("session-a"));

        let uncached = cold
            .append_entries_if_revision(
                "session-a",
                &cold_revision,
                &[SessionAppendItem::Message(Message::assistant("uncached"))],
            )
            .await
            .unwrap();
        assert!(matches!(
            uncached,
            SessionRevisionAppendOutcome::Appended(_)
        ));
        assert!(!cold.cached.lock().contains_key("session-a"));
        let after_uncached = cold.session_revision("session-a").await.unwrap();
        assert_eq!(after_uncached.generation, cold_revision.generation + 1);

        cold.tree_snapshot("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();
        assert!(cold.cached.lock().contains_key("session-a"));
        assert_eq!(
            cold.session_revision("session-a").await.unwrap(),
            after_uncached
        );
        let cached = cold
            .append_entries_if_revision(
                "session-a",
                &after_uncached,
                &[SessionAppendItem::CompressionIntent(
                    crate::SessionCompressionIntent::queued(
                        "intent-a",
                        after_uncached.clone(),
                        after_uncached.active_leaf.clone(),
                    ),
                )],
            )
            .await
            .unwrap();
        assert!(matches!(cached, SessionRevisionAppendOutcome::Appended(_)));
        let projection = cold
            .project_session("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();
        assert_eq!(projection.pending_compression_intents.len(), 1);
        assert_eq!(
            projection.revision(),
            cold.session_revision("session-a").await.unwrap()
        );

        let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let cold_projection = reloaded
            .project_session("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();
        assert!(!reloaded.cached.lock().contains_key("session-a"));
        assert_eq!(cold_projection.pending_compression_intents.len(), 1);
    }

    #[tokio::test]
    async fn conditional_append_rejects_leaf_move_and_same_leaf_new_generation() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let first = write_test_message_entry(&memory, "session-a", Message::user("first"), None)
            .await
            .unwrap();
        let second = write_test_message_entry(
            &memory,
            "session-a",
            Message::assistant("second"),
            Some(&first),
        )
        .await
        .unwrap();
        let expected = memory.session_revision("session-a").await.unwrap();

        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(first))
            .await
            .unwrap();
        assert!(matches!(
            memory
                .append_entries_if_revision(
                    "session-a",
                    &expected,
                    &[SessionAppendItem::Message(Message::user("stale leaf"))],
                )
                .await
                .unwrap(),
            SessionRevisionAppendOutcome::Stale { .. }
        ));
        memory
            .set_active_leaf_target("session-a", SessionLeafTarget::Entry(second))
            .await
            .unwrap();
        let stale = memory
            .append_entries_if_revision(
                "session-a",
                &expected,
                &[SessionAppendItem::Message(Message::user(
                    "stale generation",
                ))],
            )
            .await
            .unwrap();
        let SessionRevisionAppendOutcome::Stale { current } = stale else {
            panic!("returning to the same leaf must not revive an old revision");
        };
        assert_eq!(current.active_leaf, expected.active_leaf);
        assert!(current.generation > expected.generation);

        let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        assert_eq!(
            reloaded.session_revision("session-a").await.unwrap(),
            current
        );
    }

    #[tokio::test]
    async fn independent_stores_concurrent_conditional_appends_have_one_winner() {
        let temp = tempfile::tempdir().unwrap();
        let seed = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&seed, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        let expected = seed.session_revision("session-a").await.unwrap();
        let left = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let right = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let barrier = Arc::new(tokio::sync::Barrier::new(3));
        let left_barrier = Arc::clone(&barrier);
        let left_expected = expected.clone();
        let left = tokio::spawn(async move {
            left_barrier.wait().await;
            left.append_entries_if_revision(
                "session-a",
                &left_expected,
                &[SessionAppendItem::Message(Message::assistant("left"))],
            )
            .await
            .unwrap()
        });
        let right_barrier = Arc::clone(&barrier);
        let right = tokio::spawn(async move {
            right_barrier.wait().await;
            right
                .append_entries_if_revision(
                    "session-a",
                    &expected,
                    &[SessionAppendItem::Message(Message::assistant("right"))],
                )
                .await
                .unwrap()
        });

        barrier.wait().await;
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
        let verifier = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        assert_eq!(
            verifier
                .load_transcript("session-a")
                .await
                .unwrap()
                .entries
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn independent_stores_append_and_conditional_append_are_linearizable() {
        let temp = tempfile::tempdir().unwrap();
        let seed = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&seed, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        let expected = seed.session_revision("session-a").await.unwrap();
        let normal_store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let conditional_store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let barrier = Arc::new(tokio::sync::Barrier::new(3));
        let normal_barrier = Arc::clone(&barrier);
        let normal = tokio::spawn(async move {
            normal_barrier.wait().await;
            normal_store
                .append_entries(
                    "session-a",
                    SessionAppendParent::Active,
                    &[SessionAppendItem::Message(Message::assistant("normal"))],
                )
                .await
                .unwrap()
        });
        let conditional_barrier = Arc::clone(&barrier);
        let conditional = tokio::spawn(async move {
            conditional_barrier.wait().await;
            conditional_store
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

        barrier.wait().await;
        normal.await.unwrap();
        let conditional = conditional.await.unwrap();
        let verifier = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let transcript = verifier.load_transcript("session-a").await.unwrap();
        let expected_len = if matches!(conditional, SessionRevisionAppendOutcome::Appended(_)) {
            3
        } else {
            2
        };
        assert_eq!(transcript.entries.len(), expected_len);
        transcript
            .active_path_entries(&SessionLeafTarget::Default)
            .expect("serialized appends must retain one valid active chain");
    }

    #[tokio::test]
    async fn independent_stores_leaf_move_and_conditional_append_are_linearizable() {
        let temp = tempfile::tempdir().unwrap();
        let seed = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&seed, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        let expected = seed.session_revision("session-a").await.unwrap();
        let append_store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let move_store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let barrier = Arc::new(tokio::sync::Barrier::new(3));
        let append_barrier = Arc::clone(&barrier);
        let append = tokio::spawn(async move {
            append_barrier.wait().await;
            append_store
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
        let move_barrier = Arc::clone(&barrier);
        let move_leaf = tokio::spawn(async move {
            move_barrier.wait().await;
            move_store
                .set_active_leaf_target("session-a", SessionLeafTarget::Root)
                .await
                .unwrap();
        });

        barrier.wait().await;
        let outcome = append.await.unwrap();
        move_leaf.await.unwrap();
        let verifier = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let transcript = verifier.load_transcript("session-a").await.unwrap();
        let branch_entries = transcript
            .entries
            .iter()
            .filter(|entry| entry.is_branch_entry())
            .count();
        let expected_count = if matches!(outcome, SessionRevisionAppendOutcome::Appended(_)) {
            2
        } else {
            1
        };
        assert_eq!(branch_entries, expected_count);
        assert_eq!(
            verifier
                .session_revision("session-a")
                .await
                .unwrap()
                .active_leaf,
            SessionRevisionLeaf::Root
        );
    }

    #[tokio::test]
    async fn cached_and_cold_stores_observe_the_same_durable_revision() {
        let temp = tempfile::tempdir().unwrap();
        let cached = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&cached, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        cached
            .tree_snapshot("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();
        assert!(cached.cached.lock().contains_key("session-a"));

        let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        writer
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant("external"))],
            )
            .await
            .unwrap();
        let cached_revision = cached.session_revision("session-a").await.unwrap();
        let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let cold_revision = cold.session_revision("session-a").await.unwrap();

        assert_eq!(cached_revision, cold_revision);
        assert_eq!(cached_revision.generation, 2);
        assert_eq!(
            cached
                .cached
                .lock()
                .get("session-a")
                .map(|session| session.generation),
            Some(2)
        );
    }

    #[tokio::test]
    async fn cached_live_reads_refresh_after_independent_appends_and_leaf_moves() {
        let temp = tempfile::tempdir().unwrap();
        let cached = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&cached, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        cached
            .tree_snapshot("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();

        let external = writer
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant("external"))],
            )
            .await
            .unwrap()
            .entry_ids
            .into_iter()
            .next()
            .unwrap();
        let transcript = cached.load_transcript("session-a").await.unwrap();
        assert_eq!(transcript.entries.len(), 2);

        writer
            .set_active_leaf_target("session-a", SessionLeafTarget::Root)
            .await
            .unwrap();
        assert_eq!(
            cached.active_leaf_target("session-a").await.unwrap(),
            SessionLeafTarget::Root
        );

        let external_target = SessionLeafTarget::Entry(external.clone());
        writer
            .set_active_leaf_target("session-a", external_target.clone())
            .await
            .unwrap();
        let tree = cached
            .tree_snapshot("session-a", external_target)
            .await
            .unwrap();
        assert_eq!(tree.generation, 4);
        assert_eq!(tree.active_leaf, SessionLeafTarget::Entry(external));

        writer
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant("tail"))],
            )
            .await
            .unwrap();
        let projection = cached
            .project_session("session-a", SessionLeafTarget::Default)
            .await
            .unwrap();
        assert_eq!(projection.generation, 5);
        assert_eq!(
            projection
                .model_messages
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["root", "external", "tail"]
        );

        writer
            .set_active_leaf_target("session-a", SessionLeafTarget::Root)
            .await
            .unwrap();
        assert!(
            cached
                .load_active_path("session-a")
                .await
                .unwrap()
                .is_empty()
        );

        writer
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("new root"))],
            )
            .await
            .unwrap();
        let revision = cached.session_revision("session-a").await.unwrap();
        assert_eq!(revision.generation, 7);
        assert!(matches!(
            revision.active_leaf,
            SessionRevisionLeaf::Entry { .. }
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cached_reads_never_observe_partial_concurrent_appends() {
        const APPENDS: usize = 64;

        let temp = tempfile::tempdir().unwrap();
        let cached = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&cached, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        cached.load_transcript("session-a").await.unwrap();

        let write_task = tokio::spawn(async move {
            for index in 0..APPENDS {
                writer
                    .append_entries(
                        "session-a",
                        SessionAppendParent::Active,
                        &[SessionAppendItem::Message(Message::assistant(format!(
                            "message-{index}"
                        )))],
                    )
                    .await
                    .unwrap();
                tokio::task::yield_now().await;
            }
        });
        let read_store = cached.clone();
        let read_task = tokio::spawn(async move {
            for _ in 0..APPENDS {
                let transcript = read_store.load_transcript("session-a").await.unwrap();
                transcript
                    .active_path_entries(&SessionLeafTarget::Default)
                    .unwrap();
                read_store
                    .tree_snapshot("session-a", SessionLeafTarget::Default)
                    .await
                    .unwrap();
                read_store
                    .project_session("session-a", SessionLeafTarget::Default)
                    .await
                    .unwrap();
                tokio::task::yield_now().await;
            }
        });

        write_task.await.unwrap();
        read_task.await.unwrap();
        assert_eq!(
            cached
                .load_transcript("session-a")
                .await
                .unwrap()
                .entries
                .len(),
            APPENDS + 1
        );
        assert_eq!(
            cached
                .session_revision("session-a")
                .await
                .unwrap()
                .generation,
            u64::try_from(APPENDS + 1).unwrap()
        );
    }

    #[tokio::test]
    async fn session_write_lock_releases_and_recovers_across_stores() {
        let temp = tempfile::tempdir().unwrap();
        let holder = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let waiter = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let guard = holder.lock_session_write("session-a").await.unwrap();
        let append = tokio::spawn(async move {
            waiter
                .append_entries(
                    "session-a",
                    SessionAppendParent::Active,
                    &[SessionAppendItem::Message(Message::user("after release"))],
                )
                .await
        });

        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(!append.is_finished());
        drop(guard);
        tokio::time::timeout(std::time::Duration::from_secs(2), append)
            .await
            .expect("released advisory lock should unblock another store")
            .unwrap()
            .unwrap();

        assert!(
            holder
                .session_write_lock_path("session-a")
                .unwrap()
                .exists()
        );
        assert_eq!(
            JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
                .load_transcript("session-a")
                .await
                .unwrap()
                .entries
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn conditional_append_validation_leaves_jsonl_unchanged() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&memory, "session-a", Message::user("root"), None)
            .await
            .unwrap();
        let revision = memory.session_revision("session-a").await.unwrap();
        let before = tokio::fs::read(memory.session_path("session-a"))
            .await
            .unwrap();
        let error = memory
            .append_entries_if_revision(
                "session-a",
                &revision,
                &[
                    SessionAppendItem::Message(Message::assistant("must not persist")),
                    SessionAppendItem::CompressionIntent(crate::SessionCompressionIntent::failed(
                        "terminal-first",
                        "failed",
                    )),
                ],
            )
            .await
            .expect_err("invalid lifecycle must reject the whole batch");
        assert_eq!(error.appended_entries, 0);
        assert_eq!(
            tokio::fs::read(memory.session_path("session-a"))
                .await
                .unwrap(),
            before
        );
        assert_eq!(
            memory.session_revision("session-a").await.unwrap(),
            revision
        );
    }

    #[tokio::test]
    async fn terminalize_compression_intent_is_cross_process_idempotent() {
        let temp = tempfile::tempdir().unwrap();
        let first = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let second = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        write_test_message_entry(&first, "intent-race", Message::user("root"), None)
            .await
            .unwrap();
        let source = first.session_revision("intent-race").await.unwrap();
        first
            .append_entries_if_revision(
                "intent-race",
                &source,
                &[SessionAppendItem::CompressionIntent(
                    SessionCompressionIntent::queued(
                        "intent-a",
                        source.clone(),
                        source.active_leaf.clone(),
                    ),
                )],
            )
            .await
            .unwrap();
        let terminal = SessionCompressionIntent::failed("intent-a", "forced failure");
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
                        CompressionIntentStatus::Failed
                    )
                ))
                .count(),
            1
        );
        let transcript = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
            .load_transcript("intent-race")
            .await
            .unwrap();
        assert_eq!(
            transcript
                .entries
                .iter()
                .filter_map(SessionEntry::compression_intent)
                .filter(|intent| intent.intent_id == "intent-a" && intent.status.is_terminal())
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn dot_header_transcript_is_neither_listed_nor_resumable() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        memory
            .append_entries(
                "valid",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("malicious"))],
            )
            .await
            .unwrap();
        let valid_path = memory.session_path("valid");
        let malicious_path = temp.path().join("..jsonl");
        let content = tokio::fs::read_to_string(&valid_path)
            .await
            .unwrap()
            .replace("\"id\":\"valid\"", "\"id\":\".\"");
        tokio::fs::write(&malicious_path, content).await.unwrap();
        tokio::fs::remove_file(valid_path).await.unwrap();

        let listing = memory.sessions().await.unwrap();
        assert!(listing.sessions.is_empty());
        assert!(listing.diagnostics.is_empty());
        let error = memory
            .load_transcript(".")
            .await
            .expect_err("dot session id must be rejected before path access");
        assert!(error.to_string().contains("Invalid session id"));
        assert!(malicious_path.is_file());
    }

    #[tokio::test]
    async fn hard_linked_jsonl_and_lock_targets_are_never_used_or_mutated() {
        let root = tempfile::tempdir().unwrap();
        let external = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(root.path(), "/workspace/app");
        memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("initial"))],
            )
            .await
            .unwrap();
        let external_jsonl = external.path().join("external.jsonl");
        std::fs::hard_link(memory.session_path("session-a"), &external_jsonl).unwrap();
        let original_jsonl = std::fs::read(&external_jsonl).unwrap();

        let jsonl_error = memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("do not append"))],
            )
            .await
            .expect_err("multiply-linked JSONL must be rejected");
        assert!(
            jsonl_error
                .source
                .to_string()
                .contains("multiple hard links")
        );
        assert_eq!(std::fs::read(&external_jsonl).unwrap(), original_jsonl);

        let external_lock = external.path().join("external.lock");
        std::fs::write(&external_lock, b"external-lock").unwrap();
        std::fs::hard_link(
            &external_lock,
            memory.session_write_lock_path("session-b").unwrap(),
        )
        .unwrap();
        let lock_error = memory
            .append_entries(
                "session-b",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("do not lock"))],
            )
            .await
            .expect_err("multiply-linked lock must be rejected");
        assert!(
            lock_error
                .source
                .to_string()
                .contains("multiple hard links")
        );
        assert_eq!(std::fs::read(&external_lock).unwrap(), b"external-lock");
        assert!(!memory.session_path("session-b").exists());
    }
}
