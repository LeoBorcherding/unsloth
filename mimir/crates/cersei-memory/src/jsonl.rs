//! JSONL memory backend.

use crate::session_tree::{
    ProjectedMessage, SessionCompaction, SessionEntry, SessionHeader, SessionTranscript,
    TREE_SESSION_VERSION, parse_tree,
};
use crate::{Memory, is_valid_session_id};
use async_trait::async_trait;
use cersei_types::{CerseiError, MemoryEntry, Message, Result, Role, SessionInfo};
use parking_lot::Mutex;
use serde::Serialize;
use std::collections::HashMap;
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
        Ok(AppendState {
            header_present: transcript.header.is_some(),
            entry_count: transcript.entries.len(),
            leaf_id: transcript.default_leaf_id(),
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
        let active_leaf_id = self
            .persisted
            .lock()
            .get(session_id)
            .and_then(|session| session.active_leaf_id.clone())
            .or_else(|| loaded.default_leaf_id());
        let path = loaded.active_path_entries(active_leaf_id.as_deref())?;
        let messages = loaded.active_model_messages(active_leaf_id.as_deref())?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf_id: path.last().map(|entry| entry.id().to_string()),
            },
        );
        Ok(messages)
    }

    /// Returns the active leaf for a session, defaulting to the latest entry.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or parsed.
    pub async fn active_leaf(&self, session_id: &str) -> Result<Option<String>> {
        if let Some(leaf_id) = self
            .persisted
            .lock()
            .get(session_id)
            .and_then(|session| session.active_leaf_id.clone())
        {
            return Ok(Some(leaf_id));
        }

        Ok(self.load_tree(session_id).await?.default_leaf_id())
    }

    /// Sets the in-memory active leaf for future active-path loads/stores.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or `leaf_id` is invalid.
    pub async fn set_active_leaf(&self, session_id: &str, leaf_id: Option<&str>) -> Result<()> {
        let loaded = self.load_tree(session_id).await?;
        let active_path = loaded.active_path_entries(leaf_id)?;
        let active_leaf_id = active_path.last().map(|entry| entry.id().to_string());
        self.persisted
            .lock()
            .insert(session_id.to_string(), PersistedSession { active_leaf_id });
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
        leaf_id: Option<&str>,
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
        let active_path = loaded.active_path_entries(leaf_id)?;
        let active_leaf_id = active_path.last().map(|entry| entry.id().to_string());
        self.ensure_header(target_session_id, false).await?;

        for entry in &active_path {
            let entry = (*entry).clone();
            self.append_entry(target_session_id, &entry).await?;
        }

        self.persisted.lock().insert(
            target_session_id.to_string(),
            PersistedSession { active_leaf_id },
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

        let parent_id = parent_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(ToString::to_string)
            .or_else(|| {
                self.persisted
                    .lock()
                    .get(session_id)
                    .and_then(|session| session.active_leaf_id.clone())
            })
            .or(state.leaf_id);
        if let Some(parent) = parent_id.as_deref() {
            self.load_tree(session_id)
                .await?
                .active_path_entries(Some(parent))?;
        }
        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_message(session_id, message, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf_id: Some(id.clone()),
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
        let parent_id = parent_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(ToString::to_string)
            .or_else(|| {
                self.persisted
                    .lock()
                    .get(session_id)
                    .and_then(|session| session.active_leaf_id.clone())
            })
            .or(state.leaf_id);

        let loaded = self.load_tree(session_id).await?;
        loaded
            .validate_compaction_boundary(parent_id.as_deref(), &compaction.first_kept_entry_id)?;

        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_compaction(session_id, compaction, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                active_leaf_id: Some(id.clone()),
            },
        );

        Ok(id)
    }
}

#[async_trait]
impl Memory for JsonlMemory {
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
                .and_then(|session| session.active_leaf_id)
                .or_else(|| loaded.default_leaf_id());
            loaded.active_path_entries(active_leaf_id.as_deref())?;
            let existing_messages = loaded.active_projection(active_leaf_id.as_deref())?;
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
                    active_leaf_id: parent_id,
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
                active_leaf_id: parent_id.filter(|id| !id.trim().is_empty()),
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
    active_leaf_id: Option<String>,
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
    let transcript = parse_tree(&content)?;
    validate_header_session_id(&transcript, &id)?;
    let active_path = transcript.active_path_entries(None)?;
    let projected = transcript.active_model_messages(None)?;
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
            .set_active_leaf("session-a", Some("old-leaf"))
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
        let old_leaf = memory
            .append_message("source", Message::assistant("old"), Some(&root))
            .await
            .unwrap();
        let _new_leaf = memory
            .append_message("source", Message::assistant("new"), Some(&root))
            .await
            .unwrap();

        memory
            .create_branched_session("source", "target", Some(&old_leaf))
            .await
            .unwrap();

        let messages = memory.load("target").await.unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].display_text(), "root");
        assert_eq!(messages[1].display_text(), "old");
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
                    first_kept_entry_id: kept.clone(),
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
            .create_branched_session("source", "target", Some(&compaction))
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
        assert!(stored.contains(&format!("\"firstKeptEntryId\":\"{kept}\"")));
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
            .create_branched_session("source", "target", None)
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
            .create_branched_session("missing", "target", None)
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
            .set_active_leaf("session-a", Some("missing-leaf"))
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
            .set_active_leaf("session-a", Some("a"))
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
            .set_active_leaf("session-a", Some(&old_leaf))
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
                    first_kept_entry_id: kept.clone(),
                    tokens_before: 123,
                    details: Some(SessionCompactionDetails {
                        strategy: Some(cersei_types::ContextCompactionStrategy::LlmSummary),
                        file_ledger: Some("- Read: crates/lib.rs:1-5".to_string()),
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
        assert_eq!(
            persisted
                .details
                .and_then(|details| details.file_ledger.as_deref()),
            Some("- Read: crates/lib.rs:1-5")
        );
        let stored = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        assert_eq!(stored.matches("\"type\":\"message\"").count(), 3);
        assert_eq!(stored.matches("\"type\":\"compaction\"").count(), 1);
        assert!(stored.contains(&format!("\"firstKeptEntryId\":\"{kept}\"")));
        assert!(stored.contains("\"fileLedger\":\"- Read: crates/lib.rs:1-5\""));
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
                    first_kept_entry_id: kept,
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
    async fn repeated_compaction_keeps_projected_suffix_without_previous_summary() {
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
                    summary: "first summary".to_string(),
                    first_kept_entry_id: kept.clone(),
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
        memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "second summary".to_string(),
                    first_kept_entry_id: kept,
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
            ["second summary", "kept answer", "next request"]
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
        let kept = memory
            .append_message("session-a", Message::assistant("kept answer"), None)
            .await
            .unwrap();
        memory
            .append_message("session-a", Message::user("later kept"), None)
            .await
            .unwrap();
        memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "summary".to_string(),
                    first_kept_entry_id: kept,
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
    async fn malformed_first_kept_entry_returns_error() {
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
                "firstKeptEntryId": "missing",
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
        let error = memory
            .load("session-a")
            .await
            .expect_err("malformed compaction boundary should be rejected");

        assert!(error.to_string().contains("firstKeptEntryId"));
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
            .create_branched_session("source", "target", None)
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
            "firstKeptEntryId",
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
            .create_branched_session("source", "target", None)
            .await
            .expect_err("branching should reject malformed source JSONL");

        assert!(error.to_string().contains("firstKeptEntryId"));
        assert_eq!(tokio::fs::read_to_string(path).await.unwrap(), raw);
        assert!(!temp.path().join("target.jsonl").exists());
    }

    #[tokio::test]
    async fn append_compaction_rejects_first_kept_outside_active_branch() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let root = memory
            .append_message("session-a", Message::user("root"), None)
            .await
            .unwrap();
        let old_leaf = memory
            .append_message("session-a", Message::assistant("old"), Some(&root))
            .await
            .unwrap();
        let new_leaf = memory
            .append_message("session-a", Message::assistant("new"), Some(&root))
            .await
            .unwrap();
        memory
            .set_active_leaf("session-a", Some(&new_leaf))
            .await
            .unwrap();

        let error = memory
            .append_compaction(
                "session-a",
                SessionCompaction {
                    summary: "summary".to_string(),
                    first_kept_entry_id: old_leaf,
                    tokens_before: 10,
                    details: None,
                },
                None,
            )
            .await
            .expect_err("firstKeptEntryId outside active branch should be rejected");

        assert!(error.to_string().contains("firstKeptEntryId"));
    }

    #[tokio::test]
    async fn append_compaction_rejects_first_kept_outside_active_projection() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        let old = memory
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
                    summary: "first summary".to_string(),
                    first_kept_entry_id: kept,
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
                    first_kept_entry_id: old,
                    tokens_before: 80,
                    details: None,
                },
                None,
            )
            .await
            .expect_err("firstKeptEntryId outside active projection should be rejected");

        assert!(error.to_string().contains("active projection"));

        let stored = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        assert_eq!(stored.matches("\"type\":\"compaction\"").count(), 1);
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
