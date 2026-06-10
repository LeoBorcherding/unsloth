//! JSONL memory backend.

use crate::session_tree::{
    SessionHeader, SessionMessageEntry, SessionTranscript, TREE_SESSION_VERSION, parse_tree,
};
use crate::{Memory, is_valid_session_id};
use async_trait::async_trait;
use cersei_types::{CerseiError, MemoryEntry, Message, Result, Role, SessionInfo};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// File-based memory backend using tree-shaped JSONL.
///
/// Each session is stored as a `.jsonl` file with a session header followed by
/// append-only message entries linked through `parentId`.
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
        transcript.path = Some(path);
        Ok(transcript)
    }

    async fn load_append_state(&self, session_id: &str) -> Result<AppendState> {
        let path = self.checked_session_path(session_id)?;
        if !tokio::fs::try_exists(&path).await? {
            return Ok(AppendState::default());
        }

        let file = tokio::fs::File::open(path).await?;
        let mut lines = BufReader::new(file).lines();
        let mut state = AppendState::default();

        while let Some(line) = lines.next_line().await? {
            if line.trim().is_empty() {
                continue;
            }

            let value: serde_json::Value = serde_json::from_str(&line)?;
            match value.get("type").and_then(serde_json::Value::as_str) {
                Some("session") => {
                    state.header_present = true;
                }
                Some("message") => {
                    let entry: MessageEntryMeta = serde_json::from_value(value)?;
                    state.message_count = state.message_count.saturating_add(1);
                    state.leaf_id = non_empty_id(entry.id);
                }
                _ => {}
            }
        }

        Ok(state)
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
        let messages = path
            .iter()
            .map(|entry| entry.message.clone())
            .collect::<Vec<_>>();
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                file_message_count: loaded.messages.len(),
                active_path_len: messages.len(),
                active_leaf_id: path.last().map(|entry| entry.id.clone()),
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
        let active_leaf_id = active_path.last().map(|entry| entry.id.clone());
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                file_message_count: loaded.messages.len(),
                active_path_len: active_path.len(),
                active_leaf_id,
            },
        );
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
        let active_path_len = active_path.len();
        self.ensure_header(target_session_id, false).await?;

        let mut parent_id = None;
        for entry in active_path {
            parent_id = Some(
                self.append_stored_message(target_session_id, entry.message.clone(), parent_id)
                    .await?,
            );
        }

        self.persisted.lock().insert(
            target_session_id.to_string(),
            PersistedSession {
                file_message_count: active_path_len,
                active_path_len,
                active_leaf_id: parent_id,
            },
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
        let entry = SessionMessageEntry {
            entry_type: "message".to_string(),
            id: id.clone(),
            parent_id,
            timestamp: timestamp(),
            message,
        };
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
        let active_path_len = match parent_id.as_deref() {
            Some(parent) => self
                .load_tree(session_id)
                .await?
                .active_path_entries(Some(parent))?
                .len()
                .saturating_add(1),
            None => 1,
        };
        self.ensure_header(session_id, state.header_present).await?;
        let id = self
            .append_stored_message(session_id, message, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                file_message_count: state.message_count.saturating_add(1),
                active_path_len,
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
            return Ok(());
        }

        let state = self.load_append_state(session_id).await?;
        let persisted = self.persisted.lock().get(session_id).cloned();
        let cached_append = persisted.clone().filter(|persisted| {
            persisted.file_message_count == state.message_count
                && persisted.active_path_len <= messages.len()
                && persisted.active_leaf_id.is_some()
        });
        let (common_len, mut parent_id) = if let Some(persisted) = cached_append {
            self.ensure_header(session_id, state.header_present).await?;
            (persisted.active_path_len, persisted.active_leaf_id)
        } else if state.message_count == 0 {
            self.ensure_header(session_id, state.header_present).await?;
            (0, None)
        } else {
            let loaded = self.load_tree(session_id).await?;
            self.ensure_header(session_id, loaded.header.is_some())
                .await?;
            let active_leaf_id = persisted
                .and_then(|session| session.active_leaf_id)
                .or_else(|| loaded.default_leaf_id());
            let existing_messages = loaded.active_path_entries(active_leaf_id.as_deref())?;
            let common_len = common_prefix_len(&existing_messages, messages);
            let parent_id = if common_len == 0 {
                None
            } else {
                existing_messages
                    .get(common_len - 1)
                    .map(|entry| entry.id.clone())
            };
            (common_len, parent_id)
        };

        if common_len == messages.len() {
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
                file_message_count: state
                    .message_count
                    .saturating_add(messages.len().saturating_sub(common_len)),
                active_path_len: messages.len(),
                active_leaf_id: parent_id.filter(|id| !id.trim().is_empty()),
            },
        );

        Ok(())
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        self.load_active_path(session_id).await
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
    file_message_count: usize,
    active_path_len: usize,
    active_leaf_id: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct AppendState {
    header_present: bool,
    message_count: usize,
    leaf_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct MessageEntryMeta {
    id: String,
}

fn common_prefix_len(existing: &[&SessionMessageEntry], messages: &[Message]) -> usize {
    existing
        .iter()
        .zip(messages.iter())
        .take_while(|(entry, message)| messages_match(&entry.message, message))
        .count()
}

fn messages_match(left: &Message, right: &Message) -> bool {
    left == right
}

fn non_empty_id(id: String) -> Option<String> {
    (!id.trim().is_empty()).then_some(id)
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
    fallback_created_at: Option<chrono::DateTime<chrono::Utc>>,
    fallback_updated_at: Option<chrono::DateTime<chrono::Utc>>,
) -> Result<SessionInfo> {
    let file = tokio::fs::File::open(path).await?;
    let mut lines = BufReader::new(file).lines();
    let mut header: Option<SessionHeader> = None;
    let mut title = None;
    let mut latest_message_at: Option<chrono::DateTime<chrono::Utc>> = None;
    let mut message_count = 0;
    let mut model = None;

    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("session") => {
                if let Ok(parsed) = serde_json::from_value(value) {
                    header = Some(parsed);
                }
            }
            Some("message") => {
                let Ok(entry) = serde_json::from_value::<SessionMessageEntry>(value) else {
                    continue;
                };
                message_count += 1;
                if title.is_none() {
                    title = title_from_message(&entry.message);
                }
                if let Some(timestamp) = parse_timestamp(&entry.timestamp) {
                    latest_message_at = Some(match latest_message_at {
                        Some(latest) => latest.max(timestamp),
                        None => timestamp,
                    });
                }
                if let Some(metadata) = entry.message.metadata() {
                    if let Some(message_model) = metadata.model.clone() {
                        model = Some(message_model);
                    }
                }
            }
            _ => {}
        }
    }

    let header_created_at = header
        .as_ref()
        .and_then(|header| parse_timestamp(&header.timestamp));
    let created_at = header_created_at
        .or(fallback_created_at)
        .unwrap_or_else(chrono::Utc::now);
    let updated_at = latest_message_at
        .or(header_created_at)
        .or(fallback_updated_at)
        .unwrap_or(created_at);
    let title = title.unwrap_or_else(|| "Untitled session".to_string());
    let cwd = header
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
        message_count,
        model,
    })
}

fn title_from_message(message: &Message) -> Option<String> {
    if message.role() != Role::User {
        return None;
    }

    let title = message.get_all_text();
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    (!title.is_empty()).then_some(title)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{new_session_id, sanitize_session_cwd};
    use serde_json::json;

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
    async fn store_uses_cached_leaf_after_in_memory_context_changes() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");

        memory
            .store(
                "session-a",
                &[Message::user("hello"), Message::assistant("hi")],
            )
            .await
            .unwrap();
        memory
            .store(
                "session-a",
                &[
                    Message::user("hello after local truncation"),
                    Message::assistant("hi"),
                    Message::user("next"),
                ],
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

        assert_eq!(lines.len(), 4);
        assert_eq!(lines[3]["message"]["content"], "next");
        assert_eq!(lines[3]["parentId"], lines[2]["id"]);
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
        assert_eq!(messages[0].get_all_text(), "root");
        assert_eq!(messages[1].get_all_text(), "new");
        let transcript = memory.load_transcript("session-a").await.unwrap();
        assert_eq!(transcript.messages[0].id, "root");
        assert_eq!(transcript.messages[1].id, "old-leaf");
        assert_eq!(transcript.messages[2].id, "new-leaf");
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
        assert_eq!(messages[0].get_all_text(), "root");
        assert_eq!(messages[1].get_all_text(), "old");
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
        assert_eq!(messages[0].get_all_text(), "root");
        assert_eq!(messages[1].get_all_text(), "old");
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
        assert_eq!(messages[0].get_all_text(), "existing");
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

        assert!(error.to_string().contains("parent cycle"));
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
        assert_eq!(messages[0].get_all_text(), "new root");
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
        assert_eq!(transcript.messages.len(), 2);
        assert_eq!(
            transcript.messages[1].parent_id,
            Some(transcript.messages[0].id.clone())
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
}
