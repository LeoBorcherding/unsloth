//! cersei-memory: Memory trait and backends for the Cersei SDK.
//!
//! Memory provides session persistence and retrieval, enabling resumable
//! conversations and long-term knowledge storage.
//!
//! ## Modules
//! - `memdir` — Flat file memory scanning
//! - `instructions` — Hierarchical Mimir AGENTS.md loading

#[cfg(feature = "embed")]
pub mod embedding_memory;
pub mod graph;
pub mod graph_migrate;
pub mod instructions;
pub mod manager;
pub mod memdir;

use async_trait::async_trait;
use cersei_types::*;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// Strip YAML frontmatter from content.
pub fn strip_frontmatter(content: &str) -> String {
    if content.starts_with("---") {
        if let Some(close_pos) = content[3..].find("\n---") {
            return content[3 + close_pos + 4..]
                .trim_start_matches('\n')
                .to_string();
        }
    }
    content.to_string()
}

// ─── Memory trait ────────────────────────────────────────────────────────────

#[async_trait]
pub trait Memory: Send + Sync {
    /// Store conversation messages for a session.
    async fn store(&self, session_id: &str, messages: &[Message]) -> Result<()>;

    /// Load conversation history for a session.
    async fn load(&self, session_id: &str) -> Result<Vec<Message>>;

    /// Search memories relevant to a query (for RAG-style retrieval).
    async fn search(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>>;

    /// List available sessions.
    async fn sessions(&self) -> Result<Vec<SessionInfo>>;

    /// Delete a session.
    async fn delete(&self, session_id: &str) -> Result<()>;
}

// ─── JSONL Memory ────────────────────────────────────────────────────────────

const TREE_SESSION_VERSION: u8 = 3;

/// Creates a timestamped session identifier.
///
/// The identifier is suitable for use as a `.jsonl` file stem.
#[must_use]
pub fn new_session_id() -> String {
    format!(
        "{}_{}",
        chrono::Utc::now().format("%Y-%m-%dT%H-%M-%S-%3fZ"),
        uuid::Uuid::new_v4()
    )
}

/// Converts a working directory into a session folder name.
///
/// The returned value is wrapped with double hyphens to match agent session
/// directory conventions.
#[must_use]
pub fn sanitize_session_cwd(cwd: &Path) -> String {
    let raw = cwd.to_string_lossy();
    let body = raw
        .trim_matches(|ch| ch == '/' || ch == '\\')
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' {
                ch
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();

    if body.is_empty() {
        "--root--".to_string()
    } else {
        format!("--{body}--")
    }
}

/// Returns the root directory for Mimir agent session folders.
#[must_use]
pub fn sessions_root() -> PathBuf {
    home_dir().join(".mimir").join("agent").join("sessions")
}

/// Returns the session directory for a working directory.
#[must_use]
pub fn session_dir_for_cwd(cwd: &Path) -> PathBuf {
    sessions_root().join(sanitize_session_cwd(cwd))
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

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

    async fn load_tree(&self, session_id: &str) -> Result<SessionTranscript> {
        let path = self.session_path(session_id);
        if !tokio::fs::try_exists(&path).await? {
            return Ok(SessionTranscript::default());
        }

        let content = tokio::fs::read_to_string(&path).await?;
        let mut transcript = parse_tree(&content)?;
        transcript.path = Some(path);
        Ok(transcript)
    }

    async fn load_append_state(&self, session_id: &str) -> Result<AppendState> {
        let path = self.session_path(session_id);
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
    pub async fn load_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        self.load_tree(session_id).await
    }

    async fn append_entry<T>(&self, session_id: &str, entry: &T) -> Result<()>
    where
        T: Serialize + Sync,
    {
        tokio::fs::create_dir_all(&self.dir).await?;
        let path = self.session_path(session_id);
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
        let id = message_id(&message);
        let mut stored_message = message;
        stored_message.id = Some(id.clone());
        let entry = SessionMessageEntry {
            entry_type: "message".to_string(),
            id: id.clone(),
            parent_id,
            timestamp: timestamp(),
            message: stored_message,
        };
        self.append_entry(session_id, &entry).await?;
        Ok(id)
    }

    /// Append one message to a session transcript and return its entry id.
    pub async fn append_message(
        &self,
        session_id: &str,
        message: Message,
        parent_id: Option<&str>,
    ) -> Result<String> {
        let state = self.load_append_state(session_id).await?;
        self.ensure_header(session_id, state.header_present).await?;

        let parent_id = parent_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(ToString::to_string)
            .or(state.leaf_id);
        let id = self
            .append_stored_message(session_id, message, parent_id)
            .await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                message_count: state.message_count.saturating_add(1),
                leaf_id: Some(id.clone()),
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
        let (common_len, mut parent_id) = if let Some(persisted) = persisted.filter(|persisted| {
            persisted.message_count == state.message_count
                && persisted.message_count <= messages.len()
                && persisted.leaf_id == state.leaf_id
        }) {
            self.ensure_header(session_id, state.header_present).await?;
            (persisted.message_count, persisted.leaf_id)
        } else if state.message_count == 0 {
            self.ensure_header(session_id, state.header_present).await?;
            (0, None)
        } else {
            let loaded = self.load_tree(session_id).await?;
            self.ensure_header(session_id, loaded.header.is_some())
                .await?;
            let existing_messages = &loaded.messages;
            let common_len = common_prefix_len(existing_messages, messages);
            let parent_id = if common_len == 0 {
                None
            } else {
                existing_messages
                    .get(common_len - 1)
                    .and_then(|entry| entry_id(Some(entry)))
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
                message_count: messages.len(),
                leaf_id: parent_id.filter(|id| !id.trim().is_empty()),
            },
        );

        Ok(())
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        let loaded = self.load_tree(session_id).await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                message_count: loaded.messages.len(),
                leaf_id: entry_id(loaded.messages.last()),
            },
        );
        Ok(loaded
            .messages
            .into_iter()
            .map(|entry| {
                let mut message = entry.message;
                if !entry.id.trim().is_empty() {
                    message.id.get_or_insert(entry.id);
                }
                message
            })
            .collect())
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
        let path = self.session_path(session_id);
        if path.exists() {
            tokio::fs::remove_file(&path).await?;
        }
        Ok(())
    }
}

/// A tree-shaped session transcript.
#[derive(Debug, Clone, Default)]
pub struct SessionTranscript {
    pub header: Option<SessionHeader>,
    pub messages: Vec<SessionMessageEntry>,
    pub path: Option<PathBuf>,
}

#[derive(Debug, Clone, Default)]
struct PersistedSession {
    message_count: usize,
    leaf_id: Option<String>,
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

/// Header metadata for a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionHeader {
    #[serde(rename = "type")]
    entry_type: String,
    pub version: u8,
    pub id: String,
    pub timestamp: String,
    pub cwd: String,
}

/// A message entry in a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMessageEntry {
    #[serde(rename = "type")]
    entry_type: String,
    pub id: String,
    #[serde(rename = "parentId")]
    pub parent_id: Option<String>,
    pub timestamp: String,
    pub message: Message,
}

fn parse_tree(content: &str) -> Result<SessionTranscript> {
    let mut header = None;
    let mut messages = Vec::new();

    for line in content.lines().filter(|line| !line.trim().is_empty()) {
        let value: serde_json::Value = serde_json::from_str(line)?;
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("session") => {
                header = Some(serde_json::from_value(value)?);
            }
            Some("message") => {
                messages.push(serde_json::from_value(value)?);
            }
            _ => {}
        }
    }

    Ok(SessionTranscript {
        header,
        messages,
        path: None,
    })
}

fn common_prefix_len(existing: &[SessionMessageEntry], messages: &[Message]) -> usize {
    existing
        .iter()
        .zip(messages.iter())
        .take_while(|(entry, message)| messages_match(&entry.message, message))
        .count()
}

fn messages_match(left: &Message, right: &Message) -> bool {
    left.role == right.role
        && serde_json::to_value(&left.content).ok() == serde_json::to_value(&right.content).ok()
        && serde_json::to_value(&left.metadata).ok() == serde_json::to_value(&right.metadata).ok()
}

fn message_id(message: &Message) -> String {
    message
        .id
        .as_deref()
        .filter(|id| !id.trim().is_empty())
        .map_or_else(|| uuid::Uuid::new_v4().to_string(), ToString::to_string)
}

fn entry_id(entry: Option<&SessionMessageEntry>) -> Option<String> {
    entry
        .map(|entry| entry.id.as_str())
        .filter(|id| !id.trim().is_empty())
        .map(ToString::to_string)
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
                if let Some(metadata) = &entry.message.metadata {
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
    if message.role != Role::User {
        return None;
    }

    let title = message.get_all_text();
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    (!title.is_empty()).then_some(title)
}

// ─── In-Memory Store ─────────────────────────────────────────────────────────

/// In-memory store for tests and short-lived agents.
pub struct InMemory {
    store: std::sync::Arc<parking_lot::Mutex<std::collections::HashMap<String, Vec<Message>>>>,
}

impl InMemory {
    pub fn new() -> Self {
        Self {
            store: std::sync::Arc::new(parking_lot::Mutex::new(std::collections::HashMap::new())),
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
            .map(|(id, msgs)| SessionInfo {
                id: id.clone(),
                path: None,
                cwd: None,
                created_at: chrono::Utc::now(),
                updated_at: chrono::Utc::now(),
                title: msgs
                    .iter()
                    .find_map(title_from_message)
                    .unwrap_or_else(|| "Untitled session".to_string()),
                message_count: msgs.len(),
                model: msgs
                    .iter()
                    .rev()
                    .find_map(|message| message.metadata.as_ref()?.model.clone()),
            })
            .collect())
    }

    async fn delete(&self, session_id: &str) -> Result<()> {
        self.store.lock().remove(session_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sanitizes_cwd_with_wrapping_hyphens() {
        let folder = sanitize_session_cwd(Path::new("/home/alice/code/unsloth"));

        assert_eq!(folder, "--home-alice-code-unsloth--");
    }

    #[test]
    fn creates_timestamped_session_id() {
        let session_id = new_session_id();

        assert!(!session_id.ends_with(".jsonl"));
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
    async fn load_returns_full_transcript_order() {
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

        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].get_all_text(), "root");
        assert_eq!(messages[1].get_all_text(), "old");
        assert_eq!(messages[2].get_all_text(), "new");
        assert_eq!(messages[0].id.as_deref(), Some("root"));
        assert_eq!(messages[1].id.as_deref(), Some("old-leaf"));
        assert_eq!(messages[2].id.as_deref(), Some("new-leaf"));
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
    async fn store_replaces_blank_message_ids() {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlMemory::with_cwd(temp.path(), "/workspace/app");
        let mut user = Message::user("hello");
        user.id = Some(String::new());

        memory.store("session-a", &[user]).await.unwrap();

        let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
            .await
            .unwrap();
        let message = content
            .lines()
            .find(|line| line.contains("\"type\":\"message\""))
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .expect("message line should be stored");

        assert!(message["id"].as_str().is_some_and(|id| !id.is_empty()));
        assert!(message["message"]["id"]
            .as_str()
            .is_some_and(|id| !id.is_empty()));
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
