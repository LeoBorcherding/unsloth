//! cersei-memory: Memory trait and backends for the Cersei SDK.
//!
//! Memory provides session persistence and retrieval, enabling resumable
//! conversations and long-term knowledge storage.
//!
//! ## Modules
//! - `memdir` — Flat file memory scanning
//! - `legacy_instructions` — Hierarchical GUIDES.md loading
//! - `session_storage` — JSONL transcript persistence

pub mod legacy_instructions;
#[cfg(feature = "embed")]
pub mod embedding_memory;
pub mod graph;
pub mod graph_migrate;
pub mod manager;
pub mod memdir;
pub mod session_storage;

use async_trait::async_trait;
use cersei_types::*;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::AsyncWriteExt;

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

    fn session_path(&self, session_id: &str) -> PathBuf {
        self.dir.join(format!("{}.jsonl", session_id))
    }

    async fn load_tree(&self, session_id: &str) -> Result<LoadedTree> {
        let path = self.session_path(session_id);
        if !tokio::fs::try_exists(&path).await? {
            return Ok(LoadedTree::default());
        }

        let content = tokio::fs::read_to_string(&path).await?;
        parse_tree(&content)
    }

    async fn append_entry<T>(&self, session_id: &str, entry: &T) -> Result<()>
    where
        T: Serialize,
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

    async fn ensure_header(&self, session_id: &str, loaded: &LoadedTree) -> Result<()> {
        if loaded.header.is_some() {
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
}

#[async_trait]
impl Memory for JsonlMemory {
    async fn store(&self, session_id: &str, messages: &[Message]) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }

        let loaded = self.load_tree(session_id).await?;
        self.ensure_header(session_id, &loaded).await?;

        let persisted = self.persisted.lock().get(session_id).cloned();
        let (common_len, mut parent_id) = persisted
            .filter(|state| {
                state.message_count <= messages.len()
                    && state.message_count <= loaded.active_path.len()
                    && state.leaf_id == loaded.active_path.last().map(|entry| entry.id.clone())
            })
            .map(|state| (state.message_count, state.leaf_id))
            .unwrap_or_else(|| {
                let common_len = common_prefix_len(&loaded.active_path, messages);
                let parent_id = if common_len == 0 {
                    None
                } else {
                    loaded
                        .active_path
                        .get(common_len - 1)
                        .map(|entry| entry.id.clone())
                };
                (common_len, parent_id)
            });

        if common_len == messages.len() {
            return Ok(());
        }

        for message in &messages[common_len..] {
            let id = message
                .id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            let mut stored_message = message.clone();
            stored_message.id = Some(id.clone());
            let entry = MessageEntry {
                entry_type: "message".to_string(),
                id: id.clone(),
                parent_id: parent_id.clone(),
                timestamp: timestamp(),
                message: stored_message,
            };
            self.append_entry(session_id, &entry).await?;
            parent_id = Some(id);
        }

        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                message_count: messages.len(),
                leaf_id: parent_id,
            },
        );

        Ok(())
    }

    async fn load(&self, session_id: &str) -> Result<Vec<Message>> {
        let loaded = self.load_tree(session_id).await?;
        self.persisted.lock().insert(
            session_id.to_string(),
            PersistedSession {
                message_count: loaded.active_path.len(),
                leaf_id: loaded.active_path.last().map(|entry| entry.id.clone()),
            },
        );
        Ok(loaded
            .active_path
            .into_iter()
            .map(|entry| {
                let mut message = entry.message;
                message.id.get_or_insert(entry.id);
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
                let created_at = metadata
                    .created()
                    .ok()
                    .and_then(|t| {
                        let dur = t.duration_since(std::time::UNIX_EPOCH).ok()?;
                        chrono::DateTime::from_timestamp(dur.as_secs() as i64, 0)
                    })
                    .unwrap_or_else(chrono::Utc::now);
                let content = tokio::fs::read_to_string(&path).await.unwrap_or_default();
                let loaded = parse_tree(&content).unwrap_or_default();
                let created_at = loaded
                    .header
                    .as_ref()
                    .and_then(|header| parse_timestamp(&header.timestamp))
                    .unwrap_or(created_at);
                sessions.push(SessionInfo {
                    id,
                    created_at,
                    message_count: loaded.messages.len(),
                    model: None,
                });
            }
        }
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

#[derive(Debug, Clone, Default)]
struct LoadedTree {
    header: Option<SessionHeader>,
    messages: Vec<MessageEntry>,
    active_path: Vec<MessageEntry>,
}

#[derive(Debug, Clone, Default)]
struct PersistedSession {
    message_count: usize,
    leaf_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionHeader {
    #[serde(rename = "type")]
    entry_type: String,
    version: u8,
    id: String,
    timestamp: String,
    cwd: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MessageEntry {
    #[serde(rename = "type")]
    entry_type: String,
    id: String,
    #[serde(rename = "parentId")]
    parent_id: Option<String>,
    timestamp: String,
    message: Message,
}

fn parse_tree(content: &str) -> Result<LoadedTree> {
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

    let active_path = active_path(&messages);
    Ok(LoadedTree {
        header,
        messages,
        active_path,
    })
}

fn active_path(messages: &[MessageEntry]) -> Vec<MessageEntry> {
    let Some(leaf) = messages.last() else {
        return Vec::new();
    };

    let by_id: HashMap<&str, &MessageEntry> = messages
        .iter()
        .map(|entry| (entry.id.as_str(), entry))
        .collect();
    let mut seen = HashSet::new();
    let mut path = Vec::new();
    let mut current = Some(leaf);

    while let Some(entry) = current {
        if !seen.insert(entry.id.as_str()) {
            break;
        }

        path.push(entry.clone());
        current = entry
            .parent_id
            .as_deref()
            .and_then(|parent_id| by_id.get(parent_id).copied());
    }

    path.reverse();
    path
}

fn common_prefix_len(existing: &[MessageEntry], messages: &[Message]) -> usize {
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

fn timestamp() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn parse_timestamp(timestamp: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    chrono::DateTime::parse_from_rfc3339(timestamp)
        .ok()
        .map(|value| value.with_timezone(&chrono::Utc))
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
                created_at: chrono::Utc::now(),
                message_count: msgs.len(),
                model: None,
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
    async fn load_returns_latest_leaf_path() {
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
        assert_eq!(messages[0].id.as_deref(), Some("root"));
        assert_eq!(messages[1].id.as_deref(), Some("new-leaf"));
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
        assert_eq!(sessions[0].message_count, 2);
    }
}
