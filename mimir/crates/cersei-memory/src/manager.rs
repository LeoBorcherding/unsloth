//! Unified Memory Stack: composes all memory layers into a single API.
//!
//! Layers (in query order):
//! 1. Graph (optional) — Grafeo for relationship-aware recall
//! 2. Memdir — flat file scanning for MEMORY.md and topic files
//! 3. Mimir AGENTS.md — hierarchical instruction loading
//! 4. Session storage — JSONL transcript persistence
//!
//! The manager delegates to the appropriate layer for each operation.

use crate::graph::{GraphMemory, GraphStats};
use crate::instructions;
use crate::memdir::{self, MemoryFile, MemoryFileMeta, MemoryType};
use crate::{
    JsonlMemory, Memory, SessionBranchSummary, SessionCompaction, SessionLeafTarget,
    SessionTranscript, session_dir_for_cwd,
};
use cersei_types::{Message, Result, SessionInfo};
use std::path::{Path, PathBuf};

/// Unified memory stack composing all layers.
pub struct MemoryStack {
    /// Project root for resolving paths.
    project_root: PathBuf,
    /// Memory directory path.
    memory_dir: PathBuf,
    /// Session storage directory.
    sessions_dir: PathBuf,
    /// JSONL session transcript storage.
    session_memory: JsonlMemory,
    /// Optional graph memory layer.
    graph: Option<GraphMemory>,
    /// Whether project-owned instruction files should be loaded.
    project_instructions: bool,
}

impl MemoryStack {
    /// Create a new memory stack for a project.
    #[must_use]
    pub fn new(project_root: &Path) -> Self {
        let memory_dir = memdir::auto_memory_path(project_root);
        let sessions_dir = session_dir_for_cwd(project_root);

        Self {
            project_root: project_root.to_path_buf(),
            memory_dir,
            session_memory: JsonlMemory::with_cwd(sessions_dir.clone(), project_root),
            sessions_dir,
            graph: None,
            project_instructions: true,
        }
    }

    /// Enable graph memory at a given path.
    ///
    /// Requires the `graph` feature.
    ///
    /// # Errors
    /// Returns an error if the graph store cannot be opened.
    pub fn with_graph(mut self, path: &Path) -> Result<Self> {
        self.graph = Some(GraphMemory::open(path)?);
        Ok(self)
    }

    /// Enable in-memory graph without persistence.
    ///
    /// Requires the `graph` feature.
    ///
    /// # Errors
    /// Returns an error if the graph store cannot be initialized.
    pub fn with_graph_in_memory(mut self) -> Result<Self> {
        self.graph = Some(GraphMemory::open_in_memory()?);
        Ok(self)
    }

    /// Set a custom memory directory.
    #[must_use]
    pub fn with_memory_dir(mut self, dir: PathBuf) -> Self {
        self.memory_dir = dir;
        self
    }

    /// Set a custom sessions directory.
    #[must_use]
    pub fn with_sessions_dir(mut self, dir: PathBuf) -> Self {
        self.sessions_dir = dir;
        self.session_memory = JsonlMemory::with_cwd(self.sessions_dir.clone(), &self.project_root);
        self
    }

    /// Set whether project instruction files are loaded.
    #[must_use]
    pub fn with_project_instructions(mut self, enabled: bool) -> Self {
        self.project_instructions = enabled;
        self
    }

    // ─── Context building ────────────────────────────────────────────────

    /// Build the complete memory context for the system prompt.
    ///
    /// Includes Mimir instructions and MEMORY.md content.
    #[must_use]
    pub fn build_context(&self) -> String {
        let mut parts = Vec::new();

        let instruction_files =
            instructions::load_instruction_files(&self.project_root, self.project_instructions);
        let instruction_prompt = instructions::build_instruction_prompt(&instruction_files);
        if !instruction_prompt.is_empty() {
            parts.push(instruction_prompt);
        }

        // MEMORY.md index
        let memdir_content = memdir::build_memory_prompt_content(&self.memory_dir);
        if !memdir_content.is_empty() {
            parts.push(memdir_content);
        }

        parts.join("\n\n")
    }

    // ─── Memory operations ───────────────────────────────────────────────

    /// Scan memory directory for all memory file metadata.
    #[must_use]
    pub fn scan(&self) -> Vec<MemoryFileMeta> {
        memdir::scan_memory_dir(&self.memory_dir)
    }

    /// Load a specific memory file by path.
    #[must_use]
    pub fn load_file(&self, path: &Path) -> Option<MemoryFile> {
        memdir::load_memory_file(path)
    }

    /// Store a memory (writes to graph if available, always returns success).
    #[must_use]
    pub fn store_memory(
        &self,
        content: &str,
        mem_type: MemoryType,
        confidence: f32,
    ) -> Option<String> {
        if let Some(graph) = &self.graph {
            graph.store_memory(content, mem_type, confidence).ok()
        } else {
            None
        }
    }

    /// Recall memories matching a query.
    ///
    /// Uses graph when available, otherwise scans memdir and text matches.
    #[must_use]
    pub fn recall(&self, query: &str, limit: usize) -> Vec<String> {
        // Try graph first
        if let Some(graph) = &self.graph {
            let results = graph.recall(query, limit);
            if !results.is_empty() {
                return results;
            }
        }

        // Graph is optional; text memory remains the non-graph implementation.
        let query_lower = query.to_lowercase();
        let metas = self.scan();
        let mut results = Vec::new();

        for meta in metas.iter().take(limit * 2) {
            if let Some(file) = memdir::load_memory_file(&meta.path)
                && (file.content.to_lowercase().contains(&query_lower)
                    || meta
                        .name
                        .as_deref()
                        .unwrap_or("")
                        .to_lowercase()
                        .contains(&query_lower)
                    || meta
                        .description
                        .as_deref()
                        .unwrap_or("")
                        .to_lowercase()
                        .contains(&query_lower))
            {
                results.push(file.content);
                if results.len() >= limit {
                    break;
                }
            }
        }

        results
    }

    /// Get memories by type (graph only, returns empty without graph).
    #[must_use]
    pub fn by_type(&self, mem_type: MemoryType) -> Vec<String> {
        if let Some(graph) = &self.graph {
            graph.by_type(mem_type)
        } else {
            Vec::new()
        }
    }

    /// Get memories by topic (graph only).
    #[must_use]
    pub fn by_topic(&self, topic: &str) -> Vec<String> {
        if let Some(graph) = &self.graph {
            graph.by_topic(topic)
        } else {
            Vec::new()
        }
    }

    // ─── Session operations ──────────────────────────────────────────────

    /// Get the transcript path for a session.
    #[must_use]
    pub fn session_path(&self, session_id: &str) -> PathBuf {
        self.session_memory.session_path(session_id)
    }

    /// Write a user message to the session transcript.
    ///
    /// # Errors
    /// Returns an error if the session transcript cannot be written.
    pub async fn write_user_message(&self, session_id: &str, message: Message) -> Result<String> {
        self.session_memory
            .append_message(session_id, message, None)
            .await
    }

    /// Write an assistant message to the session transcript.
    ///
    /// # Errors
    /// Returns an error if the session transcript cannot be written.
    pub async fn write_assistant_message(
        &self,
        session_id: &str,
        message: Message,
        parent_uuid: Option<&str>,
    ) -> Result<String> {
        self.session_memory
            .append_message(session_id, message, parent_uuid)
            .await
    }

    /// Write a compaction entry to the session transcript.
    ///
    /// # Errors
    /// Returns an error if the session transcript cannot be written.
    pub async fn write_compaction(
        &self,
        session_id: &str,
        compaction: SessionCompaction,
        parent_uuid: Option<&str>,
    ) -> Result<String> {
        self.session_memory
            .append_compaction(session_id, compaction, parent_uuid)
            .await
    }

    /// Write a branch summary entry to the session transcript.
    ///
    /// # Errors
    /// Returns an error if the session transcript cannot be written.
    pub async fn write_branch_summary(
        &self,
        session_id: &str,
        summary: SessionBranchSummary,
        parent: SessionLeafTarget,
    ) -> Result<String> {
        self.session_memory
            .append_branch_summary(session_id, summary, parent)
            .await
    }

    /// Load a session's messages.
    ///
    /// # Errors
    /// Returns an error if the session transcript cannot be read.
    pub async fn load_session_messages(&self, session_id: &str) -> Result<Vec<Message>> {
        self.session_memory.load(session_id).await
    }

    /// Load a full tree-shaped session transcript.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or parsed.
    pub async fn load_session_transcript(&self, session_id: &str) -> Result<SessionTranscript> {
        self.session_memory.load_transcript(session_id).await
    }

    /// Return the active leaf for a session.
    ///
    /// # Errors
    /// Returns an error if the transcript cannot be read or parsed.
    pub async fn active_session_leaf(&self, session_id: &str) -> Result<SessionLeafTarget> {
        self.session_memory.active_leaf_target(session_id).await
    }

    /// Set the active leaf used when loading a session.
    ///
    /// # Errors
    /// Returns an error if the requested leaf does not exist.
    pub async fn set_active_session_leaf(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        self.session_memory
            .set_active_leaf_target(session_id, target)
            .await
    }

    /// Create a new session from one branch of an existing session.
    ///
    /// # Errors
    /// Returns an error if the source/leaf is missing or the target exists.
    pub async fn create_branched_session(
        &self,
        source_session_id: &str,
        target_session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()> {
        self.session_memory
            .create_branched_session(source_session_id, target_session_id, target)
            .await
    }

    /// List all session files.
    ///
    /// # Errors
    /// Returns an error if the session directory cannot be read.
    pub async fn list_sessions(&self) -> Result<Vec<SessionInfo>> {
        self.session_memory.sessions().await
    }

    // ─── Graph operations ────────────────────────────────────────────────

    /// Check if graph memory is available.
    #[must_use]
    pub fn has_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// Get graph statistics (returns default if no graph).
    #[must_use]
    pub fn graph_stats(&self) -> GraphStats {
        self.graph
            .as_ref()
            .map(GraphMemory::stats)
            .unwrap_or_default()
    }

    /// Tag a memory in the graph (no-op without graph).
    pub fn tag_memory(&self, memory_id: &str, topic: &str) {
        if let Some(graph) = &self.graph {
            let _ = graph.tag_memory(memory_id, topic);
        }
    }

    /// Link two memories in the graph (no-op without graph).
    pub fn link_memories(&self, from_id: &str, to_id: &str, relationship: &str) {
        if let Some(graph) = &self.graph {
            let _ = graph.link_memories(from_id, to_id, relationship);
        }
    }

    /// Access the memory directory path.
    #[must_use]
    pub fn memory_dir(&self) -> &Path {
        &self.memory_dir
    }

    /// Access the session storage directory path.
    #[must_use]
    pub fn sessions_dir(&self) -> &Path {
        &self.sessions_dir
    }

    /// Access the project root path.
    #[must_use]
    pub fn project_root(&self) -> &Path {
        &self.project_root
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_tree::TREE_SESSION_VERSION;

    #[test]
    fn test_manager_basic() {
        let tmp = tempfile::tempdir().unwrap();
        let manager = MemoryStack::new(tmp.path())
            .with_memory_dir(tmp.path().join("memory"))
            .with_sessions_dir(tmp.path().join("sessions"));

        assert!(!manager.has_graph());
        assert_eq!(manager.graph_stats().memory_count, 0);
    }

    #[test]
    fn test_manager_context_with_mimir_agents_md() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("AGENTS.md"),
            "# Project Rules\nUse Rust only.",
        )
        .unwrap();

        let mem_dir = tmp.path().join("memory");
        std::fs::create_dir_all(&mem_dir).unwrap();
        std::fs::write(mem_dir.join("MEMORY.md"), "- [pref](pref.md) — user prefs").unwrap();

        let manager = MemoryStack::new(tmp.path()).with_memory_dir(mem_dir);

        let context = manager.build_context();
        assert!(context.contains("Use Rust only"));
        assert!(context.contains("user prefs"));
    }

    #[tokio::test]
    async fn test_manager_session_write_load() {
        let tmp = tempfile::tempdir().unwrap();
        let manager = MemoryStack::new(tmp.path()).with_sessions_dir(tmp.path().join("sessions"));

        let uuid = manager
            .write_user_message("s1", Message::user("Hello"))
            .await
            .unwrap();
        let assistant_uuid = manager
            .write_assistant_message("s1", Message::assistant("Hi!"), Some(&uuid))
            .await
            .unwrap();

        let messages = manager.load_session_messages("s1").await.unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].get_text().unwrap(), "Hello");
        assert_eq!(messages[1].get_text().unwrap(), "Hi!");

        let content = tokio::fs::read_to_string(manager.session_path("s1"))
            .await
            .unwrap();
        let lines = content
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(lines[1]["id"], uuid);
        assert_eq!(lines[2]["id"], assistant_uuid);
        assert_eq!(lines[2]["parentId"], uuid);
    }

    #[test]
    fn test_manager_recall_uses_memdir_without_graph_hits() {
        let tmp = tempfile::tempdir().unwrap();
        let mem_dir = tmp.path().join("memory");
        std::fs::create_dir_all(&mem_dir).unwrap();
        std::fs::write(
            mem_dir.join("rust_tips.md"),
            "---\nname: Rust Tips\n---\n\nAlways use clippy for linting.",
        )
        .unwrap();
        std::fs::write(
            mem_dir.join("python_tips.md"),
            "---\nname: Python Tips\n---\n\nUse ruff for linting.",
        )
        .unwrap();

        let manager = MemoryStack::new(tmp.path()).with_memory_dir(mem_dir);

        let results = manager.recall("clippy", 10);
        assert_eq!(results.len(), 1);
        assert!(results[0].contains("clippy"));

        let results = manager.recall("linting", 10);
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_manager_scan() {
        let tmp = tempfile::tempdir().unwrap();
        let mem_dir = tmp.path().join("memory");
        std::fs::create_dir_all(&mem_dir).unwrap();
        std::fs::write(mem_dir.join("a.md"), "content a").unwrap();
        std::fs::write(mem_dir.join("b.md"), "content b").unwrap();
        std::fs::write(mem_dir.join("MEMORY.md"), "index").unwrap();

        let manager = MemoryStack::new(tmp.path()).with_memory_dir(mem_dir);

        let metas = manager.scan();
        assert_eq!(metas.len(), 2); // excludes MEMORY.md
    }

    #[tokio::test]
    async fn test_manager_list_sessions() {
        let tmp = tempfile::tempdir().unwrap();
        let sessions_dir = tmp.path().join("sessions");
        std::fs::create_dir_all(&sessions_dir).unwrap();
        std::fs::write(
            sessions_dir.join("s1.jsonl"),
            format!(
                r#"{{"type":"session","version":{TREE_SESSION_VERSION},"id":"s1","timestamp":"2026-06-02T08:23:48.000Z","cwd":"/workspace/app"}}"#
            ),
        )
        .unwrap();
        std::fs::write(
            sessions_dir.join("s2.jsonl"),
            format!(
                r#"{{"type":"session","version":{TREE_SESSION_VERSION},"id":"s2","timestamp":"2026-06-02T08:23:49.000Z","cwd":"/workspace/app"}}"#
            ),
        )
        .unwrap();
        std::fs::write(sessions_dir.join("not-a-session.txt"), "x").unwrap();

        let manager = MemoryStack::new(tmp.path()).with_sessions_dir(sessions_dir);

        let sessions = manager.list_sessions().await.unwrap();
        assert_eq!(sessions.len(), 2);
    }
}
