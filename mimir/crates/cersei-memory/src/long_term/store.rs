use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use cersei_types::Result;
use parking_lot::Mutex;

use super::{
    MAX_SEARCH_LIMIT,
    markdown::MarkdownMemory,
    types::{MemoryRetrievalHit, MemoryStats, ProjectIdentity},
};

/// Markdown-backed long-term memory owned by Mimir.
#[derive(Clone)]
pub struct MimirMemory {
    pub(super) inner: Arc<MimirMemoryInner>,
}

pub(super) struct MimirMemoryInner {
    pub(super) agent_dir: PathBuf,
    pub(super) markdown: MarkdownMemory,
    pub(super) snapshot: Mutex<MemorySnapshotCache>,
    pub(super) lock: Mutex<()>,
}

#[derive(Debug, Default)]
pub(super) struct MemorySnapshotCache {
    pub(super) project_id: Option<String>,
    pub(super) date: String,
    pub(super) content: Option<String>,
    pub(super) dirty: bool,
}

impl std::fmt::Debug for MimirMemory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MimirMemory")
            .field("agent_dir", &self.inner.agent_dir)
            .field("markdown_root", &self.inner.markdown.root())
            .finish_non_exhaustive()
    }
}

impl MimirMemory {
    /// Opens Markdown memory under a Mimir agent directory.
    ///
    /// # Errors
    /// Returns an error if the Markdown directory cannot be created.
    pub fn for_agent_dir(agent_dir: impl AsRef<Path>) -> Result<Self> {
        Self::open(agent_dir.as_ref())
    }

    /// Opens memory storage under an agent directory.
    ///
    /// # Errors
    /// Returns an error if the Markdown directory cannot be created.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let agent_dir = agent_dir_from_path(path.as_ref());
        std::fs::create_dir_all(&agent_dir)?;
        let markdown = MarkdownMemory::new(&agent_dir);
        markdown.ensure_dirs()?;
        Ok(Self {
            inner: Arc::new(MimirMemoryInner {
                agent_dir,
                markdown,
                snapshot: Mutex::new(MemorySnapshotCache::default()),
                lock: Mutex::new(()),
            }),
        })
    }

    /// Returns the agent memory directory path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.inner.agent_dir
    }

    /// Renders cache-stable ambient memory for the system prompt.
    ///
    /// # Errors
    /// Returns an error if Markdown files cannot be read.
    pub fn stable_context_snapshot(
        &self,
        project: Option<&ProjectIdentity>,
        trusted_project: bool,
    ) -> Result<Option<String>> {
        if !trusted_project {
            return Ok(None);
        }
        let _guard = self.inner.lock.lock();
        let today = super::markdown::today();
        let project_id = project.map(|project| project.project_id.clone());
        let mut snapshot = self.inner.snapshot.lock();
        let refresh = snapshot.dirty
            || snapshot.content.is_none()
            || snapshot.date != today
            || snapshot.project_id != project_id;
        if refresh {
            snapshot.content = self.inner.markdown.context_snapshot(project, true)?;
            snapshot.date = today;
            snapshot.project_id = project_id;
            snapshot.dirty = false;
        }
        Ok(snapshot.content.clone())
    }

    /// Marks the ambient memory snapshot stale.
    pub fn mark_snapshot_dirty(&self) {
        let mut snapshot = self.inner.snapshot.lock();
        snapshot.dirty = true;
    }

    /// Reads visible long-term memory blocks.
    ///
    /// # Errors
    /// Returns an error if Markdown files cannot be read.
    pub fn read_long_term(
        &self,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<String> {
        let _guard = self.inner.lock.lock();
        self.inner.markdown.read_long_term(project, include_project)
    }

    /// Reads one visible daily log by date.
    ///
    /// # Errors
    /// Returns an error if Markdown files cannot be read.
    pub fn read_daily_log(
        &self,
        date: Option<&str>,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<Option<String>> {
        let _guard = self.inner.lock.lock();
        self.inner
            .markdown
            .read_daily_log(date, project, include_project)
    }

    /// Lists daily log dates in ascending order.
    ///
    /// # Errors
    /// Returns an error if the daily directory cannot be read.
    pub fn list_daily_logs(&self) -> Result<Vec<String>> {
        let _guard = self.inner.lock.lock();
        self.inner.markdown.list_daily_logs()
    }

    /// Searches durable Markdown memory for diagnostics.
    ///
    /// # Errors
    /// Returns an error if Markdown files cannot be read.
    pub fn search(
        &self,
        query: &str,
        limit: usize,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<Vec<MemoryRetrievalHit>> {
        let _guard = self.inner.lock.lock();
        self.inner
            .markdown
            .search(query, limit.min(MAX_SEARCH_LIMIT), project, include_project)
    }

    /// Returns aggregate memory stats.
    ///
    /// # Errors
    /// Returns an error if memory files cannot be read.
    pub fn stats(&self) -> Result<MemoryStats> {
        let _guard = self.inner.lock.lock();
        self.inner.markdown.stats()
    }
}

fn agent_dir_from_path(path: &Path) -> PathBuf {
    if path.extension().is_some() {
        path.parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    } else {
        path.to_path_buf()
    }
}
