use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use cersei_types::Result;
use parking_lot::Mutex;

use super::{
    DEFAULT_SEARCH_LIMIT, MAX_SEARCH_LIMIT,
    markdown::MarkdownMemory,
    state::SummaryStateStore,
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
    pub(super) state: SummaryStateStore,
    pub(super) lock: Mutex<()>,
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
        let state = SummaryStateStore::new(markdown.root());
        Ok(Self {
            inner: Arc::new(MimirMemoryInner {
                agent_dir,
                markdown,
                state,
                lock: Mutex::new(()),
            }),
        })
    }

    /// Returns the agent memory directory path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.inner.agent_dir
    }

    /// Returns relevant Markdown memory for a prompt.
    ///
    /// # Errors
    /// Returns an error if Markdown files cannot be read.
    pub fn context_for_prompt(
        &self,
        prompt: &str,
        project: Option<&ProjectIdentity>,
        trusted_project: bool,
    ) -> Result<Option<String>> {
        if !trusted_project || prompt.trim().len() < 3 {
            return Ok(None);
        }
        let _guard = self.inner.lock.lock();
        self.inner
            .markdown
            .context_for_prompt(prompt, project, true, DEFAULT_SEARCH_LIMIT)
    }

    /// Renders bounded current memory for summary de-duplication.
    ///
    /// # Errors
    /// Returns an error if Markdown files cannot be read.
    pub fn summary_context(
        &self,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<String> {
        let _guard = self.inner.lock.lock();
        self.inner
            .markdown
            .summary_context(project, include_project)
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
        let pending_jobs = self.inner.state.load()?.pending_jobs();
        self.inner.markdown.stats(pending_jobs)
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
