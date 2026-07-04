use cersei_types::Result;

use super::types::ForgetMemory;

use super::{
    store::MimirMemory,
    types::{MemoryWriteOutcome, MemoryWriteRequest, ProjectIdentity},
};

impl MimirMemory {
    /// Inserts a durable Markdown memory block.
    ///
    /// # Errors
    /// Returns an error if validation or Markdown persistence fails.
    pub fn write_memory(&self, request: MemoryWriteRequest) -> Result<MemoryWriteOutcome> {
        let _guard = self.inner.lock.lock();
        self.inner.markdown.write_memory(request)
    }

    /// Records Markdown tombstones for matching memory blocks.
    ///
    /// # Errors
    /// Returns an error if Markdown persistence fails.
    pub fn forget(&self, request: ForgetMemory) -> Result<usize> {
        let ForgetMemory {
            target,
            reason,
            authoring_session_id,
            ..
        } = request;
        let _guard = self.inner.lock.lock();
        self.inner
            .markdown
            .forget(&target, reason.as_deref(), authoring_session_id.as_deref())
    }

    /// Appends a lifecycle session summary to today's Markdown daily log.
    ///
    /// # Errors
    /// Returns an error if Markdown persistence fails.
    pub fn append_session_summary(
        &self,
        session_id: &str,
        content: &str,
        project: Option<&ProjectIdentity>,
        trusted_project: bool,
    ) -> Result<usize> {
        if !trusted_project {
            return Ok(0);
        }
        let _guard = self.inner.lock.lock();
        self.inner
            .markdown
            .append_daily_summary(session_id, content, project)
    }
}
