use cersei_types::Result;

use super::{
    store::MimirMemory,
    types::{DailyLogRequest, MemoryWriteOutcome, MemoryWriteRequest},
};

impl MimirMemory {
    /// Inserts a durable Markdown memory block.
    ///
    /// # Errors
    /// Returns an error if validation or Markdown persistence fails.
    pub fn write_memory(&self, request: MemoryWriteRequest) -> Result<MemoryWriteOutcome> {
        let _guard = self.inner.lock.lock();
        let outcome = self.inner.markdown.write_memory(request)?;
        if matches!(outcome, MemoryWriteOutcome::Created { .. }) {
            self.inner.snapshot.lock().dirty = true;
        }
        Ok(outcome)
    }

    /// Appends an entry to today's Markdown daily log.
    ///
    /// # Errors
    /// Returns an error if validation or Markdown persistence fails.
    pub fn append_daily_log(
        &self,
        request: DailyLogRequest,
        trusted_project: bool,
    ) -> Result<usize> {
        if !trusted_project {
            return Ok(0);
        }
        let _guard = self.inner.lock.lock();
        self.inner.markdown.append_daily_log(request)
    }
}
