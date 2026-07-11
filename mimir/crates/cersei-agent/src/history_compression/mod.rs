//! Task-boundary structural history compression.

mod coordinator;
mod policy;
mod tool_summaries;

pub use coordinator::HardCompressionQueueOutcome;
pub(crate) use coordinator::HistoryCompressionCoordinator;

use cersei_types::{CerseiError, Result};

use crate::Agent;

impl Agent {
    pub(crate) async fn history_compression_queue(&self) -> Result<HardCompressionQueueOutcome> {
        let Some(memory) = self.integrations.memory.as_ref() else {
            return Err(CerseiError::Config(
                "History compression requires ordered session memory".to_string(),
            ));
        };
        self.runtime
            .history_compression
            .queue_hard_intent(memory, self.session_id())
            .await
    }

    pub(crate) async fn history_compression_cancel(&self) -> Result<bool> {
        let Some(memory) = self.integrations.memory.as_ref() else {
            return Err(CerseiError::Config(
                "History compression requires ordered session memory".to_string(),
            ));
        };
        self.runtime
            .history_compression
            .cancel_hard_intent(memory, self.session_id())
            .await
    }
}
