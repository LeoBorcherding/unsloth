//! Background structural history preparation and checkpoint application.

mod processor;

pub(crate) use processor::{ActiveCheckpointContext, HistoryProcessor};

/// Result of an idle manual history-compression request.
#[derive(Debug, Clone)]
pub enum HistoryCompressionOutcome {
    /// A hard checkpoint replaced the model projection.
    Applied(std::sync::Arc<cersei_memory::SessionProjectionSnapshot>),
    /// No completed run exists beyond the latest applicable checkpoint.
    NoCompletedHistory,
    /// The session revision or active leaf changed while facts were prepared.
    SessionChanged,
    /// The shared execution clock could not grant useful checkpoint time.
    TimeUnavailable,
}

use cersei_types::Result;

use tokio_util::sync::CancellationToken;

use crate::Agent;

impl Agent {
    pub(crate) async fn compress_history_now(
        &self,
        cancel: &CancellationToken,
    ) -> Result<HistoryCompressionOutcome> {
        self.runtime
            .history_compression
            .process_manual(self, cancel)
            .await
    }
}
