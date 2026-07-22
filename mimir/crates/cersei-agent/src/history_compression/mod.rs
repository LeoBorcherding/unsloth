//! Background structural history preparation and checkpoint application.

mod processor;

pub(crate) use processor::{ActiveCheckpointContext, HistoryProcessor};

pub(crate) const fn checkpoint_input_pressure(input_tokens: u64, context_window: u64) -> bool {
    context_window > 0 && input_tokens >= context_window.saturating_sub(context_window / 10)
}

#[cfg(test)]
mod tests {
    #[test]
    fn checkpoint_pressure_starts_at_ninety_percent_without_overflow() {
        assert!(!super::checkpoint_input_pressure(89, 100));
        assert!(super::checkpoint_input_pressure(90, 100));
        assert!(super::checkpoint_input_pressure(
            u64::MAX.saturating_sub(u64::MAX / 10),
            u64::MAX
        ));
    }
}

/// Result of an idle manual history-compression request.
#[derive(Debug, Clone)]
pub enum HistoryCompressionOutcome {
    /// A hard checkpoint replaced the model projection.
    Applied {
        projection: std::sync::Arc<cersei_memory::SessionProjectionSnapshot>,
        input_token_estimate: u64,
    },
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
