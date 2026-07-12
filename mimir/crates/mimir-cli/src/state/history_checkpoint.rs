use cersei_agent::{HistoryCheckpointEvent, HistoryCheckpointPhase};
use cersei_memory::{
    SessionCompactionDisplay, SessionCompactionTrigger, SessionProjectionSnapshot,
};

/// User-visible state for a history checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryCheckpointNotice {
    pub trigger: SessionCompactionTrigger,
    pub phase: HistoryCheckpointPhase,
    pub reason: Option<String>,
}

impl HistoryCheckpointNotice {
    #[must_use]
    pub fn from_event(event: &HistoryCheckpointEvent) -> Self {
        Self {
            trigger: event.trigger,
            phase: event.phase,
            reason: event.reason.clone(),
        }
    }

    #[must_use]
    pub const fn from_compaction(compaction: &SessionCompactionDisplay) -> Self {
        Self {
            trigger: compaction.trigger,
            phase: HistoryCheckpointPhase::Applied,
            reason: None,
        }
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self.phase, HistoryCheckpointPhase::Running)
    }

    #[must_use]
    pub const fn trigger_label(&self) -> &'static str {
        match self.trigger {
            SessionCompactionTrigger::Automatic => "Automatic",
            SessionCompactionTrigger::Manual => "Manual",
        }
    }

    #[must_use]
    pub const fn phase_label(&self) -> &'static str {
        match self.phase {
            HistoryCheckpointPhase::Running => "running",
            HistoryCheckpointPhase::Applied => "applied",
            HistoryCheckpointPhase::Skipped => "skipped",
            HistoryCheckpointPhase::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct HistoryCheckpointState {
    latest: Option<HistoryCheckpointNotice>,
    projection_identity: Option<(String, u64, cersei_memory::SessionLeafTarget)>,
}

impl HistoryCheckpointState {
    pub fn apply(&mut self, event: HistoryCheckpointEvent) -> bool {
        let notice = HistoryCheckpointNotice::from_event(&event);
        if self.latest.as_ref() == Some(&notice) {
            return false;
        }
        self.latest = Some(notice);
        true
    }

    pub fn restore(&mut self, projection: &SessionProjectionSnapshot) {
        let identity = (
            projection.session_id.clone(),
            projection.generation,
            projection.active_leaf.clone(),
        );
        if self.projection_identity.as_ref() == Some(&identity) {
            return;
        }
        self.projection_identity = Some(identity);
        self.latest = projection
            .display_items
            .iter()
            .rev()
            .find_map(|item| match item {
                cersei_memory::SessionDisplayItem::Compaction(compaction) => {
                    Some(HistoryCheckpointNotice::from_compaction(compaction))
                }
                _ => None,
            });
    }

    #[must_use]
    pub const fn latest(&self) -> Option<&HistoryCheckpointNotice> {
        self.latest.as_ref()
    }

    #[must_use]
    pub fn active(&self) -> Option<&HistoryCheckpointNotice> {
        self.latest.as_ref().filter(|notice| notice.is_active())
    }
}
