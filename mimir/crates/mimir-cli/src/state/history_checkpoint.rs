use cersei_agent::{HistoryCheckpointEvent, HistoryCheckpointOrder, HistoryCheckpointPhase};
use cersei_memory::{
    CompressionIntentStatus, SessionCompactionDisplay, SessionCompactionOrigin,
    SessionCompressionIntent, SessionOutputRetentionCounts, SessionProjectionSnapshot,
};

/// User-visible state for one history checkpoint lifecycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryCheckpointNotice {
    pub origin: SessionCompactionOrigin,
    pub phase: HistoryCheckpointPhase,

    pub ordering: HistoryCheckpointOrder,
    pub source_run_id: Option<String>,
    pub intent_id: Option<String>,
    pub checkpoint_id: Option<String>,
    pub reason: Option<String>,
    pub tokens_before: Option<u64>,
    pub retention: Option<SessionOutputRetentionCounts>,
}

impl HistoryCheckpointNotice {
    #[must_use]
    pub fn from_event(event: &HistoryCheckpointEvent) -> Self {
        Self {
            origin: event.origin,

            ordering: event.ordering,
            phase: event.phase,
            source_run_id: event.source_run_id.clone(),
            intent_id: event.intent_id.clone(),
            checkpoint_id: event.checkpoint_id.clone(),

            reason: event.reason.clone(),
            tokens_before: None,
            retention: None,
        }
    }

    fn from_compaction_with_ordering(
        compaction: &SessionCompactionDisplay,
        ordering: HistoryCheckpointOrder,
    ) -> Self {
        let mut notice = Self::from_compaction(compaction);
        notice.ordering = ordering;
        notice
    }

    #[must_use]
    pub fn from_compaction(compaction: &SessionCompactionDisplay) -> Self {
        let phase = match compaction.phase {
            CompressionIntentStatus::Queued => HistoryCheckpointPhase::Queued,
            CompressionIntentStatus::Applied => HistoryCheckpointPhase::Applied,
            CompressionIntentStatus::Skipped => HistoryCheckpointPhase::Skipped,
            CompressionIntentStatus::Failed => HistoryCheckpointPhase::Failed,
            CompressionIntentStatus::Cancelled => HistoryCheckpointPhase::Cancelled,
        };
        Self {
            ordering: HistoryCheckpointOrder::durable(0, 0),
            origin: compaction.origin,
            phase,
            source_run_id: compaction.source_run_id.clone(),
            intent_id: compaction.intent_id.clone(),
            checkpoint_id: Some(compaction.checkpoint_id.clone()),
            reason: None,
            tokens_before: Some(compaction.tokens_before),
            retention: compaction.retention,
        }
    }

    fn from_intent_with_ordering(
        intent: &SessionCompressionIntent,
        ordering: HistoryCheckpointOrder,
    ) -> Self {
        let mut notice = Self::from_intent(intent);
        notice.ordering = ordering;
        notice
    }

    #[must_use]
    pub fn from_intent(intent: &SessionCompressionIntent) -> Self {
        let phase = match intent.status {
            CompressionIntentStatus::Queued => HistoryCheckpointPhase::Queued,
            CompressionIntentStatus::Applied => HistoryCheckpointPhase::Applied,
            CompressionIntentStatus::Skipped => HistoryCheckpointPhase::Skipped,
            CompressionIntentStatus::Failed => HistoryCheckpointPhase::Failed,
            CompressionIntentStatus::Cancelled => HistoryCheckpointPhase::Cancelled,
        };
        Self {
            ordering: HistoryCheckpointOrder::durable(0, 0),

            origin: intent
                .origin
                .unwrap_or(SessionCompactionOrigin::ManualQueued),
            phase,
            source_run_id: intent.source_run_id.clone(),
            intent_id: Some(intent.intent_id.clone()),
            checkpoint_id: None,

            reason: intent.reason.clone().or_else(|| intent.error.clone()),
            tokens_before: None,
            retention: None,
        }
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(
            self.phase,
            HistoryCheckpointPhase::Queued
                | HistoryCheckpointPhase::Synchronizing
                | HistoryCheckpointPhase::Preparing
                | HistoryCheckpointPhase::Waiting
                | HistoryCheckpointPhase::Running
        )
    }

    #[must_use]
    pub const fn origin_label(&self) -> &'static str {
        match self.origin {
            SessionCompactionOrigin::AutomaticTaskBoundary => "Automatic",
            SessionCompactionOrigin::ManualQueued => "Manual",
            SessionCompactionOrigin::OverflowGuard => "Overflow",
        }
    }

    #[must_use]
    pub const fn phase_label(&self) -> &'static str {
        match self.phase {
            HistoryCheckpointPhase::Queued => "queued",
            HistoryCheckpointPhase::Synchronizing => "synchronizing",
            HistoryCheckpointPhase::Preparing => "preparing",
            HistoryCheckpointPhase::Waiting => "waiting",
            HistoryCheckpointPhase::Running => "running",
            HistoryCheckpointPhase::Applied => "applied",
            HistoryCheckpointPhase::Skipped => "skipped",
            HistoryCheckpointPhase::Failed => "failed",
            HistoryCheckpointPhase::Cancelled => "cancelled",
        }
    }

    pub(crate) fn same_lifecycle(&self, other: &Self) -> bool {
        self.origin == other.origin
            && lifecycle_identity(self) == lifecycle_identity(other)
            && lifecycle_identity(self).is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HistoryCheckpointLifecycle {
    origin: SessionCompactionOrigin,
    id: String,
    phase: HistoryCheckpointPhase,

    ordering: HistoryCheckpointOrder,
}

impl HistoryCheckpointLifecycle {
    fn from_notice(notice: &HistoryCheckpointNotice) -> Option<Self> {
        let id = notice
            .intent_id
            .as_ref()
            .or(notice.source_run_id.as_ref())
            .or(notice.checkpoint_id.as_ref())?
            .clone();
        Some(Self {
            origin: notice.origin,

            ordering: notice.ordering,
            id,
            phase: notice.phase,
        })
    }

    fn matches(&self, notice: &HistoryCheckpointNotice) -> bool {
        self.ordering == notice.ordering
            && self.origin == notice.origin
            && lifecycle_identity(notice).is_some_and(|identity| identity == self.id)
    }
}

fn lifecycle_identity(notice: &HistoryCheckpointNotice) -> Option<&str> {
    notice
        .intent_id
        .as_deref()
        .or(notice.source_run_id.as_deref())
        .or(notice.checkpoint_id.as_deref())
}

const MAX_TRACKED_LIFECYCLES: usize = 64;

#[derive(Debug, Clone, Default)]
pub struct HistoryCheckpointState {
    latest: Option<HistoryCheckpointNotice>,
    projection: Option<(String, cersei_memory::SessionLeafTarget, u64)>,

    watermark: Option<HistoryCheckpointOrder>,
    lifecycles: Vec<HistoryCheckpointLifecycle>,
    events: Vec<HistoryCheckpointEvent>,
}

impl HistoryCheckpointState {
    pub fn apply(&mut self, event: HistoryCheckpointEvent) -> bool {
        let notice = HistoryCheckpointNotice::from_event(&event);
        if self
            .watermark
            .is_some_and(|watermark| event.ordering < watermark)
        {
            return false;
        }

        if self.watermark == Some(event.ordering) {
            let Some(tracked) = self
                .lifecycles
                .iter_mut()
                .find(|tracked| tracked.matches(&notice))
            else {
                return false;
            };
            if phase_is_terminal(tracked.phase)
                || tracked.phase == notice.phase
                || phase_rank(notice.phase) < phase_rank(tracked.phase)
            {
                return false;
            }
            tracked.phase = notice.phase;
            if !self
                .latest
                .as_ref()
                .is_some_and(|latest| latest.same_lifecycle(&notice))
            {
                return false;
            }
        } else {
            let Some(lifecycle) = HistoryCheckpointLifecycle::from_notice(&notice) else {
                return false;
            };
            if self.lifecycles.len() == MAX_TRACKED_LIFECYCLES {
                self.lifecycles.remove(0);
            }
            self.lifecycles.push(lifecycle);
            self.watermark = Some(event.ordering);
        }

        self.events.push(event);
        if self.events.len() > MAX_TRACKED_LIFECYCLES {
            self.events.remove(0);
        }
        self.latest = Some(notice);
        true
    }

    pub fn restore(&mut self, projection: &SessionProjectionSnapshot) {
        let same_branch = self
            .projection
            .as_ref()
            .is_some_and(|(session_id, active_leaf, _)| {
                session_id == &projection.session_id && active_leaf == &projection.active_leaf
            });
        if !same_branch {
            self.latest = None;
            self.watermark = None;
            self.events.clear();
            self.lifecycles.clear();
        } else if self
            .projection
            .as_ref()
            .is_some_and(|(_, _, generation)| *generation >= projection.generation)
        {
            return;
        }
        self.projection = Some((
            projection.session_id.clone(),
            projection.active_leaf.clone(),
            projection.generation,
        ));

        let restored = restored_notice(projection).map(|mut notice| {
            if let Some(latest) = self.latest.as_ref()
                && latest.same_lifecycle(&notice)
                && matches!(latest.ordering, HistoryCheckpointOrder::Live { .. })
            {
                notice.ordering = latest.ordering;
            }
            notice
        });
        let Some(notice) = restored else {
            self.latest = None;
            return;
        };
        if self
            .watermark
            .is_some_and(|watermark| notice.ordering < watermark)
        {
            return;
        }

        if let Some(tracked) = self
            .lifecycles
            .iter_mut()
            .find(|tracked| tracked.matches(&notice))
        {
            if !phase_is_terminal(tracked.phase)
                && phase_rank(notice.phase) >= phase_rank(tracked.phase)
            {
                tracked.phase = notice.phase;
            }
        } else if self.watermark != Some(notice.ordering) {
            if self.lifecycles.len() == MAX_TRACKED_LIFECYCLES {
                self.lifecycles.remove(0);
            }
            if let Some(lifecycle) = HistoryCheckpointLifecycle::from_notice(&notice) {
                self.lifecycles.push(lifecycle);
            }
        } else {
            return;
        }
        self.watermark = Some(notice.ordering);
        self.latest = Some(notice);
    }

    #[must_use]
    pub const fn latest(&self) -> Option<&HistoryCheckpointNotice> {
        self.latest.as_ref()
    }

    #[must_use]
    pub fn active(&self) -> Option<&HistoryCheckpointNotice> {
        self.latest.as_ref().filter(|notice| notice.is_active())
    }

    #[cfg(test)]
    pub(crate) fn events(&self) -> &[HistoryCheckpointEvent] {
        &self.events
    }
}

fn restored_notice(projection: &SessionProjectionSnapshot) -> Option<HistoryCheckpointNotice> {
    let durable_order = |entry: usize| {
        HistoryCheckpointOrder::durable(
            projection.generation,
            u64::try_from(entry).unwrap_or(u64::MAX),
        )
    };
    if let Some(intent) = projection.pending_compression_intents.last() {
        let entry = projection
            .display_items
            .len()
            .saturating_add(projection.pending_compression_intents.len());
        return Some(HistoryCheckpointNotice::from_intent_with_ordering(
            intent,
            durable_order(entry),
        ));
    }

    let applied = projection
        .display_items
        .iter()
        .enumerate()
        .rev()
        .find_map(|(entry, item)| match item {
            cersei_memory::SessionDisplayItem::Compaction(compaction) => {
                Some(HistoryCheckpointNotice::from_compaction_with_ordering(
                    compaction,
                    durable_order(entry),
                ))
            }
            _ => None,
        });
    match projection.latest_compression_intent.as_ref() {
        Some(intent) if intent.status != CompressionIntentStatus::Queued => {
            if intent.status == CompressionIntentStatus::Applied {
                applied.or_else(|| {
                    Some(HistoryCheckpointNotice::from_intent_with_ordering(
                        intent,
                        durable_order(projection.display_items.len()),
                    ))
                })
            } else {
                Some(HistoryCheckpointNotice::from_intent_with_ordering(
                    intent,
                    durable_order(projection.display_items.len()),
                ))
            }
        }
        _ => applied,
    }
}

const fn phase_is_terminal(phase: HistoryCheckpointPhase) -> bool {
    matches!(
        phase,
        HistoryCheckpointPhase::Applied
            | HistoryCheckpointPhase::Skipped
            | HistoryCheckpointPhase::Failed
            | HistoryCheckpointPhase::Cancelled
    )
}

const fn phase_rank(phase: HistoryCheckpointPhase) -> u8 {
    match phase {
        HistoryCheckpointPhase::Queued => 0,
        HistoryCheckpointPhase::Synchronizing => 1,
        HistoryCheckpointPhase::Preparing => 2,
        HistoryCheckpointPhase::Waiting => 3,
        HistoryCheckpointPhase::Running => 4,
        HistoryCheckpointPhase::Applied
        | HistoryCheckpointPhase::Skipped
        | HistoryCheckpointPhase::Cancelled
        | HistoryCheckpointPhase::Failed => 5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_order(lifecycle_id: &str) -> HistoryCheckpointOrder {
        let suffix = lifecycle_id.rsplit('-').next().unwrap_or(lifecycle_id);
        let lifecycle = suffix
            .parse::<u64>()
            .unwrap_or_else(|_| suffix.bytes().next().map_or(0, u64::from));
        HistoryCheckpointOrder::live(1, lifecycle)
    }

    fn event_for_order(
        origin: SessionCompactionOrigin,
        phase: HistoryCheckpointPhase,
        lifecycle_id: &str,
        ordering: HistoryCheckpointOrder,
    ) -> HistoryCheckpointEvent {
        let mut event = event_for(origin, phase, lifecycle_id);
        event.ordering = ordering;
        event
    }

    fn event_for(
        origin: SessionCompactionOrigin,
        phase: HistoryCheckpointPhase,
        lifecycle_id: &str,
    ) -> HistoryCheckpointEvent {
        HistoryCheckpointEvent {
            origin,
            phase,

            ordering: test_order(lifecycle_id),
            source_run_id: (origin != SessionCompactionOrigin::ManualQueued)
                .then(|| lifecycle_id.to_string()),
            intent_id: (origin == SessionCompactionOrigin::ManualQueued)
                .then(|| lifecycle_id.to_string()),
            checkpoint_id: None,
            reason: None,
        }
    }

    fn event(
        origin: SessionCompactionOrigin,
        phase: HistoryCheckpointPhase,
    ) -> HistoryCheckpointEvent {
        event_for(origin, phase, "run-1")
    }

    #[test]
    fn reducer_preserves_order_and_ignores_duplicates_or_regressions_for_every_origin() {
        for origin in [
            SessionCompactionOrigin::AutomaticTaskBoundary,
            SessionCompactionOrigin::ManualQueued,
            SessionCompactionOrigin::OverflowGuard,
        ] {
            let mut state = HistoryCheckpointState::default();
            for phase in [
                HistoryCheckpointPhase::Queued,
                HistoryCheckpointPhase::Synchronizing,
                HistoryCheckpointPhase::Preparing,
                HistoryCheckpointPhase::Waiting,
                HistoryCheckpointPhase::Running,
                HistoryCheckpointPhase::Applied,
            ] {
                assert!(state.apply(event(origin, phase)));
            }
            assert!(!state.apply(event(origin, HistoryCheckpointPhase::Running)));
            assert!(!state.apply(event(origin, HistoryCheckpointPhase::Applied)));
            assert_eq!(state.events().len(), 6);
            assert_eq!(
                state.latest().expect("latest checkpoint").phase,
                HistoryCheckpointPhase::Applied
            );
        }
    }

    #[test]
    fn delayed_older_lifecycles_never_replace_or_regress_the_latest() {
        let mut state = HistoryCheckpointState::default();
        assert!(state.apply(event_for(
            SessionCompactionOrigin::AutomaticTaskBoundary,
            HistoryCheckpointPhase::Applied,
            "run-a",
        )));
        assert!(state.apply(event_for(
            SessionCompactionOrigin::AutomaticTaskBoundary,
            HistoryCheckpointPhase::Running,
            "run-b",
        )));

        assert!(!state.apply(event_for(
            SessionCompactionOrigin::AutomaticTaskBoundary,
            HistoryCheckpointPhase::Waiting,
            "run-a",
        )));
        assert!(!state.apply(event_for(
            SessionCompactionOrigin::AutomaticTaskBoundary,
            HistoryCheckpointPhase::Applied,
            "run-a",
        )));
        assert_eq!(
            state
                .latest()
                .and_then(|notice| notice.source_run_id.as_deref()),
            Some("run-b")
        );
        assert_eq!(
            state.latest().map(|notice| notice.phase),
            Some(HistoryCheckpointPhase::Running)
        );

        assert!(state.apply(event_for(
            SessionCompactionOrigin::AutomaticTaskBoundary,
            HistoryCheckpointPhase::Applied,
            "run-b",
        )));
        assert!(!state.apply(event_for(
            SessionCompactionOrigin::AutomaticTaskBoundary,
            HistoryCheckpointPhase::Running,
            "run-b",
        )));
        assert!(state.apply(event_for(
            SessionCompactionOrigin::AutomaticTaskBoundary,
            HistoryCheckpointPhase::Queued,
            "run-c",
        )));
        assert_eq!(
            state
                .latest()
                .and_then(|notice| notice.source_run_id.as_deref()),
            Some("run-c")
        );
    }

    #[test]
    fn repeated_same_origin_lifecycles_are_distinct_and_tracking_is_bounded() {
        let mut state = HistoryCheckpointState::default();
        for index in 0..(MAX_TRACKED_LIFECYCLES + 8) {
            assert!(state.apply(event_for(
                SessionCompactionOrigin::ManualQueued,
                HistoryCheckpointPhase::Queued,
                &format!("intent-{index}"),
            )));
        }
        assert_eq!(state.lifecycles.len(), MAX_TRACKED_LIFECYCLES);
        assert_eq!(state.events().len(), MAX_TRACKED_LIFECYCLES);
        assert_eq!(
            state
                .latest()
                .and_then(|notice| notice.intent_id.as_deref()),
            Some("intent-71")
        );
    }
    #[test]
    fn evicted_lifecycle_cannot_reorder_state_with_delayed_running_or_terminal_events() {
        let mut state = HistoryCheckpointState::default();
        for index in 0..=MAX_TRACKED_LIFECYCLES {
            let lifecycle = u64::try_from(index).unwrap_or(u64::MAX) + 1;
            assert!(state.apply(event_for_order(
                SessionCompactionOrigin::ManualQueued,
                HistoryCheckpointPhase::Queued,
                &format!("intent-{index}"),
                HistoryCheckpointOrder::live(7, lifecycle),
            )));
        }
        assert_eq!(state.lifecycles.len(), MAX_TRACKED_LIFECYCLES);

        for phase in [
            HistoryCheckpointPhase::Running,
            HistoryCheckpointPhase::Applied,
        ] {
            assert!(!state.apply(event_for_order(
                SessionCompactionOrigin::ManualQueued,
                phase,
                "intent-0",
                HistoryCheckpointOrder::live(7, 1),
            )));
        }
        assert_eq!(
            state
                .latest()
                .and_then(|notice| notice.intent_id.as_deref()),
            Some("intent-64")
        );
        assert_eq!(
            state.latest().map(|notice| notice.phase),
            Some(HistoryCheckpointPhase::Queued)
        );
    }

    #[test]
    fn every_terminal_phase_clears_active_state() {
        for phase in [
            HistoryCheckpointPhase::Applied,
            HistoryCheckpointPhase::Skipped,
            HistoryCheckpointPhase::Cancelled,
            HistoryCheckpointPhase::Failed,
        ] {
            let mut state = HistoryCheckpointState::default();
            state.apply(event(
                SessionCompactionOrigin::ManualQueued,
                HistoryCheckpointPhase::Preparing,
            ));
            state.apply(event(SessionCompactionOrigin::ManualQueued, phase));
            assert!(state.active().is_none());
        }
    }

    #[tokio::test]
    async fn restore_tracks_only_the_active_branch_pending_intent() {
        use cersei_memory::{
            InMemorySessionStore, SessionAppendItem, SessionAppendParent, SessionCompressionIntent,
            SessionLeafTarget, SessionStore,
        };

        let memory = InMemorySessionStore::new();
        memory
            .append_entries(
                "session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(cersei_types::Message::user(
                    "task",
                ))],
            )
            .await
            .expect("message should append");
        let revision = memory
            .session_revision("session")
            .await
            .expect("revision should load");
        memory
            .append_entries_if_revision(
                "session",
                &revision,
                &[SessionAppendItem::CompressionIntent(
                    SessionCompressionIntent::queued(
                        "intent-1",
                        revision.clone(),
                        revision.active_leaf.clone(),
                    ),
                )],
            )
            .await
            .expect("intent should append");

        let active = memory
            .active_leaf_target("session")
            .await
            .expect("active leaf should load");
        let projection = memory
            .project_session("session", active)
            .await
            .expect("projection should load");
        let mut state = HistoryCheckpointState::default();
        state.restore(&projection);
        assert_eq!(
            state.latest().map(|notice| notice.phase),
            Some(HistoryCheckpointPhase::Queued)
        );

        let inactive = memory
            .project_session("session", SessionLeafTarget::Root)
            .await
            .expect("root projection should load");
        state.restore(&inactive);
        assert!(state.latest().is_none());
    }
    #[tokio::test]
    async fn restored_state_accepts_fresh_live_epoch_and_resets_on_session_switch() {
        use cersei_memory::{
            InMemorySessionStore, SessionAppendItem, SessionAppendParent, SessionCompressionIntent,
            SessionStore,
        };

        let memory = InMemorySessionStore::new();
        memory
            .append_entries(
                "restored",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(cersei_types::Message::user(
                    "restored task",
                ))],
            )
            .await
            .expect("restored task should append");
        let revision = memory
            .session_revision("restored")
            .await
            .expect("restored revision should load");
        memory
            .append_entries_if_revision(
                "restored",
                &revision,
                &[SessionAppendItem::CompressionIntent(
                    SessionCompressionIntent::queued(
                        "restored-intent",
                        revision.clone(),
                        revision.active_leaf.clone(),
                    ),
                )],
            )
            .await
            .expect("restored intent should append");
        let restored = memory
            .project_session("restored", cersei_memory::SessionLeafTarget::Default)
            .await
            .expect("restored projection should load");

        let mut state = HistoryCheckpointState::default();
        state.restore(&restored);
        assert!(matches!(
            state.latest().map(|notice| notice.ordering),
            Some(HistoryCheckpointOrder::Durable { .. })
        ));
        assert!(state.apply(event_for_order(
            SessionCompactionOrigin::ManualQueued,
            HistoryCheckpointPhase::Synchronizing,
            "restored-intent",
            HistoryCheckpointOrder::live(9, 1),
        )));

        memory
            .append_entries(
                "other-session",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(cersei_types::Message::user(
                    "other task",
                ))],
            )
            .await
            .expect("other session should append");
        let other = memory
            .project_session("other-session", cersei_memory::SessionLeafTarget::Default)
            .await
            .expect("other projection should load");
        state.restore(&other);
        assert!(state.latest().is_none());
        assert!(state.apply(event_for_order(
            SessionCompactionOrigin::AutomaticTaskBoundary,
            HistoryCheckpointPhase::Preparing,
            "run-1",
            HistoryCheckpointOrder::live(1, 1),
        )));
        assert_eq!(state.watermark, Some(HistoryCheckpointOrder::live(1, 1)));
    }

    #[tokio::test]
    async fn restore_keeps_applied_checkpoint_origin_and_metadata() {
        use cersei_memory::{
            InMemorySessionStore, SessionAppendItem, SessionAppendParent, SessionCompaction,
            SessionCompactionDetails, SessionOutputRetentionCounts, SessionStore,
        };

        let memory = InMemorySessionStore::new();
        memory
            .append_entries(
                "applied",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(cersei_types::Message::user("old task")),
                    SessionAppendItem::Compaction(SessionCompaction {
                        summary: "Durable checkpoint".to_string(),
                        first_kept_entry_id: None,
                        tokens_before: 12_345,
                        details: Some(SessionCompactionDetails {
                            origin: Some(SessionCompactionOrigin::OverflowGuard),
                            source_run_id: Some("run-7".to_string()),
                            output_retention: Some(SessionOutputRetentionCounts {
                                tool_results: 3,
                                ..SessionOutputRetentionCounts::default()
                            }),
                            ..SessionCompactionDetails::default()
                        }),
                    }),
                ],
            )
            .await
            .expect("checkpoint should append");
        let active = memory
            .active_leaf_target("applied")
            .await
            .expect("active leaf should load");
        let projection = memory
            .project_session("applied", active)
            .await
            .expect("projection should load");

        let checkpoint_id = projection
            .display_items
            .iter()
            .find_map(|item| match item {
                cersei_memory::SessionDisplayItem::Compaction(notice) => {
                    Some(notice.checkpoint_id.as_str())
                }
                _ => None,
            })
            .expect("checkpoint display metadata should restore");

        let mut state = HistoryCheckpointState::default();
        state.restore(&projection);
        let restored = state.latest().expect("checkpoint should restore");
        assert_eq!(restored.phase, HistoryCheckpointPhase::Applied);
        assert_eq!(restored.origin, SessionCompactionOrigin::OverflowGuard);
        assert_eq!(restored.source_run_id.as_deref(), Some("run-7"));
        assert_eq!(restored.checkpoint_id.as_deref(), Some(checkpoint_id));
        assert_eq!(restored.tokens_before, Some(12_345));
        assert_eq!(
            restored.retention.map(|counts| counts.tool_results),
            Some(3)
        );
    }
}
