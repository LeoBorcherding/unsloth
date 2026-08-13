//! Monotonic execution-window accounting for agent runs.

use std::sync::{
    Arc,
    atomic::{AtomicU8, AtomicU32, Ordering},
};
use std::time::Duration;

use tokio::time::Instant;

use serde::{Deserialize, Serialize};

pub use cersei_types::{ExecutionBudgetSource, ExecutionPhase, ExecutionTerminalCause};

/// Shares one absolute monotonic budget across related agent runs.
#[derive(Debug, Clone)]
pub struct ExecutionWindow {
    started: Instant,
    started_at: String,
    total: Duration,
    source: ExecutionBudgetSource,
    semantic_phase_floor: Arc<AtomicU8>,
}

impl PartialEq for ExecutionWindow {
    fn eq(&self, other: &Self) -> bool {
        self.started == other.started
            && self.started_at == other.started_at
            && self.total == other.total
            && self.source == other.source
    }
}

impl Eq for ExecutionWindow {}

impl ExecutionWindow {
    /// Creates a bounded execution window starting now.
    ///
    /// # Panics
    ///
    /// Panics when `total` is zero or `source` denotes unbounded execution.
    #[must_use]
    pub fn new(total: Duration, source: ExecutionBudgetSource) -> Self {
        assert!(!total.is_zero(), "execution windows must be positive");
        assert_ne!(
            source,
            ExecutionBudgetSource::InteractiveUnbounded,
            "bounded windows require a bounded budget source"
        );
        Self {
            started: Instant::now(),
            started_at: utc_now(),
            total,
            source,
            semantic_phase_floor: Arc::new(AtomicU8::new(EXPLORE_FLOOR)),
        }
    }

    /// Returns the window's configured duration.
    #[must_use]
    pub const fn total(&self) -> Duration {
        self.total
    }

    /// Returns the absolute monotonic deadline.
    #[must_use]
    pub fn deadline(&self) -> Instant {
        self.started + self.total
    }

    /// Returns ordinary-work time remaining before the protected finalization reserve.
    #[must_use]
    pub fn work_remaining(&self) -> Duration {
        (self.started + percentage(self.total, 90)).saturating_duration_since(Instant::now())
    }

    /// Returns time remaining, saturated at zero.
    #[must_use]
    pub fn remaining(&self) -> Duration {
        self.deadline().saturating_duration_since(Instant::now())
    }

    /// Returns the window's budget source.
    #[must_use]
    pub const fn source(&self) -> ExecutionBudgetSource {
        self.source
    }
}

/// A point-in-time execution budget snapshot.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ExecutionSnapshot {
    pub elapsed_ms: u64,
    pub remaining_ms: Option<u64>,
    pub phase: ExecutionPhase,
    pub work_cutoff_reached: bool,
    pub hard_deadline_reached: bool,
    pub model_calls: u32,
    pub tool_calls: u32,
}

/// Serializable terminal accounting for one agent run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ExecutionSummary {
    pub budget_source: ExecutionBudgetSource,
    pub budget_limit_ms: Option<u64>,
    pub started_at: String,
    pub deadline_at: Option<String>,
    pub consumed_ms: u64,
    pub terminal_cause: ExecutionTerminalCause,
    pub final_phase: ExecutionPhase,
    pub model_calls: u32,
    pub tool_calls: u32,
}

/// Admission decision for active-run checkpoint work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CheckpointAdmission {
    /// Unbounded interactive execution may checkpoint without a deadline.
    Unbounded,
    /// The checkpoint must finish by this ordinary-work grant.
    Granted(RunnerGrant),
    /// Too little ordinary-work time remains for a useful checkpoint.
    InsufficientTime,
}

/// The monotonic boundary assigned to one runner operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecutionBoundary {
    WorkCutoff,
    HardDeadline,
}

/// An immutable monotonic grant for one provider or tool operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RunnerGrant {
    pub(crate) deadline: Instant,
    pub(crate) boundary: ExecutionBoundary,
}

/// Minimum ordinary-work time worth spending on an active checkpoint.
///
/// Five seconds admits a short structural summary while protecting the final-response reserve.
/// Increasing this value skips more checkpoints under pressure; decreasing it risks starting
/// provider-backed summary work that cannot produce a useful projection before the work cutoff.
const CHECKPOINT_MIN_ALLOWANCE: Duration = Duration::from_secs(5);

// A retry must leave enough time for provider setup and useful response progress.
const PROVIDER_ATTEMPT_ALLOWANCE: Duration = Duration::from_secs(5);
// Generic tool cancellation may need a short process-tree cleanup before finalization.
const TOOL_CLEANUP_ALLOWANCE: Duration = Duration::from_millis(250);

const EXPLORE_FLOOR: u8 = 0;
const IMPLEMENT_FLOOR: u8 = 1;
const VALIDATE_FLOOR: u8 = 2;

/// Owns monotonic phase and count accounting for one execution window.
#[derive(Debug)]
pub struct ExecutionController {
    provider_turn_id: String,
    started: Instant,
    started_at: String,
    total: Option<Duration>,
    source: ExecutionBudgetSource,
    semantic_phase_floor: Arc<AtomicU8>,

    model_calls: AtomicU32,
    tool_calls: AtomicU32,
}

impl ExecutionController {
    /// Creates a controller from an optional absolute execution window.
    #[must_use]
    pub fn new(window: Option<&ExecutionWindow>) -> Self {
        match window {
            Some(window) => Self {
                provider_turn_id: uuid::Uuid::new_v4().to_string(),
                started: window.started,
                started_at: window.started_at.clone(),
                total: Some(window.total),
                source: window.source,
                semantic_phase_floor: Arc::clone(&window.semantic_phase_floor),
                model_calls: AtomicU32::new(0),
                tool_calls: AtomicU32::new(0),
            },
            None => Self {
                provider_turn_id: uuid::Uuid::new_v4().to_string(),
                started: Instant::now(),
                started_at: utc_now(),
                total: None,
                source: ExecutionBudgetSource::InteractiveUnbounded,
                semantic_phase_floor: Arc::new(AtomicU8::new(EXPLORE_FLOOR)),
                model_calls: AtomicU32::new(0),
                tool_calls: AtomicU32::new(0),
            },
        }
    }

    /// Identity shared by provider calls belonging to this user run.
    #[must_use]
    pub(crate) fn provider_turn_id(&self) -> &str {
        &self.provider_turn_id
    }

    /// Grants one provider attempt through the boundary for its request kind.
    #[must_use]
    pub(crate) fn provider_grant(&self, finalization: bool) -> Option<RunnerGrant> {
        let total = self.total?;
        if finalization {
            Some(RunnerGrant {
                deadline: self.started + total,
                boundary: ExecutionBoundary::HardDeadline,
            })
        } else {
            Some(RunnerGrant {
                deadline: self.started + percentage(total, 90),
                boundary: ExecutionBoundary::WorkCutoff,
            })
        }
    }

    /// Grants active checkpoint work only when a useful allowance remains.
    #[must_use]
    pub(crate) fn checkpoint_grant(&self) -> CheckpointAdmission {
        let Some(grant) = self.provider_grant(false) else {
            return CheckpointAdmission::Unbounded;
        };
        if Instant::now()
            .checked_add(CHECKPOINT_MIN_ALLOWANCE)
            .is_some_and(|needed_until| needed_until <= grant.deadline)
        {
            CheckpointAdmission::Granted(grant)
        } else {
            CheckpointAdmission::InsufficientTime
        }
    }

    /// Grants tools the boundary for their request kind.
    ///
    /// Ordinary tools stop before the finalization reserve. Finalization exposes only terminal
    /// plan tools, which may use the protected reserve through the hard deadline.
    #[must_use]
    pub(crate) fn tool_grant(&self, finalization: bool) -> Option<RunnerGrant> {
        let mut grant = self.provider_grant(finalization)?;
        if !finalization {
            grant.deadline -= TOOL_CLEANUP_ALLOWANCE.min(percentage(self.total?, 90));
        }
        Some(grant)
    }

    /// Returns whether a retry delay and useful attempt still fit in this phase.
    #[must_use]
    pub(crate) fn retry_fits(&self, finalization: bool, delay: Duration) -> bool {
        self.provider_grant(finalization).is_none_or(|grant| {
            Instant::now()
                .checked_add(delay.saturating_add(PROVIDER_ATTEMPT_ALLOWANCE))
                .is_some_and(|needed_until| needed_until <= grant.deadline)
        })
    }

    /// Captures the current execution state.
    #[must_use]
    pub fn snapshot(&self) -> ExecutionSnapshot {
        self.snapshot_at(Instant::now())
    }

    /// Records one model invocation.
    pub fn record_model_call(&self) {
        self.model_calls.fetch_add(1, Ordering::Relaxed);
    }

    /// Records completed tool invocations.
    pub fn record_tool_calls(&self, count: usize) {
        let count = u32::try_from(count).unwrap_or(u32::MAX);
        self.tool_calls.fetch_add(count, Ordering::Relaxed);
    }

    /// Promotes bounded execution to at least Implement based on observed work.
    pub(crate) fn promote_to_implement(&self) {
        self.semantic_phase_floor
            .fetch_max(IMPLEMENT_FLOOR, Ordering::Relaxed);
    }

    /// Promotes bounded execution to at least Validate based on observed work.
    pub(crate) fn promote_to_validate(&self) {
        self.semantic_phase_floor
            .fetch_max(VALIDATE_FLOOR, Ordering::Relaxed);
    }

    /// Builds the final serializable summary.
    #[must_use]
    pub fn finish(&self, cause: ExecutionTerminalCause) -> ExecutionSummary {
        self.finish_at(Instant::now(), cause)
    }

    pub(crate) fn snapshot_at(&self, now: Instant) -> ExecutionSnapshot {
        let elapsed = now.checked_duration_since(self.started).unwrap_or_default();
        let model_calls = self.model_calls.load(Ordering::Relaxed);
        let tool_calls = self.tool_calls.load(Ordering::Relaxed);
        let Some(total) = self.total else {
            return ExecutionSnapshot {
                elapsed_ms: duration_ms(elapsed),
                remaining_ms: None,
                phase: ExecutionPhase::Unbounded,
                work_cutoff_reached: false,
                hard_deadline_reached: false,
                model_calls,
                tool_calls,
            };
        };
        let bounded_elapsed = elapsed.min(total);
        ExecutionSnapshot {
            elapsed_ms: duration_ms(elapsed),
            remaining_ms: Some(duration_ms(total.saturating_sub(elapsed))),
            phase: effective_phase(
                bounded_elapsed,
                total,
                self.semantic_phase_floor.load(Ordering::Relaxed),
            ),
            work_cutoff_reached: elapsed >= percentage(total, 90),
            hard_deadline_reached: elapsed >= total,
            model_calls,
            tool_calls,
        }
    }

    pub(crate) fn finish_at(
        &self,
        now: Instant,
        cause: ExecutionTerminalCause,
    ) -> ExecutionSummary {
        let snapshot = self.snapshot_at(now);
        ExecutionSummary {
            budget_source: self.source,
            budget_limit_ms: self.total.map(duration_ms),
            started_at: self.started_at.clone(),
            deadline_at: self
                .total
                .and_then(|total| display_deadline(&self.started_at, total)),
            consumed_ms: snapshot.elapsed_ms,
            terminal_cause: cause,
            final_phase: snapshot.phase,
            model_calls: self.model_calls.load(Ordering::Relaxed),
            tool_calls: self.tool_calls.load(Ordering::Relaxed),
        }
    }
}

fn effective_phase(elapsed: Duration, total: Duration, semantic_floor: u8) -> ExecutionPhase {
    match phase_at(elapsed, total) {
        ExecutionPhase::Reserve => ExecutionPhase::Reserve,
        ExecutionPhase::Validate => ExecutionPhase::Validate,
        ExecutionPhase::Implement if semantic_floor < VALIDATE_FLOOR => ExecutionPhase::Implement,
        ExecutionPhase::Explore if semantic_floor == EXPLORE_FLOOR => ExecutionPhase::Explore,
        ExecutionPhase::Explore | ExecutionPhase::Implement if semantic_floor < VALIDATE_FLOOR => {
            ExecutionPhase::Implement
        }
        ExecutionPhase::Explore | ExecutionPhase::Implement => ExecutionPhase::Validate,
        ExecutionPhase::Unbounded => unreachable!("time phases are always bounded"),
    }
}

fn phase_at(elapsed: Duration, total: Duration) -> ExecutionPhase {
    if elapsed >= percentage(total, 90) {
        ExecutionPhase::Reserve
    } else if elapsed >= percentage(total, 60) {
        ExecutionPhase::Validate
    } else if elapsed >= percentage(total, 30) {
        ExecutionPhase::Implement
    } else {
        ExecutionPhase::Explore
    }
}

fn percentage(total: Duration, percent: u32) -> Duration {
    let nanos = total.as_nanos().saturating_mul(u128::from(percent)) / 100;
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

fn duration_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn utc_now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn display_deadline(started_at: &str, total: Duration) -> Option<String> {
    let started = chrono::DateTime::parse_from_rfc3339(started_at).ok()?;
    let total = chrono::Duration::from_std(total).ok()?;
    Some(
        (started + total)
            .with_timezone(&chrono::Utc)
            .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controller(total: Option<Duration>) -> ExecutionController {
        let started = Instant::now();
        ExecutionController {
            provider_turn_id: uuid::Uuid::new_v4().to_string(),
            started,
            started_at: "2026-07-12T00:00:00.000Z".to_string(),
            total,
            source: total.map_or(ExecutionBudgetSource::InteractiveUnbounded, |_| {
                ExecutionBudgetSource::ConfiguredRoot
            }),
            semantic_phase_floor: Arc::new(AtomicU8::new(EXPLORE_FLOOR)),
            model_calls: AtomicU32::new(0),
            tool_calls: AtomicU32::new(0),
        }
    }

    #[test]
    fn bounded_phase_boundaries_and_cutoffs_are_exact() {
        let controller = controller(Some(Duration::from_secs(100)));
        for (seconds, phase, cutoff, deadline) in [
            (29, ExecutionPhase::Explore, false, false),
            (30, ExecutionPhase::Implement, false, false),
            (60, ExecutionPhase::Validate, false, false),
            (90, ExecutionPhase::Reserve, true, false),
            (100, ExecutionPhase::Reserve, true, true),
            (120, ExecutionPhase::Reserve, true, true),
        ] {
            let snapshot =
                controller.snapshot_at(controller.started + Duration::from_secs(seconds));
            assert_eq!(snapshot.phase, phase);
            assert_eq!(snapshot.work_cutoff_reached, cutoff);
            assert_eq!(snapshot.hard_deadline_reached, deadline);
        }
    }

    #[test]
    fn semantic_phase_promotions_are_early_and_monotonic() {
        let controller = controller(Some(Duration::from_secs(100)));
        let early = controller.started + Duration::from_secs(5);

        assert_eq!(controller.snapshot_at(early).phase, ExecutionPhase::Explore);
        controller.promote_to_implement();
        assert_eq!(
            controller.snapshot_at(early).phase,
            ExecutionPhase::Implement
        );
        controller.promote_to_validate();
        assert_eq!(
            controller.snapshot_at(early).phase,
            ExecutionPhase::Validate
        );
        controller.promote_to_implement();
        assert_eq!(
            controller.snapshot_at(early).phase,
            ExecutionPhase::Validate
        );
    }

    #[test]
    fn semantic_phase_floor_is_shared_across_related_window_runs() {
        let window = ExecutionWindow::new(
            Duration::from_secs(100),
            ExecutionBudgetSource::ConfiguredRoot,
        );
        let primary = ExecutionController::new(Some(&window));
        primary.promote_to_validate();

        let continuation = ExecutionController::new(Some(&window.clone()));
        let early = continuation.started + Duration::from_secs(5);
        assert_eq!(
            continuation.snapshot_at(early).phase,
            ExecutionPhase::Validate
        );
    }

    #[test]
    fn semantic_floor_never_enters_reserve_and_time_reserve_dominates() {
        let controller = controller(Some(Duration::from_secs(100)));
        controller.promote_to_validate();

        assert_eq!(
            controller
                .snapshot_at(controller.started + Duration::from_secs(89))
                .phase,
            ExecutionPhase::Validate
        );
        assert_eq!(
            controller
                .snapshot_at(controller.started + Duration::from_secs(90))
                .phase,
            ExecutionPhase::Reserve
        );
    }

    #[tokio::test(start_paused = true)]
    async fn execution_window_reports_time_to_work_cutoff() {
        let window = ExecutionWindow::new(
            Duration::from_secs(100),
            ExecutionBudgetSource::ConfiguredRoot,
        );

        assert_eq!(window.work_remaining(), Duration::from_secs(90));
        tokio::time::advance(Duration::from_secs(65)).await;
        assert_eq!(window.work_remaining(), Duration::from_secs(25));
        tokio::time::advance(Duration::from_secs(25)).await;
        assert_eq!(window.work_remaining(), Duration::ZERO);
        assert_eq!(window.remaining(), Duration::from_secs(10));
    }

    #[test]
    fn bounded_snapshot_saturates_remaining_and_preserves_consumed_time() {
        let controller = controller(Some(Duration::from_secs(10)));
        let snapshot = controller.snapshot_at(controller.started + Duration::from_secs(12));

        assert_eq!(snapshot.elapsed_ms, 12_000);
        assert_eq!(snapshot.remaining_ms, Some(0));
    }

    #[tokio::test(start_paused = true)]
    async fn controller_uses_tokio_time_for_deterministic_elapsed_time() {
        let controller = ExecutionController::new(None);

        tokio::time::advance(Duration::from_secs(7)).await;

        let snapshot = controller.snapshot();
        assert_eq!(snapshot.elapsed_ms, 7_000);
        assert_eq!(snapshot.phase, ExecutionPhase::Unbounded);
    }

    #[test]
    fn unbounded_snapshot_has_no_cutoff_or_remaining_time() {
        let controller = controller(None);
        controller.promote_to_validate();
        let snapshot = controller.snapshot_at(controller.started + Duration::from_secs(500));

        assert_eq!(snapshot.remaining_ms, None);
        assert_eq!(snapshot.phase, ExecutionPhase::Unbounded);
        assert!(!snapshot.work_cutoff_reached);
        assert!(!snapshot.hard_deadline_reached);
    }

    #[test]
    fn provider_turn_id_is_stable_within_a_run_and_fresh_between_runs() {
        let first = ExecutionController::new(None);
        let first_id = first.provider_turn_id().to_string();

        assert_eq!(first.provider_turn_id(), first_id);
        assert_ne!(
            first.provider_turn_id(),
            ExecutionController::new(None).provider_turn_id()
        );
    }

    #[test]
    fn summary_uses_shared_absolute_window_and_counts() {
        let controller = controller(Some(Duration::from_secs(100)));
        controller.record_model_call();
        controller.record_tool_calls(3);
        let summary = controller.finish_at(
            controller.started + Duration::from_secs(45),
            ExecutionTerminalCause::Completed,
        );

        assert_eq!(summary.consumed_ms, 45_000);
        assert_eq!(summary.final_phase, ExecutionPhase::Implement);
        assert_eq!(summary.model_calls, 1);
        assert_eq!(summary.tool_calls, 3);
        assert_eq!(
            summary.deadline_at.as_deref(),
            Some("2026-07-12T00:01:40.000Z")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn runner_grants_are_absolute_and_retry_admission_is_conservative() {
        let controller = controller(Some(Duration::from_secs(100)));

        let ordinary = controller.provider_grant(false).expect("ordinary grant");
        let finalization = controller.provider_grant(true).expect("finalization grant");
        let tool = controller.tool_grant(false).expect("tool grant");
        let terminal_tool = controller.tool_grant(true).expect("terminal tool grant");

        assert_eq!(ordinary.boundary, ExecutionBoundary::WorkCutoff);
        assert_eq!(
            ordinary.deadline,
            controller.started + Duration::from_secs(90)
        );
        assert_eq!(terminal_tool, finalization);

        assert_eq!(finalization.boundary, ExecutionBoundary::HardDeadline);
        assert_eq!(
            finalization.deadline,
            controller.started + Duration::from_secs(100)
        );
        assert!(tool.deadline < ordinary.deadline);

        tokio::time::advance(Duration::from_secs(84)).await;
        assert!(!controller.retry_fits(false, Duration::from_secs(2)));
        assert!(controller.retry_fits(true, Duration::from_secs(2)));
    }

    #[tokio::test(start_paused = true)]
    async fn checkpoint_admission_requires_useful_time_before_work_cutoff() {
        let controller = controller(Some(Duration::from_secs(100)));

        tokio::time::advance(Duration::from_secs(84)).await;
        assert!(matches!(
            controller.checkpoint_grant(),
            CheckpointAdmission::Granted(_)
        ));

        tokio::time::advance(Duration::from_secs(2)).await;
        assert_eq!(
            controller.checkpoint_grant(),
            CheckpointAdmission::InsufficientTime
        );

        assert_eq!(
            ExecutionController::new(None).checkpoint_grant(),
            CheckpointAdmission::Unbounded
        );
    }
}
