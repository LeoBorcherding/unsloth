//! Shared vocabulary and lifecycle state for persistent goal execution.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(transparent)]
pub struct GoalId(String);

impl GoalId {
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(transparent)]
pub struct GoalDuration(u64);

impl GoalDuration {
    #[must_use]
    pub const fn from_seconds(seconds: u64) -> Option<Self> {
        if seconds == 0 {
            None
        } else {
            Some(Self(seconds))
        }
    }

    #[must_use]
    pub const fn seconds(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn as_duration(self) -> Duration {
        Duration::from_secs(self.0)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GoalPhase {
    Active,
    Checking,
    Paused,
    Blocked,
    Complete,
    Cleared,
}

impl GoalPhase {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Complete | Self::Cleared)
    }

    #[must_use]
    pub const fn is_running(self) -> bool {
        matches!(self, Self::Active | Self::Checking)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GoalCause {
    Started,
    Edited,
    Resumed,
    NaturalContinuation,
    Checking,
    CheckRejected,
    CheckAccepted,
    UserPaused,
    UserInput,
    Manual,
    TimeLimit,

    RuntimeFailure,
    Restart,
    Blocked,
    CompletionCheckUnavailable,
    CompletionCheckInterrupted,
    Cleared,
}

/// The exact user-facing answer submitted for goal verification.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GoalDeliverable {
    /// Select an existing assistant message, counting backwards from the
    /// assistant message that called `finish_goal` (zero selects that message).
    ExistingAssistant { messages_back: u32 },
    /// Hold this answer until acceptance; then publish it verbatim once.
    FinalAnswer { text: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalCompletionProposal {
    pub outcome: String,
    pub verification: String,
    /// Unselected answers remain readable but require a new completion proposal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deliverable: Option<GoalDeliverable>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalCompletion {
    pub outcome: String,
    pub verification: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalRecord {
    pub id: GoalId,
    pub revision: u64,
    pub objective: String,
    pub phase: GoalPhase,
    pub cause: GoalCause,
    pub reason: Option<String>,
    /// Latest completion-check gap, retained until the objective changes or completes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_feedback: Option<String>,
    pub work_rounds_started: u32,
    pub proposal: Option<GoalCompletionProposal>,
    pub completion: Option<GoalCompletion>,
    pub requested_duration: Option<GoalDuration>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalChange {
    pub goal: GoalRecord,
}

#[derive(Debug, Default)]
struct GoalControllerState {
    record: Option<GoalRecord>,
    pending: Vec<GoalChange>,
}

#[derive(Debug, Clone, Default)]
pub struct GoalController(Arc<Mutex<GoalControllerState>>);

impl GoalController {
    #[must_use]
    pub fn new(record: GoalRecord) -> Self {
        let change = GoalChange {
            goal: record.clone(),
        };
        Self(Arc::new(Mutex::new(GoalControllerState {
            record: Some(record),
            pending: vec![change],
        })))
    }

    #[must_use]
    pub fn restored(record: GoalRecord) -> Self {
        Self(Arc::new(Mutex::new(GoalControllerState {
            record: Some(record),
            pending: Vec::new(),
        })))
    }

    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics if the goal controller mutex is poisoned.
    pub fn snapshot(&self) -> Option<GoalRecord> {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .record
            .clone()
    }

    ///
    /// # Errors
    ///
    /// Returns an error if goal state is unavailable, the revision is stale, or `mutate` rejects the proposed change.
    ///
    /// # Panics
    ///
    /// Panics if the goal controller mutex is poisoned.
    pub fn change(
        &self,
        expected_revision: u64,
        mutate: impl FnOnce(&mut GoalRecord) -> Result<(), String>,
    ) -> Result<GoalRecord, String> {
        let mut state = self.0.lock().expect("goal controller mutex poisoned");
        let current = state
            .record
            .as_ref()
            .ok_or_else(|| "goal state is unavailable".to_string())?;
        if current.revision != expected_revision {
            return Err(format!(
                "stale goal revision {expected_revision}; current revision is {}",
                current.revision
            ));
        }
        let mut snapshot = current.clone();
        mutate(&mut snapshot)?;
        snapshot.revision = snapshot.revision.saturating_add(1);
        state.record = Some(snapshot.clone());
        state.pending.push(GoalChange {
            goal: snapshot.clone(),
        });
        Ok(snapshot)
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or a goal that is not active.
    pub fn start_round(&self, expected_revision: u64) -> Result<GoalRecord, String> {
        self.change(expected_revision, |record| {
            if record.phase != GoalPhase::Active {
                return Err("Only an active goal can start another work round".to_string());
            }
            record.work_rounds_started = record.work_rounds_started.saturating_add(1);
            record.cause = GoalCause::NaturalContinuation;
            record.reason = None;
            Ok(())
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or a terminal goal.
    pub fn edit(&self, expected_revision: u64, objective: String) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if record.phase.is_terminal() {
                return Err("A terminal goal cannot be edited".to_string());
            }
            let remains_stopped = matches!(record.phase, GoalPhase::Paused | GoalPhase::Blocked);
            record.objective = objective;
            record.check_feedback = None;
            if !remains_stopped {
                record.phase = GoalPhase::Active;
                record.reason = None;
            }
            record.cause = GoalCause::Edited;
            record.proposal = None;
            record.completion = None;
            Ok(())
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or a goal that is neither active nor checking.
    pub fn pause(
        &self,
        expected_revision: u64,
        cause: GoalCause,
        reason: Option<String>,
    ) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if !record.phase.is_running() {
                return Err("Only active or checking goals can be paused".to_string());
            }
            record.phase = GoalPhase::Paused;
            record.cause = cause;
            record.reason = reason;
            Ok(())
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or a goal that is not active.
    pub fn block(&self, expected_revision: u64, reason: String) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if record.phase != GoalPhase::Active {
                return Err("Only an active goal can be blocked".to_string());
            }
            record.phase = GoalPhase::Blocked;
            record.cause = GoalCause::Blocked;
            record.reason = Some(reason);
            Ok(())
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or a goal that is neither paused nor blocked.
    pub fn resume(
        &self,
        expected_revision: u64,
        duration: Option<GoalDuration>,
    ) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if !matches!(record.phase, GoalPhase::Paused | GoalPhase::Blocked) {
                return Err("Only a paused or blocked goal can be resumed".to_string());
            }
            record.phase = if record.proposal.is_some() {
                GoalPhase::Checking
            } else {
                GoalPhase::Active
            };
            record.cause = GoalCause::Resumed;
            record.reason = None;
            record.requested_duration = duration;
            Ok(())
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or a goal that is not active.
    pub fn propose(
        &self,
        expected_revision: u64,
        proposal: GoalCompletionProposal,
    ) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if record.phase != GoalPhase::Active {
                return Err("finish_goal requires an active goal".to_string());
            }
            record.phase = GoalPhase::Checking;
            record.cause = GoalCause::Checking;
            record.reason = None;
            record.proposal = Some(proposal);
            record.completion = None;
            Ok(())
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or a goal without a checking phase and completion proposal.
    pub fn accept(&self, expected_revision: u64) -> Result<GoalRecord, String> {
        self.change(expected_revision, |record| {
            if record.phase != GoalPhase::Checking {
                return Err("Only a checking goal can be accepted".to_string());
            }
            let proposal = record
                .proposal
                .clone()
                .ok_or_else(|| "Completion proposal is unavailable".to_string())?;
            if proposal.deliverable.is_none() {
                return Err("Completion deliverable is unavailable".to_string());
            }
            record.phase = GoalPhase::Complete;
            record.cause = GoalCause::CheckAccepted;
            record.check_feedback = None;
            record.reason = None;
            record.completion = Some(GoalCompletion {
                outcome: proposal.outcome,
                verification: proposal.verification,
            });
            Ok(())
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or a goal that is not checking.
    pub fn retry(&self, expected_revision: u64, reason: String) -> Result<GoalRecord, String> {
        self.change(expected_revision, move |record| {
            if record.phase != GoalPhase::Checking {
                return Err("Only a checking goal can return to work".to_string());
            }
            record.phase = GoalPhase::Active;
            record.cause = GoalCause::CheckRejected;
            record.check_feedback = Some(reason.clone());
            record.reason = Some(reason);
            record.proposal = None;
            Ok(())
        })
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, a stale revision, or an already cleared goal.
    pub fn clear(&self, expected_revision: u64) -> Result<GoalRecord, String> {
        self.change(expected_revision, |record| {
            if record.phase == GoalPhase::Cleared {
                return Err("Goal is already cleared".to_string());
            }
            record.phase = GoalPhase::Cleared;
            record.cause = GoalCause::Cleared;
            record.check_feedback = None;
            record.reason = None;
            record.proposal = None;

            record.completion = None;
            Ok(())
        })
    }

    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics if the goal controller mutex is poisoned.
    pub fn pending_changes(&self) -> Vec<GoalChange> {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .pending
            .clone()
    }

    ///
    /// # Errors
    ///
    /// Returns an error for unavailable state, an unrelated stale revision, or a
    /// rollback with a different goal identity or non-earlier revision. A clear
    /// following an unpersisted acceptance is preserved while acceptance is removed.
    ///
    /// # Panics
    ///
    /// Panics if the goal controller mutex is poisoned.
    pub fn rollback_unpersisted(
        &self,
        expected_revision: u64,
        restored: GoalRecord,
    ) -> Result<GoalRecord, String> {
        let mut state = self.0.lock().expect("goal controller mutex poisoned");
        let current = state
            .record
            .as_ref()
            .ok_or_else(|| "goal state is unavailable".to_string())?;
        if current.id != restored.id || restored.revision >= expected_revision {
            return Err("Goal rollback does not match the unpersisted transition".to_string());
        }

        // Clear is the only lifecycle successor to acceptance. A failed write
        // must discard that acceptance without undoing the independent clear.
        if current.revision > expected_revision
            && current.phase == GoalPhase::Cleared
            && restored.phase == GoalPhase::Checking
            && state.pending.iter().any(|change| {
                change.goal.revision == expected_revision
                    && change.goal.phase == GoalPhase::Complete
            })
        {
            let cleared = current.clone();
            state
                .pending
                .retain(|change| change.goal.revision != expected_revision);
            return Ok(cleared);
        }

        if current.revision != expected_revision {
            return Err(format!(
                "stale goal revision {expected_revision}; current revision is {}",
                current.revision
            ));
        }
        state
            .pending
            .retain(|change| change.goal.revision <= restored.revision);
        state.record = Some(restored.clone());
        Ok(restored)
    }

    ///
    /// # Panics
    ///
    /// Panics if the goal controller mutex is poisoned.
    pub fn acknowledge_through(&self, revision: u64) {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .pending
            .retain(|change| change.goal.revision > revision);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalContext {
    pub id: GoalId,
    pub duration: Option<GoalDuration>,
    #[serde(skip)]
    pub controller: GoalController,
}

impl GoalContext {
    #[must_use]
    pub fn new(id: GoalId, duration: Option<GoalDuration>) -> Self {
        Self {
            id,
            duration,
            controller: GoalController::default(),
        }
    }

    #[must_use]
    pub fn with_controller(
        id: GoalId,
        duration: Option<GoalDuration>,
        controller: GoalController,
    ) -> Self {
        Self {
            id,
            duration,
            controller,
        }
    }
}

impl PartialEq for GoalContext {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.duration == other.duration
    }
}

impl Eq for GoalContext {}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> GoalRecord {
        GoalRecord {
            id: GoalId::new("goal-test"),
            revision: 1,
            objective: "deliver".to_string(),
            phase: GoalPhase::Active,
            cause: GoalCause::Started,
            reason: None,
            check_feedback: None,
            work_rounds_started: 1,
            proposal: None,
            completion: None,
            requested_duration: None,
        }
    }

    #[test]
    fn proposal_requires_independent_acceptance() {
        let controller = GoalController::new(record());
        let checking = controller
            .propose(
                1,
                GoalCompletionProposal {
                    outcome: "done".to_string(),
                    verification: "tests passed".to_string(),
                    deliverable: Some(GoalDeliverable::FinalAnswer {
                        text: "done".into(),
                    }),
                },
            )
            .unwrap();
        assert_eq!(checking.phase, GoalPhase::Checking);
        assert!(checking.completion.is_none());

        let complete = controller.accept(checking.revision).unwrap();
        assert_eq!(complete.phase, GoalPhase::Complete);
        assert_eq!(complete.completion.unwrap().outcome, "done");
    }

    #[test]
    fn stale_verdict_cannot_override_an_edit() {
        let controller = GoalController::new(record());
        let checking = controller
            .propose(
                1,
                GoalCompletionProposal {
                    outcome: "done".to_string(),
                    verification: "tests passed".to_string(),
                    deliverable: Some(GoalDeliverable::FinalAnswer {
                        text: "done".into(),
                    }),
                },
            )
            .unwrap();
        controller
            .edit(checking.revision, "deliver safely".to_string())
            .unwrap();
        assert!(controller.accept(checking.revision).is_err());
        assert_eq!(controller.snapshot().unwrap().phase, GoalPhase::Active);
    }

    #[test]
    fn editing_stopped_goals_requires_an_explicit_resume() {
        for phase in [GoalPhase::Paused, GoalPhase::Blocked] {
            let mut stopped = record();
            stopped.phase = phase;
            stopped.reason = Some("waiting for user".to_string());
            let controller = GoalController::new(stopped);

            let edited = controller.edit(1, "deliver safely".to_string()).unwrap();

            assert_eq!(edited.phase, phase);
            assert_eq!(edited.reason.as_deref(), Some("waiting for user"));
            assert!(controller.resume(edited.revision, None).is_ok());
        }
    }
    #[test]
    fn unpersisted_terminal_transition_rolls_back_to_the_durable_record() {
        let controller = GoalController::new(record());
        let checking = controller
            .propose(
                1,
                GoalCompletionProposal {
                    outcome: "done".to_string(),
                    verification: "tests passed".to_string(),
                    deliverable: Some(GoalDeliverable::FinalAnswer {
                        text: "done".into(),
                    }),
                },
            )
            .unwrap();
        controller.acknowledge_through(checking.revision);
        let complete = controller.accept(checking.revision).unwrap();

        let restored = controller
            .rollback_unpersisted(complete.revision, checking.clone())
            .unwrap();

        assert_eq!(restored, checking);
        assert_eq!(controller.snapshot().unwrap().phase, GoalPhase::Checking);
        assert!(controller.pending_changes().is_empty());
    }
    #[test]
    fn failed_acceptance_preserves_a_concurrent_clear_without_pending_completion() {
        let controller = GoalController::new(record());
        let checking = controller
            .propose(
                1,
                GoalCompletionProposal {
                    outcome: "done".into(),
                    verification: "checked".into(),
                    deliverable: Some(GoalDeliverable::FinalAnswer { text: "ABC".into() }),
                },
            )
            .unwrap();
        controller.acknowledge_through(checking.revision);
        let complete = controller.accept(checking.revision).unwrap();
        let cleared = controller.clear(complete.revision).unwrap();
        assert_eq!(
            controller
                .rollback_unpersisted(complete.revision, checking)
                .unwrap(),
            cleared
        );
        assert_eq!(controller.snapshot().unwrap(), cleared);
        assert_eq!(
            controller.pending_changes(),
            vec![GoalChange { goal: cleared }]
        );
    }

    #[test]
    fn check_feedback_survives_rounds_and_restoration_until_completion() {
        let controller = GoalController::new(record());
        let proposal = GoalCompletionProposal {
            outcome: "implemented".into(),
            verification: "tested".into(),
            deliverable: Some(GoalDeliverable::FinalAnswer {
                text: "done".into(),
            }),
        };
        let checking = controller.propose(1, proposal.clone()).unwrap();
        let retry = controller
            .retry(checking.revision, "Verify the real entry point".into())
            .unwrap();
        let round = controller.start_round(retry.revision).unwrap();
        assert!(round.reason.is_none());
        assert_eq!(
            round.check_feedback.as_deref(),
            Some("Verify the real entry point")
        );
        let encoded = serde_json::to_value(&round).unwrap();
        assert_eq!(encoded["checkFeedback"], "Verify the real entry point");
        let restored = GoalController::restored(serde_json::from_value(encoded).unwrap());
        let paused = restored
            .pause(round.revision, GoalCause::Restart, None)
            .unwrap();
        let resumed = restored.resume(paused.revision, None).unwrap();
        let checking = restored.propose(resumed.revision, proposal).unwrap();
        assert_eq!(checking.check_feedback, round.check_feedback);
        assert!(
            restored
                .accept(checking.revision)
                .unwrap()
                .check_feedback
                .is_none()
        );
    }

    #[test]
    fn feedback_defaults_absent_and_is_cleared_by_objective_replacement_or_clear() {
        let encoded = serde_json::to_value(record()).unwrap();
        assert!(encoded.get("checkFeedback").is_none());
        assert!(
            serde_json::from_value::<GoalRecord>(encoded)
                .unwrap()
                .check_feedback
                .is_none()
        );
        let mut old = record();
        old.check_feedback = Some("Old objective gap".into());
        let controller = GoalController::new(old.clone());
        assert!(
            controller
                .edit(1, "New objective".into())
                .unwrap()
                .check_feedback
                .is_none()
        );
        let controller = GoalController::new(old);
        assert!(controller.clear(1).unwrap().check_feedback.is_none());
    }
}
