//! Immutable assignment and worker-attempt lineage for delegated work.

use std::collections::{BTreeSet, HashMap};

use mimir_types::{
    DelegationAttemptRecord, DelegationAttemptRef, DelegationAttemptStatus,
    DelegationOperationKind, DelegationStep, SubagentBrief, SubagentReport, Usage,
};

use serde::Deserialize;

use super::runs::SubagentStatus;

fn durable_status(status: SubagentStatus) -> DelegationAttemptStatus {
    match status {
        SubagentStatus::Queued => DelegationAttemptStatus::Queued,
        SubagentStatus::Running => DelegationAttemptStatus::Running,
        SubagentStatus::Completed => DelegationAttemptStatus::Completed,
        SubagentStatus::Failed => DelegationAttemptStatus::Failed,
        SubagentStatus::Deadline => DelegationAttemptStatus::Deadline,
        SubagentStatus::Stopped => DelegationAttemptStatus::Stopped,
        SubagentStatus::Interrupted => DelegationAttemptStatus::Interrupted,
    }
}

fn runtime_status(status: DelegationAttemptStatus) -> SubagentStatus {
    match status {
        DelegationAttemptStatus::Queued => SubagentStatus::Queued,
        DelegationAttemptStatus::Running => SubagentStatus::Running,
        DelegationAttemptStatus::Completed => SubagentStatus::Completed,
        DelegationAttemptStatus::Failed => SubagentStatus::Failed,
        DelegationAttemptStatus::Deadline => SubagentStatus::Deadline,
        DelegationAttemptStatus::Stopped => SubagentStatus::Stopped,
        DelegationAttemptStatus::Interrupted => SubagentStatus::Interrupted,
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DelegationOperation {
    Launch,
    Continue { worker: String },
    Replace { worker: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct DeliveryStep {
    pub(crate) index: usize,
    pub(crate) title: String,
}

impl DeliveryStep {
    pub(crate) fn new(index: usize, title: String) -> Result<Self, String> {
        if index == 0 {
            return Err("step.index must be 1 or greater".to_string());
        }
        let title = if title.trim().len() == title.len() {
            title
        } else {
            title.trim().to_owned()
        };
        if title.is_empty() {
            return Err("step.title must not be empty".to_string());
        }
        Ok(Self { index, title })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub(crate) struct DelegationRelations {
    #[serde(default)]
    pub(crate) step: Option<DeliveryStep>,
    #[serde(default)]
    pub(crate) reviews: Option<String>,

    #[serde(default)]
    pub(crate) depends_on: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AttemptHandoff {
    pub(crate) assignment_id: String,
    pub(crate) attempt: u32,
    pub(crate) operation: DelegationOperation,
    pub(crate) predecessor: Option<DelegationAttemptRef>,
    pub(crate) step: Option<DeliveryStep>,
    pub(crate) reviews: Option<DelegationAttemptRef>,
    pub(crate) depends_on: Vec<DelegationAttemptRef>,
}

#[derive(Debug, Clone)]
pub(crate) struct AttemptRecord {
    pub(crate) handoff: AttemptHandoff,
    pub(crate) worker: String,
    pub(crate) agent: String,
    pub(crate) brief: SubagentBrief,

    pub(crate) description: String,
    pub(crate) status: SubagentStatus,
    pub(crate) report: Option<SubagentReport>,

    pub(crate) result: Option<String>,
    pub(crate) changed_files: Vec<String>,
    pub(crate) usage: Usage,
    pub(crate) error: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct DelegationAttemptSnapshot {
    pub(crate) reference: DelegationAttemptRef,
    pub(crate) agent: String,
    pub(crate) description: String,
    pub(crate) brief: SubagentBrief,
    pub(crate) status: SubagentStatus,
    pub(crate) report: Option<SubagentReport>,
    pub(crate) result: Option<String>,
    pub(crate) changed_files: Vec<String>,
    pub(crate) error: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct AssignmentRecord {
    pub(crate) id: String,
    pub(crate) attempts: Vec<AttemptRecord>,
}

pub(super) const MAX_DEPENDENCIES: usize = 32;

#[derive(Debug, Default)]
pub(crate) struct AssignmentLedger {
    assignments: HashMap<String, AssignmentRecord>,
    worker_assignments: HashMap<String, String>,
}

impl AssignmentLedger {
    pub(crate) fn begin(
        &mut self,
        worker: &str,
        agent: &str,
        description: &str,
        brief: &SubagentBrief,
        operation: DelegationOperation,
        relations: DelegationRelations,
    ) -> Result<AttemptHandoff, String> {
        let step = relations
            .step
            .map(|step| DeliveryStep::new(step.index, step.title))
            .transpose()?;
        if relations.depends_on.len() > MAX_DEPENDENCIES {
            return Err(format!(
                "An attempt may depend on at most {MAX_DEPENDENCIES} subagents"
            ));
        }
        let unique_dependencies = relations.depends_on.iter().collect::<BTreeSet<_>>();
        if unique_dependencies.len() != relations.depends_on.len() {
            return Err("depends_on must not contain duplicate handles".to_string());
        }
        if !matches!(operation, DelegationOperation::Launch) && relations.reviews.is_some() {
            return Err("reviews is valid only for a fresh launch assignment".to_string());
        }
        if let Some(reviewed_worker) = relations.reviews.as_deref()
            && relations
                .depends_on
                .iter()
                .any(|dependency| dependency == reviewed_worker)
        {
            return Err("A review target must not also appear in depends_on".to_string());
        }

        let mut dependencies = Vec::with_capacity(relations.depends_on.len());
        for dependency in &relations.depends_on {
            if dependency == worker {
                return Err("An attempt cannot depend on its own worker handle".to_string());
            }
            dependencies.push(self.require_known_dependency(dependency)?);
        }
        let requested_review = relations
            .reviews
            .as_deref()
            .map(|worker| self.require_completed(worker, "review target"))
            .transpose()?;

        let (assignment_id, predecessor, reviews) = match &operation {
            DelegationOperation::Launch => (new_assignment_id(), None, requested_review),
            DelegationOperation::Continue { worker: previous }
            | DelegationOperation::Replace { worker: previous } => {
                let previous_attempt = self.relation_attempt(previous, "predecessor")?;
                (
                    previous_attempt.handoff.assignment_id.clone(),
                    Some(attempt_reference(previous_attempt)),
                    previous_attempt.handoff.reviews.clone(),
                )
            }
        };
        let assignment = self
            .assignments
            .entry(assignment_id.clone())
            .or_insert_with(|| AssignmentRecord {
                id: assignment_id.clone(),
                attempts: Vec::new(),
            });
        if let Some(active) = assignment.attempts.last()
            && !active.status.is_terminal()
        {
            return Err(format!(
                "Assignment '{}' already has a queued or running attempt on worker '{}'",
                assignment.id, active.worker
            ));
        }
        let attempt = u32::try_from(assignment.attempts.len())
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        let handoff = AttemptHandoff {
            assignment_id: assignment_id.clone(),
            attempt,
            operation,
            predecessor,
            step,
            reviews,
            depends_on: dependencies,
        };
        assignment.attempts.push(AttemptRecord {
            handoff: handoff.clone(),
            worker: worker.to_string(),
            agent: agent.to_string(),
            brief: brief.clone(),
            description: description.to_string(),
            status: SubagentStatus::Queued,
            report: None,
            result: None,
            changed_files: Vec::new(),
            usage: Usage::default(),
            error: None,
        });
        self.worker_assignments
            .insert(worker.to_string(), assignment_id);
        Ok(handoff)
    }

    pub(crate) fn set_status(&mut self, worker: &str, status: SubagentStatus) {
        if let Some(attempt) = self.current_attempt_mut(worker) {
            attempt.status = status;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
    )]
    pub(crate) fn finish(
        &mut self,
        worker: &str,
        status: SubagentStatus,
        report: Option<SubagentReport>,

        result: Option<String>,
        changed_files: Vec<String>,
        usage: Usage,
        error: Option<String>,
    ) {
        if let Some(attempt) = self.current_attempt_mut(worker) {
            attempt.status = status;
            attempt.report = report;

            attempt.result = result;
            attempt.changed_files = changed_files;
            attempt.usage = usage;
            attempt.error = error;
        }
    }

    pub(crate) fn durable(&self, worker: &str) -> Option<DelegationAttemptRecord> {
        let attempt = self.current_attempt(worker)?;
        Some(DelegationAttemptRecord {
            assignment_id: attempt.handoff.assignment_id.clone(),
            attempt: attempt.handoff.attempt,
            worker_id: attempt.worker.clone(),
            agent: attempt.agent.clone(),
            description: attempt.description.clone(),
            brief: attempt.brief.clone(),
            operation: match attempt.handoff.operation {
                DelegationOperation::Launch => DelegationOperationKind::Launch,
                DelegationOperation::Continue { .. } => DelegationOperationKind::Continue,
                DelegationOperation::Replace { .. } => DelegationOperationKind::Replace,
            },
            predecessor: attempt.handoff.predecessor.clone(),
            step: attempt.handoff.step.as_ref().map(|step| DelegationStep {
                index: step.index,
                title: step.title.clone(),
            }),
            reviews: attempt.handoff.reviews.clone(),
            depends_on: attempt.handoff.depends_on.clone(),
            status: durable_status(attempt.status),
            report: attempt.report.clone(),

            result: attempt.result.clone(),
            changed_files: attempt.changed_files.clone(),
            usage: attempt.usage.clone(),
            error: attempt.error.clone(),
        })
    }

    pub(crate) fn restore(&mut self, records: Vec<DelegationAttemptRecord>) {
        self.clear();
        for record in records {
            let predecessor = record.predecessor.clone();
            let predecessor_worker = predecessor
                .as_ref()
                .map(|reference| reference.worker_id.clone())
                .unwrap_or_default();
            let operation = match record.operation {
                DelegationOperationKind::Launch => DelegationOperation::Launch,
                DelegationOperationKind::Continue => DelegationOperation::Continue {
                    worker: predecessor_worker.clone(),
                },
                DelegationOperationKind::Replace => DelegationOperation::Replace {
                    worker: predecessor_worker,
                },
            };
            let handoff = AttemptHandoff {
                assignment_id: record.assignment_id.clone(),
                attempt: record.attempt,
                operation,
                predecessor,
                step: record.step.map(|step| DeliveryStep {
                    index: step.index,
                    title: step.title,
                }),
                reviews: record.reviews,
                depends_on: record.depends_on,
            };
            let attempt = AttemptRecord {
                handoff,
                worker: record.worker_id.clone(),
                agent: record.agent,
                brief: record.brief,

                description: record.description,
                status: runtime_status(record.status),
                report: record.report,

                result: record.result,
                changed_files: record.changed_files,
                usage: record.usage,
                error: record.error,
            };
            self.worker_assignments
                .insert(record.worker_id, record.assignment_id.clone());
            self.assignments
                .entry(record.assignment_id.clone())
                .or_insert_with(|| AssignmentRecord {
                    id: record.assignment_id,
                    attempts: Vec::new(),
                })
                .attempts
                .push(attempt);
        }
    }

    pub(crate) fn dependencies(&self, worker: &str) -> Vec<DelegationAttemptRef> {
        self.current_attempt(worker)
            .map(|attempt| attempt.handoff.depends_on.clone())
            .unwrap_or_default()
    }

    pub(crate) fn relation(
        &self,
        reference: &DelegationAttemptRef,
    ) -> Option<DelegationAttemptSnapshot> {
        self.attempt_by_reference(reference).map(attempt_snapshot)
    }

    pub(crate) fn current_snapshot(&self, worker: &str) -> Option<DelegationAttemptSnapshot> {
        self.current_attempt(worker).map(attempt_snapshot)
    }

    pub(crate) fn review_target(&self, worker: &str) -> Option<DelegationAttemptSnapshot> {
        let reference = self.current_attempt(worker)?.handoff.reviews.as_ref()?;
        self.relation(reference)
    }
    #[cfg(test)]
    pub(crate) fn assignment(&self, worker: &str) -> Option<AssignmentRecord> {
        self.assignments
            .get(self.worker_assignments.get(worker)?)
            .cloned()
    }

    pub(crate) fn clear(&mut self) {
        self.assignments.clear();
        self.worker_assignments.clear();
    }

    fn require_known_dependency(&self, worker: &str) -> Result<DelegationAttemptRef, String> {
        let attempt = self.relation_attempt(worker, "dependency")?;
        if attempt.status.is_terminal() && attempt.status != SubagentStatus::Completed {
            return Err(format!(
                "Dependency subagent '{worker}' already ended {} and cannot gate a new attempt",
                attempt.status.label()
            ));
        }
        Ok(attempt_reference(attempt))
    }

    fn require_completed(
        &self,
        worker: &str,
        relation: &str,
    ) -> Result<DelegationAttemptRef, String> {
        let attempt = self.relation_attempt(worker, relation)?;
        if attempt.status != SubagentStatus::Completed {
            return Err(format!(
                "The {relation} subagent '{worker}' must complete successfully before this attempt can start"
            ));
        }
        Ok(attempt_reference(attempt))
    }

    fn relation_attempt(&self, worker: &str, relation: &str) -> Result<&AttemptRecord, String> {
        let assignment_id = self
            .worker_assignments
            .get(worker)
            .ok_or_else(|| format!("Unknown {relation} subagent '{worker}'"))?;
        self.assignments
            .get(assignment_id)
            .and_then(|assignment| {
                assignment
                    .attempts
                    .iter()
                    .rev()
                    .find(|attempt| attempt.worker == worker)
            })
            .ok_or_else(|| format!("Missing attempt state for {relation} subagent '{worker}'"))
    }

    fn attempt_by_reference(&self, reference: &DelegationAttemptRef) -> Option<&AttemptRecord> {
        let assignment = self.worker_assignments.get(&reference.worker_id)?;
        self.assignments
            .get(assignment)?
            .attempts
            .iter()
            .find(|attempt| {
                attempt.worker == reference.worker_id
                    && attempt.handoff.attempt == reference.attempt
            })
    }

    fn current_attempt(&self, worker: &str) -> Option<&AttemptRecord> {
        let assignment = self.worker_assignments.get(worker)?;
        self.assignments
            .get(assignment)?
            .attempts
            .iter()
            .rev()
            .find(|attempt| attempt.worker == worker)
    }

    fn current_attempt_mut(&mut self, worker: &str) -> Option<&mut AttemptRecord> {
        let assignment = self.worker_assignments.get(worker)?.clone();
        self.assignments
            .get_mut(&assignment)?
            .attempts
            .iter_mut()
            .rev()
            .find(|attempt| attempt.worker == worker)
    }
}

fn attempt_reference(attempt: &AttemptRecord) -> DelegationAttemptRef {
    DelegationAttemptRef {
        worker_id: attempt.worker.clone(),
        attempt: attempt.handoff.attempt,
    }
}

fn attempt_snapshot(attempt: &AttemptRecord) -> DelegationAttemptSnapshot {
    DelegationAttemptSnapshot {
        reference: attempt_reference(attempt),
        agent: attempt.agent.clone(),
        description: attempt.description.clone(),
        brief: attempt.brief.clone(),
        status: attempt.status,
        report: attempt.report.clone(),
        result: attempt.result.clone(),
        changed_files: attempt.changed_files.clone(),
        error: attempt.error.clone(),
    }
}

fn new_assignment_id() -> String {
    format!("assignment-{}", mimir_memory::new_session_id())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brief(objective: &str) -> SubagentBrief {
        SubagentBrief {
            objective: objective.to_string(),
            scope: None,
            known_findings: Vec::new(),
            constraints: Vec::new(),
            acceptance_criteria: Vec::new(),
            verification: Vec::new(),
        }
    }

    fn complete(ledger: &mut AssignmentLedger, worker: &str, result: &str) {
        ledger.finish(
            worker,
            SubagentStatus::Completed,
            None,
            Some(result.to_string()),
            Vec::new(),
            Usage::default(),
            None,
        );
    }

    #[test]
    fn relation_validation_rejects_ambiguous_or_invalid_edges() {
        let mut ledger = AssignmentLedger::default();
        ledger
            .begin(
                "agent-target",
                "general-purpose",
                "Target",
                &brief("Target"),
                DelegationOperation::Launch,
                DelegationRelations::default(),
            )
            .unwrap();
        complete(&mut ledger, "agent-target", "target result");

        let duplicate = DelegationRelations {
            depends_on: vec!["agent-target".to_string(), "agent-target".to_string()],
            ..DelegationRelations::default()
        };
        assert_eq!(
            ledger
                .begin(
                    "agent-duplicate",
                    "explore",
                    "Duplicate",
                    &brief("Duplicate"),
                    DelegationOperation::Launch,
                    duplicate,
                )
                .unwrap_err(),
            "depends_on must not contain duplicate handles"
        );

        for operation in [
            DelegationOperation::Continue {
                worker: "agent-target".to_string(),
            },
            DelegationOperation::Replace {
                worker: "agent-target".to_string(),
            },
        ] {
            let relations = DelegationRelations {
                reviews: Some("agent-target".to_string()),
                ..DelegationRelations::default()
            };
            assert_eq!(
                ledger
                    .begin(
                        "agent-next",
                        "review",
                        "Invalid review",
                        &brief("Invalid review"),
                        operation,
                        relations,
                    )
                    .unwrap_err(),
                "reviews is valid only for a fresh launch assignment"
            );
        }

        let overlap = DelegationRelations {
            reviews: Some("agent-target".to_string()),
            depends_on: vec!["agent-target".to_string()],
            ..DelegationRelations::default()
        };
        assert_eq!(
            ledger
                .begin(
                    "agent-overlap",
                    "review",
                    "Overlapping review",
                    &brief("Overlapping review"),
                    DelegationOperation::Launch,
                    overlap,
                )
                .unwrap_err(),
            "A review target must not also appear in depends_on"
        );
    }

    #[test]
    fn dependency_and_review_edges_remain_bound_to_the_original_attempt() {
        let mut ledger = AssignmentLedger::default();
        ledger
            .begin(
                "agent-target",
                "general-purpose",
                "Target attempt one",
                &brief("Target attempt one"),
                DelegationOperation::Launch,
                DelegationRelations::default(),
            )
            .unwrap();
        complete(&mut ledger, "agent-target", "attempt-one-result");

        ledger
            .begin(
                "agent-dependent",
                "general-purpose",
                "Dependent",
                &brief("Dependent"),
                DelegationOperation::Launch,
                DelegationRelations {
                    depends_on: vec!["agent-target".to_string()],
                    ..DelegationRelations::default()
                },
            )
            .unwrap();
        ledger
            .begin(
                "agent-review",
                "review",
                "Review",
                &brief("Review"),
                DelegationOperation::Launch,
                DelegationRelations {
                    reviews: Some("agent-target".to_string()),
                    ..DelegationRelations::default()
                },
            )
            .unwrap();

        complete(&mut ledger, "agent-review", "review-attempt-one");

        ledger
            .begin(
                "agent-target",
                "general-purpose",
                "Target attempt two",
                &brief("Target attempt two"),
                DelegationOperation::Continue {
                    worker: "agent-target".to_string(),
                },
                DelegationRelations::default(),
            )
            .unwrap();
        complete(&mut ledger, "agent-target", "attempt-two-result");

        let dependency = ledger.dependencies("agent-dependent");
        assert_eq!(dependency[0].attempt, 1);
        assert_eq!(
            ledger.relation(&dependency[0]).unwrap().result.as_deref(),
            Some("attempt-one-result")
        );
        let review = ledger.review_target("agent-review").unwrap();
        assert_eq!(review.reference.attempt, 1);
        assert_eq!(review.result.as_deref(), Some("attempt-one-result"));
        assert_eq!(
            ledger
                .current_snapshot("agent-target")
                .unwrap()
                .result
                .as_deref(),
            Some("attempt-two-result")
        );
        let continued_review = ledger
            .begin(
                "agent-review",
                "review",
                "Continue review",
                &brief("Continue review"),
                DelegationOperation::Continue {
                    worker: "agent-review".to_string(),
                },
                DelegationRelations::default(),
            )
            .unwrap();
        assert_eq!(continued_review.reviews.as_ref().unwrap().attempt, 1);
        let inherited_target = ledger.review_target("agent-review").unwrap();
        assert_eq!(inherited_target.reference.attempt, 1);
        assert_eq!(
            inherited_target.result.as_deref(),
            Some("attempt-one-result")
        );
    }
}
