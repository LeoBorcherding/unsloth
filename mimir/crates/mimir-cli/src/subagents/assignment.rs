//! Immutable assignment and worker-attempt lineage for delegated work.

use std::collections::HashMap;

use cersei_types::{
    DelegationAttemptRecord, DelegationAttemptStatus, DelegationOperationKind, DelegationStep,
    SubagentBrief, SubagentReport, Usage,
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
        let title = title.trim().to_string();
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
    pub(crate) predecessor: Option<String>,
    pub(crate) step: Option<DeliveryStep>,
    pub(crate) reviews: Option<String>,

    pub(crate) depends_on: Vec<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct AttemptRecord {
    pub(crate) handoff: AttemptHandoff,
    pub(crate) worker: String,
    pub(crate) agent: String,
    pub(crate) brief: SubagentBrief,
    pub(crate) status: SubagentStatus,
    pub(crate) report: Option<SubagentReport>,

    pub(crate) result: Option<String>,
    pub(crate) changed_files: Vec<String>,
    pub(crate) usage: Usage,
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

        for dependency in &relations.depends_on {
            if dependency == worker {
                return Err("An attempt cannot depend on its own worker handle".to_string());
            }
            self.require_known_dependency(dependency)?;
        }
        if let Some(reviewed_worker) = relations.reviews.as_deref() {
            self.require_completed(reviewed_worker, "review target")?;
        }
        let (assignment_id, predecessor) = match &operation {
            DelegationOperation::Launch => (new_assignment_id(), None),
            DelegationOperation::Continue { worker: previous }
            | DelegationOperation::Replace { worker: previous } => {
                let assignment_id = self
                    .worker_assignments
                    .get(previous)
                    .cloned()
                    .ok_or_else(|| format!("Unknown predecessor subagent '{previous}'"))?;
                (assignment_id, Some(previous.clone()))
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
            reviews: relations.reviews,
            depends_on: relations.depends_on,
        };
        assignment.attempts.push(AttemptRecord {
            handoff: handoff.clone(),
            worker: worker.to_string(),
            agent: agent.to_string(),
            brief: brief.clone(),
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
            let operation = match record.operation {
                DelegationOperationKind::Launch => DelegationOperation::Launch,
                DelegationOperationKind::Continue => DelegationOperation::Continue {
                    worker: predecessor.clone().unwrap_or_default(),
                },
                DelegationOperationKind::Replace => DelegationOperation::Replace {
                    worker: predecessor.clone().unwrap_or_default(),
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

    pub(crate) fn dependencies(&self, worker: &str) -> Vec<String> {
        self.current_attempt(worker)
            .map(|attempt| attempt.handoff.depends_on.clone())
            .unwrap_or_default()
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

    fn require_known_dependency(&self, worker: &str) -> Result<(), String> {
        let attempt = self.relation_attempt(worker, "dependency")?;
        if attempt.status.is_terminal() && attempt.status != SubagentStatus::Completed {
            return Err(format!(
                "Dependency subagent '{worker}' already ended {} and cannot gate a new attempt",
                attempt.status.label()
            ));
        }
        Ok(())
    }

    fn require_completed(&self, worker: &str, relation: &str) -> Result<(), String> {
        let attempt = self.relation_attempt(worker, relation)?;
        if attempt.status != SubagentStatus::Completed {
            return Err(format!(
                "The {relation} subagent '{worker}' must complete successfully before this attempt can start"
            ));
        }
        Ok(())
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

fn new_assignment_id() -> String {
    format!("assignment-{}", cersei_memory::new_session_id())
}
