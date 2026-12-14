//! Durable child records for tests that need a restored child without running one.

pub(crate) fn delegation_record(
    handle: &str,
    status: mimir_types::SubagentRunStatus,
) -> mimir_types::DelegationAttemptRecord {
    mimir_types::DelegationAttemptRecord {
        assignment_id: format!("assignment-{handle}"),
        attempt: 1,
        worker_id: handle.to_string(),
        agent: "general-purpose".to_string(),
        description: format!("Restored {handle}"),
        brief: mimir_types::SubagentBrief {
            objective: "Restored child".to_string(),
            scope: None,
            known_findings: Vec::new(),
            constraints: Vec::new(),
            acceptance_criteria: Vec::new(),
            verification: Vec::new(),
        },
        operation: mimir_types::DelegationOperationKind::Launch,
        predecessor: None,
        step: None,
        reviews: None,
        depends_on: Vec::new(),
        status,
        result: Some(format!("{handle} result")),
        changed_files: Vec::new(),
        usage: mimir_types::Usage::default(),
        error: None,
        stop_requested_by: None,
    }
}
