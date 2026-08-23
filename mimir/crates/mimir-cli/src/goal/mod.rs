mod lowering;
mod runtime;
mod view;

pub(crate) use lowering::{GoalAction, lower};
pub(crate) use runtime::{GoalPromptDisposition, GoalRuntime, PreparedGoal};
pub(crate) use view::{GoalViewAction, GoalViewState};

pub(crate) async fn persist_changes(
    memory: &mimir_memory::JsonlSessionStore,
    session_id: &str,
    context: &mimir_types::GoalContext,
) -> color_eyre::Result<()> {
    memory.append_goal_changes(session_id, context).await?;
    Ok(())
}

pub(crate) fn interaction(
    record: &mimir_types::GoalRecord,
) -> Option<(&'static str, Option<&str>)> {
    match (record.phase, record.last_stop_reason) {
        (mimir_types::GoalPhase::AwaitingConfirmation, _) => Some(("goal-confirmation", None)),
        (mimir_types::GoalPhase::Paused, Some(mimir_types::GoalStopReason::UserInput)) => {
            Some(("user-input", Some(record.checkpoint.as_str())))
        }
        (mimir_types::GoalPhase::Blocked, _) => Some(("goal-blocked", None)),
        _ => None,
    }
}

pub(crate) fn render(record: &mimir_types::GoalRecord) -> String {
    use std::fmt::Write as _;

    let mut text = format!(
        "[GOAL]\n\n{}\n\nPhase: {:?} · revision {} · work round {}\n",
        record.objective, record.phase, record.revision, record.work_rounds_started
    );
    if let Some(reason) = record.last_stop_reason {
        let _ = writeln!(text, "Stop reason: {reason:?}");
    }
    if !record.checkpoint.is_empty() {
        let _ = writeln!(text, "Checkpoint: {}", record.checkpoint);
    }
    if let Some(blocker) = &record.blocker {
        let _ = writeln!(text, "Blocked: {blocker}");
    }
    if let Some(completion) = &record.completion {
        let _ = writeln!(text, "Completed: {}", completion.summary);
    }
    if !record.pending_amendments.is_empty() {
        text.push_str("\nPending amendments:\n");
        for amendment in &record.pending_amendments {
            let _ = writeln!(text, "- {}", amendment.text);
        }
    }
    text.push_str("\nAcceptance:\n");
    if record.acceptance.is_empty() {
        text.push_str("- Awaiting classification\n");
    } else {
        for item in &record.acceptance {
            let evidence = item.evidence.as_deref().unwrap_or("");
            let _ = writeln!(text, "- [{:?}] {} {}", item.status, item.text, evidence);
        }
    }
    text.push_str("\nSteps:\n");
    if let Some(plan) = &record.plan {
        let _ = writeln!(text, "{:?}", plan.kind);
        for step in &plan.steps {
            let marker = match step.status {
                mimir_types::DeliveryStepStatus::Done => "✓",
                mimir_types::DeliveryStepStatus::InProgress => "•",
                mimir_types::DeliveryStepStatus::Pending => "○",
            };
            let _ = writeln!(text, "{marker} {}", step.text);
        }
    } else {
        text.push_str("- Awaiting classification\n");
    }
    text
}

pub(crate) fn band(record: &mimir_types::GoalRecord) -> String {
    let objective = record
        .objective
        .lines()
        .next()
        .unwrap_or_default()
        .chars()
        .take(36)
        .collect::<String>();
    let current = record
        .plan
        .as_ref()
        .and_then(|plan| plan.steps.iter().find(|step| !step.status.is_terminal()))
        .map_or("planning", |step| step.text.as_str());
    let met = record
        .acceptance
        .iter()
        .filter(|item| item.status == mimir_types::AcceptanceStatus::Met)
        .count();
    format!(
        "Goal {:?} · {objective} · {current} · {met}/{} · round {}",
        record.phase,
        record.acceptance.len(),
        record.work_rounds_started
    )
}
