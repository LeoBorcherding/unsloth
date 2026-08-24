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
    const MAX_WORDS: usize = 6;
    const MAX_CHARS: usize = 48;

    let line = record
        .objective
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("Active goal");
    let words = line.split_whitespace().collect::<Vec<_>>();
    let mut slug_words = words.iter().take(MAX_WORDS).copied().collect::<Vec<_>>();
    let truncated = words.len() > MAX_WORDS || slug_words.join(" ").chars().count() > MAX_CHARS;
    while slug_words.len() > 1 && slug_words.join(" ").chars().count() >= MAX_CHARS {
        slug_words.pop();
    }
    let mut slug = slug_words.join(" ");
    if slug.chars().count() >= MAX_CHARS {
        slug = slug.chars().take(MAX_CHARS - 1).collect();
    }
    if truncated {
        slug.push('…');
    }
    format!("Goal · {slug}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::{GoalId, GoalPhase, GoalRecord};

    fn record(objective: &str) -> GoalRecord {
        GoalRecord {
            id: GoalId::new("goal-test"),
            revision: 9,
            objective: objective.to_string(),
            pending_amendments: Vec::new(),
            phase: GoalPhase::Active,
            plan: None,
            acceptance: Vec::new(),
            checkpoint: String::new(),
            work_rounds_started: 4,
            blocker: None,
            last_stop_reason: None,
            completion: None,
            requested_duration: None,
        }
    }

    #[test]
    fn compact_band_is_only_a_bounded_objective_slug() {
        let record = record(
            "\n  Recover oversized context requests without reducing normal source quality or adding fallback bloat",
        );

        let text = band(&record);

        assert_eq!(text, "Goal · Recover oversized context requests without…");
        assert!(!text.contains("Active"));
        assert!(!text.contains("revision"));
        assert!(!text.contains("round"));
    }
}
