use std::fmt::Write as _;
mod lowering;
mod runtime;
mod view;

pub(crate) use lowering::{GoalAction, lower};
pub(crate) use runtime::{GoalRuntime, PreparedGoal};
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
    match record.phase {
        mimir_types::GoalPhase::Paused => Some(("goal-paused", record.reason.as_deref())),
        mimir_types::GoalPhase::Blocked => Some(("goal-blocked", record.reason.as_deref())),
        _ => None,
    }
}

pub(crate) fn render(record: &mimir_types::GoalRecord) -> String {
    use std::fmt::Write as _;

    let mut text = format!(
        "Goal\n\n{}\n\nPhase: {}\nCause: {}\nWork turns: {}\n",
        record.objective,
        phase_label(record.phase),
        cause_label(record.cause),
        turns_label(record)
    );
    for criterion in &record.done_when {
        let _ = writeln!(text, "{}", criterion_line(criterion));
    }
    if let Some(reason) = &record.reason {
        let _ = writeln!(text, "Reason: {reason}");
    }
    if let Some(gap) = &record.review_gap {
        let _ = writeln!(text, "Review gap: {gap}");
    }
    if let Some(alternative) = &record.alternative {
        let _ = writeln!(text, "Alternative: {alternative} (/goal accept)");
    }
    for alternative in &record.accepted_alternatives {
        let _ = writeln!(text, "Accepted: {alternative}");
    }
    if record.cause == mimir_types::GoalCause::Edited
        && matches!(
            record.phase,
            mimir_types::GoalPhase::Paused | mimir_types::GoalPhase::Blocked
        )
    {
        let _ = writeln!(text, "Next: /goal resume");
    }
    if let Some(completion) = &record.completion {
        let _ = writeln!(text, "Completed:");
        for entry in &completion.checklist {
            let _ = writeln!(text, "  ✓ {} — {}", entry.requirement, entry.evidence);
        }
        if let Some(limitations) = &completion.limitations {
            let _ = writeln!(text, "Limitations: {limitations}");
        }
    }
    text
}
/// Seconds from the goal's start to its completion, when both times parse.
pub(crate) fn elapsed_seconds(started_at: &str, completed_at: &str) -> Option<u64> {
    let started = chrono::DateTime::parse_from_rfc3339(started_at).ok()?;
    let completed = chrono::DateTime::parse_from_rfc3339(completed_at).ok()?;
    u64::try_from((completed - started).num_seconds()).ok()
}

pub(crate) const fn phase_label(phase: mimir_types::GoalPhase) -> &'static str {
    match phase {
        mimir_types::GoalPhase::Active => "Working",
        mimir_types::GoalPhase::Paused => "Paused",
        mimir_types::GoalPhase::Blocked => "Blocked",
        mimir_types::GoalPhase::Complete => "Complete",
        mimir_types::GoalPhase::Cleared => "Cleared",
    }
}

pub(crate) const fn cause_label(cause: mimir_types::GoalCause) -> &'static str {
    match cause {
        mimir_types::GoalCause::Started => "Started",
        mimir_types::GoalCause::Edited => "Objective edited",
        mimir_types::GoalCause::Resumed => "Resumed",
        mimir_types::GoalCause::NaturalContinuation => "Continuing work",
        mimir_types::GoalCause::ReviewGap => "Completion review found a gap",
        mimir_types::GoalCause::ReviewAccepted => "Completion accepted",
        mimir_types::GoalCause::UserPaused => "Paused by user",
        mimir_types::GoalCause::UserInput => "Waiting for user input",
        mimir_types::GoalCause::Manual => "Stopped manually",
        mimir_types::GoalCause::TimeLimit => "Time limit reached",
        mimir_types::GoalCause::RoundLimit => "Turn limit reached",
        mimir_types::GoalCause::NoProgress => "No progress",
        mimir_types::GoalCause::RuntimeFailure => "Runtime failure",
        mimir_types::GoalCause::Restart => "Interrupted by restart",
        mimir_types::GoalCause::Blocked => "Blocked",
        mimir_types::GoalCause::ReviewUnavailable => "Completion review unavailable",
        mimir_types::GoalCause::Cleared => "Cleared",
        mimir_types::GoalCause::AlternativeAccepted => "Alternative accepted",
    }
}

pub(crate) fn turns_label(record: &mimir_types::GoalRecord) -> String {
    record.max_rounds.map_or_else(
        || record.work_rounds_started.to_string(),
        |max| format!("{} of {max}", record.work_rounds_started),
    )
}

pub(crate) fn criterion_line(criterion: &mimir_types::GoalCriterion) -> String {
    criterion.evidence.as_ref().map_or_else(
        || format!("  ○ {}", criterion.text),
        |evidence| format!("  ✓ {} — {evidence}", criterion.text),
    )
}

pub(crate) const fn phase_stops_children(phase: mimir_types::GoalPhase) -> bool {
    matches!(
        phase,
        mimir_types::GoalPhase::Paused
            | mimir_types::GoalPhase::Blocked
            | mimir_types::GoalPhase::Complete
            | mimir_types::GoalPhase::Cleared
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GoalTiming {
    Remaining(std::time::Duration),
    Elapsed(std::time::Duration),
}

pub(crate) fn timing_label(timing: GoalTiming) -> String {
    match timing {
        GoalTiming::Remaining(remaining) => {
            format!("{} remaining", crate::duration::format_duration(remaining))
        }
        GoalTiming::Elapsed(elapsed) => {
            format!("{} elapsed", crate::duration::format_duration(elapsed))
        }
    }
}

pub(crate) fn band(record: &mimir_types::GoalRecord, timing: Option<GoalTiming>) -> String {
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
    let mut prefix = format!("Goal · {}", phase_label(record.phase));
    if let Some(timing) = timing {
        let (duration, suffix) = match timing {
            GoalTiming::Remaining(duration) => (duration, "left"),
            GoalTiming::Elapsed(duration) => (duration, "elapsed"),
        };
        let _ = write!(
            prefix,
            " · {} {suffix}",
            crate::duration::format_duration(duration)
        );
    }
    format!("{prefix} · {slug}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_band_contains_no_internal_bookkeeping() {
        let record = mimir_types::GoalRecord {
            id: mimir_types::GoalId::new("goal-test"),
            revision: 9,
            objective: "Recover oversized context requests without reducing normal source quality"
                .to_string(),
            phase: mimir_types::GoalPhase::Active,
            cause: mimir_types::GoalCause::Started,
            reason: None,
            review_gap: None,
            work_rounds_started: 4,
            completion: None,
            done_when: Vec::new(),
            max_rounds: None,
            started_at: "2026-09-28T10:00:00Z".into(),
            alternative: None,
            accepted_alternatives: Vec::new(),
        };
        let text = band(
            &record,
            Some(GoalTiming::Remaining(std::time::Duration::from_secs(90))),
        );
        assert_eq!(
            text,
            "Goal · Working · 1m 30s left · Recover oversized context requests without…"
        );
        assert!(!text.contains("revision"));
        assert!(!text.contains("round"));
    }

    #[test]
    fn semantic_render_exposes_lifecycle_without_revision_noise() {
        let record = mimir_types::GoalRecord {
            id: mimir_types::GoalId::new("goal-detail"),
            revision: 7,
            objective: "Ship the change".to_string(),
            phase: mimir_types::GoalPhase::Paused,
            cause: mimir_types::GoalCause::TimeLimit,
            reason: Some("Configured time limit elapsed".to_string()),
            review_gap: None,
            work_rounds_started: 3,
            completion: None,
            done_when: Vec::new(),
            max_rounds: std::num::NonZeroU32::new(5),
            started_at: "2026-09-28T10:00:00Z".into(),
            alternative: None,
            accepted_alternatives: Vec::new(),
        };

        let text = render(&record);

        assert!(text.contains("Phase: Paused"));
        assert!(text.contains("Cause: Time limit reached"));
        assert!(text.contains("Reason: Configured time limit elapsed"));
        assert!(text.contains("Work turns: 3 of 5"));
        assert!(!text.to_ascii_lowercase().contains("revision"));
        assert!(!text.to_ascii_lowercase().contains("round"));
    }
}
