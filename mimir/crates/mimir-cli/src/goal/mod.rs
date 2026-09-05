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
        "[GOAL]\n\n{}\n\nPhase: {}\nCause: {}\nWork turns: {}\nTiming: {}\n",
        record.objective,
        phase_label(record.phase),
        cause_label(record.cause),
        record.work_rounds_started,
        timing_label(record.requested_duration)
    );
    if let Some(reason) = &record.reason {
        let _ = writeln!(text, "Reason: {reason}");
    }

    if let Some(feedback) = &record.check_feedback
        && record.reason.as_ref() != Some(feedback)
    {
        let _ = writeln!(text, "Completion feedback: {feedback}");
    }

    if record.cause == mimir_types::GoalCause::Edited
        && matches!(
            record.phase,
            mimir_types::GoalPhase::Paused | mimir_types::GoalPhase::Blocked
        )
    {
        let _ = writeln!(text, "Next: /goal resume");
    }
    if let Some(proposal) = &record.proposal {
        let _ = writeln!(text, "Proposed outcome: {}", proposal.outcome);
        let _ = writeln!(text, "Proposed verification: {}", proposal.verification);
    }
    if let Some(completion) = &record.completion {
        let _ = writeln!(text, "Completed: {}", completion.outcome);
        let _ = writeln!(text, "Verification: {}", completion.verification);
    }
    text
}
pub(crate) const fn phase_label(phase: mimir_types::GoalPhase) -> &'static str {
    match phase {
        mimir_types::GoalPhase::Active => "Working",
        mimir_types::GoalPhase::Checking => "Verifying",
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
        mimir_types::GoalCause::Checking => "Completion check",
        mimir_types::GoalCause::CheckRejected => "Completion check rejected",
        mimir_types::GoalCause::CheckAccepted => "Completion accepted",
        mimir_types::GoalCause::UserPaused => "Paused by user",
        mimir_types::GoalCause::UserInput => "Waiting for user input",
        mimir_types::GoalCause::Manual => "Stopped manually",
        mimir_types::GoalCause::TimeLimit => "Time limit reached",
        mimir_types::GoalCause::RuntimeFailure => "Runtime failure",
        mimir_types::GoalCause::Restart => "Interrupted by restart",
        mimir_types::GoalCause::Blocked => "Blocked",
        mimir_types::GoalCause::CompletionCheckUnavailable => "Completion check unavailable",
        mimir_types::GoalCause::CompletionCheckInterrupted => "Completion check interrupted",
        mimir_types::GoalCause::Cleared => "Cleared",
    }
}

pub(crate) fn timing_label(duration: Option<mimir_types::GoalDuration>) -> String {
    duration.map_or_else(
        || "Unbounded".to_string(),
        |duration| {
            format!(
                "Bounded · requested {}",
                compact_duration(duration.as_duration())
            )
        },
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

pub(crate) fn timing_status_label(
    duration: Option<mimir_types::GoalDuration>,
    timing: Option<GoalTiming>,
) -> String {
    match timing {
        Some(GoalTiming::Remaining(remaining)) => {
            format!("{} remaining", compact_duration(remaining))
        }
        Some(GoalTiming::Elapsed(elapsed)) => {
            format!("{} elapsed · unbounded", compact_duration(elapsed))
        }
        None => timing_label(duration),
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
        let _ = write!(prefix, " · {} {suffix}", compact_duration(duration));
    }
    format!("{prefix} · {slug}")
}

fn compact_duration(duration: std::time::Duration) -> String {
    let seconds = duration.as_secs();
    if seconds >= 3_600 {
        format!("{}h{:02}m", seconds / 3_600, seconds % 3_600 / 60)
    } else if seconds >= 60 {
        format!("{}m", seconds / 60)
    } else {
        format!("{seconds}s")
    }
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
            check_feedback: None,
            work_rounds_started: 4,
            proposal: None,
            completion: None,
            requested_duration: None,
        };
        let text = band(
            &record,
            Some(GoalTiming::Remaining(std::time::Duration::from_secs(90))),
        );
        assert_eq!(
            text,
            "Goal · Working · 1m left · Recover oversized context requests without…"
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
            check_feedback: None,
            work_rounds_started: 3,
            proposal: None,
            completion: None,
            requested_duration: mimir_types::GoalDuration::from_seconds(1_800),
        };

        let text = render(&record);

        assert!(text.contains("Phase: Paused"));
        assert!(text.contains("Cause: Time limit reached"));
        assert!(text.contains("Reason: Configured time limit elapsed"));
        assert!(text.contains("Work turns: 3"));
        assert!(text.contains("Timing: Bounded · requested 30m"));
        assert!(!text.to_ascii_lowercase().contains("revision"));
        assert!(!text.to_ascii_lowercase().contains("round"));
    }
}
