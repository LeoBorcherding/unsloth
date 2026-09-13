use mimir_agent::RunInput;
use mimir_types::GoalDuration;

const INIT_PROMPT: &str = r#"## [INIT] Project Guidelines

## Objective
- Create a project-root `AGENTS.md` file that gives future coding agents concise, durable context for working in this repository.

## Preflight
- Check whether `AGENTS.md` already exists in the current working directory.
- If it exists, do not modify it. Report that it already exists and stop.

## Repository Investigation
- Inspect the repository before writing.
- Use evidence from manifests, README files, source layout, tests, configuration, scripts, and existing conventions.
- Include concrete commands, paths, and naming patterns only when verified.
- Omit unknown details instead of guessing.

## Document Requirements
- Title the document `Repository Guidelines`.
- Use Markdown headings and short, direct bullets.
- Aim for 200-500 words unless the repository clearly needs more.
- Keep guidance durable: avoid current session state, active plans, chat history, and speculation.
- Modify only the project-root `AGENTS.md`.

## Recommended Sections
Adapt or omit sections based on what the repository contains:
- Project Structure & Module Organization
- Build, Test, and Development Commands
- Coding Style & Naming Conventions
- Testing Guidelines
- Architecture or Implementation Notes
- Security & Configuration Notes
- Agent Workflow Notes

## Completion
- After writing `AGENTS.md`, summarize what was created and mention important unknowns that were intentionally left out.
"#;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalCommand {
    Show,
    Start {
        objective: String,
        duration: Option<GoalDuration>,
    },
    Resume {
        duration: Option<GoalDuration>,
    },
    Edit {
        objective: String,
    },
    Pause,
    Clear,
}

impl GoalCommand {
    pub fn start_objective(&self) -> Option<&str> {
        match self {
            Self::Start { objective, .. } => Some(objective),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionCommand {
    Plan { task: Option<String> },
    Goal(GoalCommand),
    Compress,

    PluginsReload,
    Init { focus: Option<String> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionCommandParseError {
    message: &'static str,
}

impl std::fmt::Display for SessionCommandParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.message)
    }
}

pub(crate) fn parse_goal_command(tail: &str) -> Result<GoalCommand, SessionCommandParseError> {
    if tail.is_empty() || tail == "show" {
        return Ok(GoalCommand::Show);
    }

    if tail == "pause" {
        return Ok(GoalCommand::Pause);
    }
    if tail == "clear" {
        return Ok(GoalCommand::Clear);
    }
    if tail == "resume" {
        return Ok(GoalCommand::Resume { duration: None });
    }
    if let Some(token) = tail.strip_prefix("resume ").map(str::trim) {
        return Ok(GoalCommand::Resume {
            duration: Some(parse_goal_duration(token)?),
        });
    }
    if let Some(objective) = tail.strip_prefix("edit ").map(str::trim) {
        if objective.is_empty() {
            return Err(SessionCommandParseError {
                message: "Goal objective must not be empty",
            });
        }
        return Ok(GoalCommand::Edit {
            objective: objective.to_string(),
        });
    }
    if tail == "edit" {
        return Err(SessionCommandParseError {
            message: "Goal objective must not be empty",
        });
    }
    if let Some(objective) = tail.strip_prefix("--").and_then(|rest| {
        rest.chars()
            .next()
            .filter(|ch| ch.is_whitespace())
            .map(|_| rest.trim())
    }) {
        return nonempty_goal(objective, None);
    }
    let (first, rest) = tail
        .split_once(char::is_whitespace)
        .map_or((tail, ""), |(first, rest)| (first, rest.trim()));
    if first.starts_with(|ch: char| ch.is_ascii_digit()) {
        return nonempty_goal(rest, Some(parse_goal_duration(first)?));
    }
    nonempty_goal(tail, None)
}

fn nonempty_goal(
    objective: &str,
    duration: Option<GoalDuration>,
) -> Result<GoalCommand, SessionCommandParseError> {
    if objective.is_empty() {
        return Err(SessionCommandParseError {
            message: "Goal objective must not be empty",
        });
    }
    Ok(GoalCommand::Start {
        objective: objective.to_string(),
        duration,
    })
}

const MIN_GOAL_DURATION_SECONDS: u64 = 30 * 60;

fn parse_goal_duration(token: &str) -> Result<GoalDuration, SessionCommandParseError> {
    let (amount, multiplier) = match token.as_bytes().split_last() {
        Some((b'm', amount)) => (amount, 60),
        Some((b'h', amount)) => (amount, 60 * 60),
        _ => return Err(invalid_goal_duration()),
    };
    let amount = std::str::from_utf8(amount)
        .ok()
        .filter(|amount| !amount.is_empty() && amount.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|amount| amount.parse::<u64>().ok())
        .ok_or_else(invalid_goal_duration)?;
    let seconds = amount
        .checked_mul(multiplier)
        .filter(|seconds| *seconds >= MIN_GOAL_DURATION_SECONDS)
        .and_then(GoalDuration::from_seconds)
        .ok_or_else(invalid_goal_duration)?;
    Ok(seconds)
}

const fn invalid_goal_duration() -> SessionCommandParseError {
    SessionCommandParseError {
        message: "Goal duration must be a single-unit value of at least 30m using m or h",
    }
}

pub fn init_run_input(focus: Option<&str>) -> RunInput {
    let focus = focus.unwrap_or_default().trim();
    let prompt = if focus.is_empty() {
        INIT_PROMPT.trim_end().to_string()
    } else {
        format!("{}\n\n## User Focus\n{focus}", INIT_PROMPT.trim_end())
    };
    RunInput::code_task(prompt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn goal_parser_covers_compact_lifecycle_and_duration_rejections() {
        assert_eq!(parse_goal_command(""), Ok(GoalCommand::Show));
        assert_eq!(
            parse_goal_command("resume"),
            Ok(GoalCommand::Resume { duration: None })
        );
        assert_eq!(
            parse_goal_command("resume 2h"),
            Ok(GoalCommand::Resume {
                duration: GoalDuration::from_seconds(7_200)
            })
        );
        assert_eq!(
            parse_goal_command("edit also test cancellation"),
            Ok(GoalCommand::Edit {
                objective: "also test cancellation".into()
            })
        );
        assert_eq!(parse_goal_command("pause"), Ok(GoalCommand::Pause));
        assert_eq!(parse_goal_command("clear"), Ok(GoalCommand::Clear));
        assert_eq!(
            parse_goal_command("30m finish parser"),
            Ok(GoalCommand::Start {
                objective: "finish parser".into(),
                duration: GoalDuration::from_seconds(1_800)
            })
        );

        for invalid in ["edit", "resume 2m", "1s task", "2h"] {
            assert!(parse_goal_command(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn init_builder_preserves_focus() {
        let input = init_run_input(Some("  api docs  "));
        assert!(input.visible_text().contains("## User Focus\napi docs"));
        assert_eq!(input.task_intent(), &mimir_agent::TaskIntent::CodeTask);
    }
}
