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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SessionCommandId {
    Plan,

    Goal,
    Compress,
    Init,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionCommandArgument {
    None,
    Optional { hint: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionCommandSpec {
    pub id: SessionCommandId,
    /// Canonical command name without the leading slash.
    pub name: &'static str,
    pub description: &'static str,
    pub argument: SessionCommandArgument,
}

pub const SESSION_COMMAND_SPECS: &[SessionCommandSpec] = &[
    SessionCommandSpec {
        id: SessionCommandId::Plan,
        name: "plan",
        description: "Plan a task",
        argument: SessionCommandArgument::Optional { hint: "task" },
    },
    SessionCommandSpec {
        id: SessionCommandId::Goal,
        name: "goal",
        description: "Run an autonomous objective",
        argument: SessionCommandArgument::Optional {
            hint: "[duration] objective|resume [duration]|edit objective|pause|clear",
        },
    },
    SessionCommandSpec {
        id: SessionCommandId::Compress,
        name: "compress",
        description: "Compress context",
        argument: SessionCommandArgument::None,
    },
    SessionCommandSpec {
        id: SessionCommandId::Init,
        name: "init",
        description: "Create project AGENTS.md",
        argument: SessionCommandArgument::Optional { hint: "focus" },
    },
];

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

/// Parses only canonical shared commands. Unknown slash text is deliberately not a match.
pub fn parse_session_command(
    text: &str,
) -> Option<Result<SessionCommand, SessionCommandParseError>> {
    let text = text.trim();
    let (name, tail) = text
        .strip_prefix('/')?
        .split_once(char::is_whitespace)
        .map_or(
            (text.strip_prefix('/').unwrap_or_default(), ""),
            |(name, tail)| (name, tail.trim()),
        );
    let spec = SESSION_COMMAND_SPECS
        .iter()
        .find(|spec| spec.name == name)?;
    let optional = (!tail.is_empty()).then(|| tail.to_string());
    Some(match spec.id {
        SessionCommandId::Plan => Ok(SessionCommand::Plan { task: optional }),

        SessionCommandId::Goal => parse_goal_command(tail).map(SessionCommand::Goal),
        SessionCommandId::Init => Ok(SessionCommand::Init { focus: optional }),
        SessionCommandId::Compress if optional.is_none() => Ok(SessionCommand::Compress),
        SessionCommandId::Compress => Err(SessionCommandParseError {
            message: "Usage: /compress (this command takes no arguments)",
        }),
    })
}
fn parse_goal_command(tail: &str) -> Result<GoalCommand, SessionCommandParseError> {
    if tail.is_empty() {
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
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn catalog_is_unique_and_canonical_parser_obeys_boundaries() {
        let mut names = HashSet::new();
        let mut ids = HashSet::new();
        for spec in SESSION_COMMAND_SPECS {
            assert!(names.insert(spec.name));
            assert!(ids.insert(spec.id));
            assert!(!spec.name.starts_with('/'));
        }
        assert_eq!(
            parse_session_command(" /plan ship it "),
            Some(Ok(SessionCommand::Plan {
                task: Some("ship it".into())
            }))
        );
        assert_eq!(
            parse_session_command("/init api docs"),
            Some(Ok(SessionCommand::Init {
                focus: Some("api docs".into())
            }))
        );
        assert_eq!(
            parse_session_command("/compress"),
            Some(Ok(SessionCommand::Compress))
        );
        assert!(parse_session_command("/compress extra").unwrap().is_err());
        assert!(parse_session_command("/planx task").is_none());
        assert!(parse_session_command("/unknown task").is_none());
        assert!(parse_session_command("ordinary prompt").is_none());
    }

    #[test]
    fn goal_parser_covers_compact_lifecycle_and_duration_rejections() {
        assert_eq!(
            parse_session_command("/goal"),
            Some(Ok(SessionCommand::Goal(GoalCommand::Show)))
        );
        assert_eq!(
            parse_session_command("/goal resume"),
            Some(Ok(SessionCommand::Goal(GoalCommand::Resume {
                duration: None
            })))
        );
        assert_eq!(
            parse_session_command("/goal resume 2h"),
            Some(Ok(SessionCommand::Goal(GoalCommand::Resume {
                duration: GoalDuration::from_seconds(7_200)
            })))
        );
        assert_eq!(
            parse_session_command("/goal edit also test cancellation"),
            Some(Ok(SessionCommand::Goal(GoalCommand::Edit {
                objective: "also test cancellation".into()
            })))
        );
        assert_eq!(
            parse_session_command("/goal pause"),
            Some(Ok(SessionCommand::Goal(GoalCommand::Pause)))
        );
        assert_eq!(
            parse_session_command("/goal clear"),
            Some(Ok(SessionCommand::Goal(GoalCommand::Clear)))
        );
        assert_eq!(
            parse_session_command("/goal 30m finish parser"),
            Some(Ok(SessionCommand::Goal(GoalCommand::Start {
                objective: "finish parser".into(),
                duration: GoalDuration::from_seconds(1_800)
            })))
        );

        for invalid in ["/goal edit", "/goal resume 2m", "/goal 1s task", "/goal 2h"] {
            assert!(
                parse_session_command(invalid).unwrap().is_err(),
                "{invalid}"
            );
        }
    }

    #[test]
    fn init_builder_is_shared_and_preserves_focus() {
        let input = init_run_input(Some("  api docs  "));
        assert!(input.visible_text().contains("## User Focus\napi docs"));
        assert_eq!(input.task_intent(), &mimir_agent::TaskIntent::CodeTask);
    }
}
