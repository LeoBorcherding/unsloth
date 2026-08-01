use cersei_agent::RunInput;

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
        description: "Enter Plan mode and optionally start planning a task",
        argument: SessionCommandArgument::Optional { hint: "task" },
    },
    SessionCommandSpec {
        id: SessionCommandId::Compress,
        name: "compress",
        description: "Compress context before the next task; may discard information",
        argument: SessionCommandArgument::None,
    },
    SessionCommandSpec {
        id: SessionCommandId::Init,
        name: "init",
        description: "Enter Build mode and create project AGENTS.md",
        argument: SessionCommandArgument::Optional { hint: "focus" },
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionCommand {
    Plan { task: Option<String> },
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
        SessionCommandId::Init => Ok(SessionCommand::Init { focus: optional }),
        SessionCommandId::Compress if optional.is_none() => Ok(SessionCommand::Compress),
        SessionCommandId::Compress => Err(SessionCommandParseError {
            message: "Usage: /compress (this command takes no arguments)",
        }),
    })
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
    fn init_builder_is_shared_and_preserves_focus() {
        let input = init_run_input(Some("  api docs  "));
        assert!(input.visible_text().contains("## User Focus\napi docs"));
        assert_eq!(input.task_intent(), &cersei_agent::TaskIntent::CodeTask);
    }
}
