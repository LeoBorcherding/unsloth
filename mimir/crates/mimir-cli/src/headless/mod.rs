use color_eyre::eyre::{Result, WrapErr};

mod args;
mod events;
mod runner;

#[cfg(test)]
use crate::runtime::{SessionHostFollowUp, next_subagent_follow_up_for};
use args::USAGE;
#[cfg(test)]
use args::parse_args;
#[allow(unused_imports)]
pub(crate) use args::{Command, PluginStatePurgeArgs, ResumeRequest, RunArgs};

#[cfg(test)]
use events::RunState;
#[cfg(test)]
use mimir_agent::{ExecutionBudgetSource, ExecutionWindow, RunInput};
pub(crate) use runner::run;

#[cfg(test)]
use runner::validate_terminal_state;
use runner::{mode_name, path_string};
#[cfg(test)]
use tokio::sync::mpsc;

pub(crate) fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub(crate) fn usage() -> &'static str {
    USAGE
}

pub(crate) fn parse_env() -> Result<Command> {
    args::parse_args(std::env::args_os())
}

pub(crate) fn purge_plugin_state(
    config_store: &crate::config::ConfigStore,
    args: &PluginStatePurgeArgs,
) -> Result<()> {
    let project = std::env::current_dir().wrap_err("failed to resolve current directory")?;
    purge_plugin_state_for_project(config_store, &project, args)
}

fn purge_plugin_state_for_project(
    config_store: &crate::config::ConfigStore,
    project: &std::path::Path,
    args: &PluginStatePurgeArgs,
) -> Result<()> {
    mimir_plugin::PluginStateService::new(config_store.agent_dir().join("plugin-state"), project)
        .purge(&args.plugin_id, args.scope)?;
    println!(
        "Purged {} plugin state for `{}`.",
        match args.scope {
            mimir_plugin::StateScope::TrustedProject => "project",
            mimir_plugin::StateScope::Global => "global",
            mimir_plugin::StateScope::Memory => unreachable!("the CLI cannot select memory scope"),
        },
        args.plugin_id
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    #[test]
    fn headless_stream_without_completion_reports_exact_error() {
        let error = validate_terminal_state(&RunState::new())
            .expect_err("an empty stream state should be incomplete");

        assert_eq!(error.to_string(), "agent stream ended without completion");
    }

    #[tokio::test]
    async fn headless_batches_ready_subagent_notifications() {
        let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
        let runs = crate::subagents::runs::SubagentRuns::new("headless-session", 2, |_| {});
        let ids = [
            "agent-one",
            "agent-two",
            "agent-three",
            "agent-four",
            "agent-five",
            "agent-six",
        ];
        for id in ids {
            runs.insert_snapshot_for_test(crate::subagents::runs::SubagentSnapshot {
                attempt: 1,
                id: id.to_string(),
                agent: "explore".to_string(),
                model: None,
                description: "Inspect code".to_string(),

                continued: false,
                status: crate::subagents::runs::SubagentRunStatus::Completed,
                background: true,
                parent_invocation_id: None,
                turns: 2,
                timeout: None,
                remaining: None,
                phase: "reserve".to_string(),
                tool_uses: 1,
                tokens: 512,
                context_percent: 5.0,
                compactions: 0,
                elapsed: Duration::from_secs(1),
                activity: "completed".to_string(),
            });
            completion_tx
                .send(crate::subagents::runs::SubagentCompletion {
                    session_id: "headless-session".to_string(),
                    run_id: id.to_string(),
                })
                .expect("completion receiver should remain open");
        }
        runs.insert_snapshot_for_test(crate::subagents::runs::SubagentSnapshot {
            attempt: 1,
            id: "agent-still-running".to_string(),
            agent: "explore".to_string(),
            model: None,
            description: "Inspect sibling work".to_string(),

            continued: false,
            status: crate::subagents::runs::SubagentRunStatus::Running,
            background: true,
            parent_invocation_id: None,
            turns: 1,
            timeout: None,
            remaining: None,
            phase: "work".to_string(),
            tool_uses: 1,
            tokens: 256,
            context_percent: 2.0,
            compactions: 0,
            elapsed: Duration::from_secs(1),
            activity: "working".to_string(),
        });

        let SessionHostFollowUp::Ready(first_batch) =
            next_subagent_follow_up_for(&runs, &mut completion_rx, "headless-session", None).await
        else {
            panic!("ready completions should produce a follow-up");
        };

        assert_eq!(
            first_batch.len(),
            crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS
        );
        assert_eq!(first_batch[0].agent_id(), "agent-one");
        assert_eq!(first_batch[3].agent_id(), "agent-four");
        let input = RunInput::boundary_follow_up(first_batch, [])
            .with_session_workers(runs.session_worker_presentations());
        assert!(input.visible_text().is_empty());

        assert_eq!(input.prompt_intent(), mimir_types::PromptIntent::Continue);

        assert_eq!(
            input.subagent_completions().len(),
            crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS
        );
        assert_eq!(input.session_workers().len(), 7);
        assert_eq!(input.session_workers()[0].agent_id, "agent-still-running");

        let SessionHostFollowUp::Ready(second_batch) =
            next_subagent_follow_up_for(&runs, &mut completion_rx, "headless-session", None).await
        else {
            panic!("remaining completions should stay queued");
        };
        assert_eq!(second_batch.len(), 2);
        assert_eq!(second_batch[0].agent_id(), "agent-five");
        assert_eq!(second_batch[1].agent_id(), "agent-six");
        let window = ExecutionWindow::new(
            Duration::from_mins(1),
            ExecutionBudgetSource::ConfiguredRoot,
        );
        let initial = RunInput::new("task").with_execution_window(window.clone());
        let follow_up = RunInput::boundary_follow_up(Vec::new(), []).with_execution_window(window);
        assert_eq!(initial.execution_window(), follow_up.execution_window());
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_headless_run_delivers_completion_before_hard_deadline() {
        let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
        let runs = crate::subagents::runs::SubagentRuns::new("late-session", 1, |_| {});
        runs.insert_snapshot_for_test(crate::subagents::runs::SubagentSnapshot {
            attempt: 1,
            id: "agent-late".to_string(),
            agent: "explore".to_string(),
            model: None,
            description: "Late result".to_string(),
            continued: false,
            status: crate::subagents::runs::SubagentRunStatus::Completed,
            background: true,
            parent_invocation_id: None,
            turns: 1,
            timeout: Some(Duration::from_mins(1)),
            remaining: Some(Duration::ZERO),
            phase: "completed".to_string(),
            tool_uses: 0,
            tokens: 0,
            context_percent: 0.0,
            compactions: 0,
            elapsed: Duration::from_secs(1),
            activity: "completed".to_string(),
        });
        completion_tx
            .send(crate::subagents::runs::SubagentCompletion {
                session_id: "late-session".to_string(),
                run_id: "agent-late".to_string(),
            })
            .expect("completion receiver remains open");
        let window = ExecutionWindow::new(
            Duration::from_secs(100),
            ExecutionBudgetSource::ConfiguredRoot,
        );
        tokio::time::advance(Duration::from_secs(81)).await;

        let SessionHostFollowUp::Ready(completions) =
            next_subagent_follow_up_for(&runs, &mut completion_rx, "late-session", Some(&window))
                .await
        else {
            panic!("completion should remain deliverable until the hard deadline");
        };
        assert_eq!(completions.len(), 1);
        assert_eq!(completions[0].agent_id(), "agent-late");
        assert!(!runs.completion_is_pending("agent-late"));
    }

    #[test]
    fn parse_plugin_state_purge_requires_explicit_durable_scope() {
        assert_eq!(
            parse_args([
                "mimir",
                "plugin-state",
                "purge",
                "--scope",
                "project",
                "com.example.plugin",
            ])
            .unwrap(),
            Command::PluginStatePurge(PluginStatePurgeArgs {
                plugin_id: "com.example.plugin".to_string(),
                scope: mimir_plugin::StateScope::TrustedProject,
            })
        );
        assert!(parse_args(["mimir", "plugin-state", "purge", "com.example.plugin"]).is_err());
        assert!(
            parse_args([
                "mimir",
                "plugin-state",
                "purge",
                "--scope",
                "session",
                "com.example.plugin",
            ])
            .is_err()
        );
    }

    #[test]
    fn parse_tui_resume_options() {
        let tui = |project_trust_override, resume| Command::Tui {
            project_trust_override,
            resume: Some(resume),
        };
        assert_eq!(
            parse_args(["mimir", "-c"]).unwrap(),
            tui(None, ResumeRequest::Latest)
        );
        assert_eq!(
            parse_args(["mimir", "--continue", "--approve"]).unwrap(),
            tui(Some(true), ResumeRequest::Latest)
        );
        assert_eq!(
            parse_args(["mimir", "--resume"]).unwrap(),
            tui(None, ResumeRequest::Pick(None))
        );
        assert_eq!(
            parse_args(["mimir", "-r", "parser bug", "--no-approve"]).unwrap(),
            tui(Some(false), ResumeRequest::Pick(Some("parser bug".into())))
        );
        assert!(
            parse_args(["mimir", "--no-approve", "--resume", "--approve"]).is_err(),
            "a second trust override is rejected rather than taken as the search"
        );
        assert!(parse_args(["mimir", "--continue", "--resume"]).is_err());
        assert!(parse_args(["mimir", "--resume", "a", "b"]).is_err());
    }
}
