use color_eyre::eyre::{Result, WrapErr};

#[cfg(test)]
use crate::session::SessionConfig;
#[cfg(test)]
use mimir_agent::SessionMode;

mod args;
mod events;
mod runner;

#[cfg(test)]
use crate::runtime::{SessionEventPersistence, SessionHostFollowUp, next_subagent_follow_up_for};
use args::USAGE;
#[allow(unused_imports)]
pub(crate) use args::{Command, PluginStatePurgeArgs, ResumeRequest, RunArgs};
#[cfg(test)]
use args::{OutputFormat, PromptSource, parse_args};

#[cfg(test)]
use events::RunState;
#[cfg(test)]
use mimir_agent::{ExecutionBudgetSource, ExecutionWindow, RunInput, events::SessionEvent};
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

    use crate::{plan::PlanStore, session::MimirSession};

    use std::path::PathBuf;
    use std::time::Duration;

    #[test]
    fn headless_session_start_reports_missing_agent_exactly() {
        let mut session = MimirSession::new();
        let error = session
            .start(RunInput::new("task"))
            .err()
            .expect("session start without an agent should fail");

        assert_eq!(error.to_string(), "no Mimir session agent is attached");
    }

    #[test]
    fn headless_stream_without_completion_reports_exact_error() {
        let error = validate_terminal_state(&RunState::new())
            .expect_err("an empty stream state should be incomplete");

        assert_eq!(error.to_string(), "agent stream ended without completion");
    }

    #[tokio::test]
    async fn headless_recorded_run_error_is_returned_exactly() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let session = SessionConfig::with_id(temp.path(), "headless-error");
        let memory = mimir_memory::JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
        let plan_store = PlanStore::for_cwd(temp.path());
        let mut state = RunState::new();
        let event = SessionEvent::Run(mimir_agent::events::RunEvent::Error {
            message: "provider failed before completion".to_string(),
            diagnostic: mimir_types::FailureDiagnostic::Internal,
        });
        let plan_document = SessionEventPersistence::apply(
            &event,
            SessionMode::Build,
            &session,
            &plan_store,
            &memory,
        )
        .await
        .expect("run error should persist");
        state.observe_event(&event, SessionMode::Build, plan_document);

        let error = validate_terminal_state(&state).expect_err("recorded run error should fail");
        assert_eq!(error.to_string(), "provider failed before completion");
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
    fn parse_tui_defaults_to_no_project_trust_override() {
        assert_eq!(
            parse_args(["mimir"]).unwrap(),
            Command::Tui {
                project_trust_override: None,
                resume: None,
            }
        );
    }

    #[test]
    fn parse_plugin_logs_accepts_follow_on_either_side() {
        let logs = |follow| Command::PluginLogs {
            id: "com.example.plugin".to_string(),
            follow,
        };
        assert_eq!(
            parse_args(["mimir", "plugin", "logs", "com.example.plugin"]).unwrap(),
            logs(false)
        );
        assert_eq!(
            parse_args(["mimir", "plugin", "logs", "-f", "com.example.plugin"]).unwrap(),
            logs(true)
        );
        assert_eq!(
            parse_args(["mimir", "plugin", "logs", "com.example.plugin", "--follow"]).unwrap(),
            logs(true)
        );
    }

    #[test]
    fn parse_plugin_authoring_flags_are_explicit_and_order_independent() {
        assert_eq!(
            parse_args(["mimir", "plugin", "new", "project"]).unwrap(),
            Command::PluginNew {
                directory: "project".into(),
                sdk: None
            }
        );
        for args in [
            ["mimir", "plugin", "new", "project", "--sdk", "sdk"],
            ["mimir", "plugin", "new", "--sdk", "sdk", "project"],
        ] {
            assert_eq!(
                parse_args(args).unwrap(),
                Command::PluginNew {
                    directory: "project".into(),
                    sdk: Some("sdk".into())
                }
            );
        }
        assert_eq!(
            parse_args(["mimir", "plugin", "dev", "project"]).unwrap(),
            Command::PluginDev {
                directory: "project".into(),
                locked: false
            }
        );
        for args in [
            ["mimir", "plugin", "dev", "project", "--locked"],
            ["mimir", "plugin", "dev", "--locked", "project"],
        ] {
            assert_eq!(
                parse_args(args).unwrap(),
                Command::PluginDev {
                    directory: "project".into(),
                    locked: true
                }
            );
        }
        for args in [
            vec!["mimir", "plugin", "new", "project", "--sdk"],
            vec!["mimir", "plugin", "new", "--sdk", "sdk"],
            vec!["mimir", "plugin", "new", "project", "--unknown"],
            vec![
                "mimir", "plugin", "new", "project", "--sdk", "sdk", "--sdk", "other",
            ],
            vec!["mimir", "plugin", "dev", "--locked"],
            vec!["mimir", "plugin", "dev", "project", "--locked", "--locked"],
            vec!["mimir", "plugin", "dev", "project", "extra"],
        ] {
            assert!(parse_args(args.clone()).is_err(), "{args:?}");
        }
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
    fn plugin_state_purge_command_removes_durable_namespace() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let project = tempdir.path().join("project");
        std::fs::create_dir(&project).expect("project should be created");
        let config_store = crate::config::ConfigStore::from_agent_dir(tempdir.path().join("agent"));
        let state = mimir_plugin::PluginStateService::new(
            config_store.agent_dir().join("plugin-state"),
            &project,
        );
        state
            .put(
                "com.example.plugin",
                mimir_plugin::StateScope::TrustedProject,
                b"key".to_vec(),
                None,
                b"value".to_vec(),
            )
            .expect("durable state should be written");

        purge_plugin_state_for_project(
            &config_store,
            &project,
            &PluginStatePurgeArgs {
                plugin_id: "com.example.plugin".to_string(),
                scope: mimir_plugin::StateScope::TrustedProject,
            },
        )
        .expect("human purge should succeed");

        let reopened = mimir_plugin::PluginStateService::new(
            config_store.agent_dir().join("plugin-state"),
            &project,
        );
        assert_eq!(
            reopened
                .get(
                    "com.example.plugin",
                    mimir_plugin::StateScope::TrustedProject,
                    b"key",
                )
                .expect("durable state should remain readable"),
            None
        );
    }

    #[test]
    fn selected_plugin_route_replaces_builtin_protocol_route() {
        assert_eq!(
            parse_args(["mimir", "plugin", "run", "example.frontend"]).unwrap(),
            Command::PluginRun("example.frontend".into())
        );
        assert!(parse_args(["mimir", "plugin", "run"]).is_err());
        assert!(parse_args(["mimir", "plugin", "run", "one", "two"]).is_err());
        assert!(parse_args(["mimir", "acp"]).is_err());
    }

    #[test]
    fn parse_tui_supports_project_trust_overrides() {
        assert_eq!(
            parse_args(["mimir", "--approve"]).unwrap(),
            Command::Tui {
                project_trust_override: Some(true),
                resume: None,
            }
        );
        assert_eq!(
            parse_args(["mimir", "--no-approve"]).unwrap(),
            Command::Tui {
                project_trust_override: Some(false),
                resume: None,
            }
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

    #[test]
    fn parse_version_supports_short_and_long_flags() {
        assert_eq!(
            parse_args(["mimir", "--version"]).unwrap(),
            Command::Version
        );
        assert_eq!(parse_args(["mimir", "-V"]).unwrap(), Command::Version);
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn parse_version_rejects_extra_arguments() {
        let error = parse_args(["mimir", "--version", "extra"]).unwrap_err();

        assert!(error.to_string().contains("unexpected argument"));
    }

    #[test]
    fn parse_run_defaults_to_build_text() {
        let command = parse_args(["mimir", "run", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.prompt, PromptSource::Text("hello".to_string()));
        assert_eq!(args.mode, SessionMode::Build);
        assert_eq!(args.project_trust_override, None);
        assert_eq!(args.output, OutputFormat::Text);
        assert_eq!(args.trace_dir, None);
        assert_eq!(args.run_timeout_seconds, None);
    }

    #[test]
    fn parse_run_supports_required_flags_and_stdin() {
        let command = parse_args([
            "mimir",
            "run",
            "--mode",
            "plan",
            "--output",
            "jsonl",
            "--trace-dir",
            "/tmp/traces",
            "-",
        ])
        .unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.prompt, PromptSource::Stdin);
        assert_eq!(args.mode, SessionMode::Plan);
        assert_eq!(args.project_trust_override, None);
        assert_eq!(args.output, OutputFormat::Jsonl);
        assert_eq!(args.trace_dir, Some(PathBuf::from("/tmp/traces")));
    }

    #[test]
    fn parse_run_accepts_positive_timeout() {
        let Command::Run(args) =
            parse_args(["mimir", "run", "--run-timeout-seconds", "900", "hello"])
                .expect("positive timeout should parse")
        else {
            panic!("expected run command");
        };
        assert_eq!(args.run_timeout_seconds, Some(900));
    }

    #[test]
    fn parse_run_rejects_invalid_timeouts() {
        for value in ["0", "-1", "not-a-number"] {
            let error = parse_args(["mimir", "run", "--run-timeout-seconds", value, "hello"])
                .expect_err("invalid timeout should fail");
            assert!(error.to_string().contains("run-timeout-seconds"));
        }
    }

    #[test]
    fn parse_run_supports_project_trust_overrides() {
        let command = parse_args(["mimir", "run", "--approve", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.project_trust_override, Some(true));

        let command = parse_args(["mimir", "run", "--no-approve", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.project_trust_override, Some(false));
    }

    #[test]
    fn parse_run_rejects_conflicting_project_trust_overrides() {
        assert!(parse_args(["mimir", "run", "--approve", "--no-approve", "hello"]).is_err());
    }

    #[test]
    fn parse_run_joins_unquoted_prompt_words() {
        let command = parse_args(["mimir", "run", "hello", "from", "mimir"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(
            args.prompt,
            PromptSource::Text("hello from mimir".to_string())
        );
    }

    #[test]
    fn parse_run_rejects_missing_prompt() {
        let error = parse_args(["mimir", "run"]).unwrap_err();

        assert!(error.to_string().contains("requires a prompt"));
    }
}
