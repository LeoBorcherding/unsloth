use color_eyre::eyre::{Result, WrapErr, eyre};
use mimir_agent::{
    SessionMode,
    turn_mode::{BuildSubmode, ModeSelectionOrigin, SelectedMode, TurnMode},
};

use crate::session::SessionConfig;

mod args;
mod events;
mod runner;

#[cfg(test)]
use crate::runtime::{SessionEventPersistence, SessionHostFollowUp, next_subagent_follow_up_for};
#[allow(unused_imports)]
pub(crate) use args::{AcpArgs, Command, ContractDumpArgs, PluginStatePurgeArgs, RunArgs};
use args::{ContractDumpFormat, USAGE};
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

pub(crate) async fn dump_contract(
    runtime: crate::runtime::RuntimeHost,
    args: &ContractDumpArgs,
) -> Result<()> {
    let cwd = std::env::current_dir().wrap_err("failed to resolve current directory")?;
    let config_store = crate::config::ConfigStore::from_env();
    let (session_config, _) = SessionConfig::for_cwd_with_launch_options(
        &config_store,
        cwd,
        None,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    for warning in runtime.start_plugins(&session_config.cwd).await? {
        eprintln!("Plugin warning: {warning}");
    }
    let selection = contract_dump_selection(args, &session_config)?;
    let (mut host, _) = runtime
        .open_session(
            crate::runtime::SessionHostOpen {
                session_config,
                mode: args.mode,
                frontend: crate::runtime::SessionFrontend::Headless,
                interactive: args.interactive,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await?;
    let tools = crate::agent::tools::tool_view_for_agent(
        &host.tool_catalog,
        args.interactive,
        false,
        true,
        None,
        true,
    )
    .snapshot();
    let tool_contracts = tools
        .iter()
        .filter(|tool| crate::agent::tools::mimir_tool_visible(selection, tool.tool()))
        .map(|tool| tool.descriptor().contract().clone())
        .collect::<Vec<_>>();

    let contract = mimir_agent::contract::render_agent_contract(
        &mimir_agent::contract::AgentContractOptions {
            mode_selection: selection,
            provider: Some(args.provider.clone()),
            working_directory: Some(host.session_config.cwd.display().to_string()),
            prompt_context: host.prompt_context_snapshot(),
            ..Default::default()
        },
        tool_contracts,
    );
    let result = match args.format {
        ContractDumpFormat::Json => print_contract_json(&contract),
        ContractDumpFormat::Markdown => {
            println!(
                "# Agent Contract\n\n## Stable Instructions\n\n{}\n",
                contract.stable_instructions
            );
            if let Some(request_local) = &contract.request_local_instructions {
                println!("## Request-Local Instructions\n\n{request_local}\n");
            }
            println!("## Tools");
            for tool in &contract.tools {
                println!("\n### {}\n\n{}", tool.name, tool.description);
                println!(
                    "\n```json\n{}\n```",
                    serde_json::to_string_pretty(&tool.input_schema)?
                );
            }
            Ok(())
        }
    };
    let shutdown = host.shutdown().await;
    if result.is_ok() && !shutdown.completed() {
        return Err(eyre!("contract dump host did not shut down cleanly"));
    }
    result
}

fn contract_dump_selection(
    args: &ContractDumpArgs,
    session: &SessionConfig,
) -> Result<SelectedMode> {
    if args.mode == SessionMode::Plan && args.submode.is_some() {
        return Err(eyre!("--submode is only valid with --mode build"));
    }
    if args.mode == SessionMode::Build
        && args.submode == Some(BuildSubmode::Brainstorm)
        && (!args.interactive || !session.brainstorm_mode_enabled)
    {
        return Err(eyre!(
            "--submode brainstorm requires --interactive and brainstormModeEnabled=true"
        ));
    }
    Ok(SelectedMode::new(
        contract_dump_turn_mode(args),
        ModeSelectionOrigin::Requested,
    ))
}

fn contract_dump_turn_mode(args: &ContractDumpArgs) -> TurnMode {
    match args.mode {
        SessionMode::Build => TurnMode::Build(args.submode.unwrap_or(BuildSubmode::Code)),
        SessionMode::Plan => TurnMode::Plan,
    }
}

fn print_contract_json(contract: &mimir_agent::contract::AgentContract) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(contract)?);
    Ok(())
}

#[cfg(test)]
fn contract_dump_tools(
    session: &crate::session::SessionConfig,
    interactive: bool,
) -> mimir_tools::ToolCatalogSnapshot {
    let runs = crate::subagents::runs::SubagentRuns::new(
        session.id.clone(),
        session.subagents.max_concurrent,
        |_| {},
    );
    let tools =
        crate::agent::tools::session_tool_catalog(session, runs, crate::mcp::McpRuntime::empty());
    crate::agent::tools::tool_view_for_agent(&tools.catalog, interactive, false, true, None, true)
        .snapshot()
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
        let input = RunInput::subagent_completion_follow_up(first_batch)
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
        let follow_up =
            RunInput::subagent_completion_follow_up(Vec::new()).with_execution_window(window);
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
                project_trust_override: None
            }
        );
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
    fn parse_acp_supports_project_trust_overrides_only() {
        assert_eq!(
            parse_args(["mimir", "acp"]).unwrap(),
            Command::Acp(AcpArgs {
                project_trust_override: None,
            })
        );
        assert_eq!(
            parse_args(["mimir", "acp", "--approve"]).unwrap(),
            Command::Acp(AcpArgs {
                project_trust_override: Some(true),
            })
        );
        assert_eq!(
            parse_args(["mimir", "acp", "--no-approve"]).unwrap(),
            Command::Acp(AcpArgs {
                project_trust_override: Some(false),
            })
        );
        assert!(parse_args(["mimir", "acp", "--approve", "--no-approve"]).is_err());
        assert!(parse_args(["mimir", "acp", "unexpected"]).is_err());
    }

    #[test]
    fn parse_tui_supports_project_trust_overrides() {
        assert_eq!(
            parse_args(["mimir", "--approve"]).unwrap(),
            Command::Tui {
                project_trust_override: Some(true)
            }
        );
        assert_eq!(
            parse_args(["mimir", "--no-approve"]).unwrap(),
            Command::Tui {
                project_trust_override: Some(false)
            }
        );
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

    #[test]
    fn parse_contract_dump_supports_interactivity_flags() {
        let command = parse_args([
            "mimir",
            "contract",
            "dump",
            "--mode",
            "build",
            "--provider",
            "openai",
        ])
        .unwrap();

        let Command::ContractDump(args) = command else {
            panic!("expected contract dump command");
        };
        assert!(args.interactive);
        assert_eq!(args.submode, None);

        let command = parse_args([
            "mimir",
            "contract",
            "dump",
            "--mode",
            "build",
            "--submode",
            "run-verify",
            "--provider",
            "openai",
        ])
        .unwrap();

        let Command::ContractDump(args) = command else {
            panic!("expected contract dump command");
        };
        assert_eq!(args.submode, Some(BuildSubmode::RunVerify));

        let command = parse_args([
            "mimir",
            "contract",
            "dump",
            "--mode",
            "plan",
            "--provider",
            "anthropic",
            "--headless",
            "--format",
            "json",
        ])
        .unwrap();

        let Command::ContractDump(args) = command else {
            panic!("expected contract dump command");
        };
        assert!(!args.interactive);
        assert_eq!(args.mode, SessionMode::Plan);
        assert_eq!(args.format, ContractDumpFormat::Json);
    }

    #[test]
    fn contract_dump_tools_include_ask_user_only_when_interactive() {
        let tempdir = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        let interactive = contract_dump_tools(&session, true);
        let headless = contract_dump_tools(&session, false);

        assert!(
            interactive
                .iter()
                .any(|tool| tool.name() == mimir_tools::tool_names::ASK_USER)
        );
        assert!(
            !headless
                .iter()
                .any(|tool| tool.name() == mimir_tools::tool_names::ASK_USER)
        );
    }

    #[test]
    fn contract_dump_visibility_exposes_unified_shell() {
        let tempdir = tempfile::tempdir().unwrap();
        let args = ContractDumpArgs {
            mode: SessionMode::Build,
            submode: None,
            provider: "anthropic".to_string(),
            interactive: false,
            format: ContractDumpFormat::Json,
        };
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        let selection = contract_dump_selection(&args, &session).unwrap();
        let visible_names = contract_dump_tools(&session, false)
            .iter()
            .filter(|tool| crate::agent::tools::mimir_tool_visible(selection, tool.tool()))
            .map(|tool| tool.name().to_string())
            .collect::<Vec<_>>();

        assert!(visible_names.contains(&mimir_tools::tool_names::SHELL.to_string()));
        assert!(
            !visible_names
                .iter()
                .any(|name| name == "bash" || name == "powershell")
        );
    }

    #[test]
    fn contract_dump_default_build_uses_single_code_mode() {
        let tempdir = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        session.brainstorm_mode_enabled = true;
        let interactive_args = ContractDumpArgs {
            mode: SessionMode::Build,
            submode: None,
            provider: "openai".to_string(),
            interactive: true,
            format: ContractDumpFormat::Json,
        };

        let selection = contract_dump_selection(&interactive_args, &session).unwrap();

        assert_eq!(
            selection,
            SelectedMode::new(
                TurnMode::Build(BuildSubmode::Code),
                ModeSelectionOrigin::Requested,
            )
        );
    }

    #[test]
    fn contract_dump_renders_each_build_submode() {
        let tempdir = tempfile::tempdir().unwrap();

        let mut expected_tools = None;
        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::Investigate,
            BuildSubmode::Brainstorm,
            BuildSubmode::RunVerify,
            BuildSubmode::Code,
        ] {
            let args = ContractDumpArgs {
                mode: SessionMode::Build,
                submode: Some(submode),
                provider: "openai".to_string(),
                interactive: false,
                format: ContractDumpFormat::Markdown,
            };

            let args = ContractDumpArgs {
                interactive: true,
                ..args
            };
            let mut session = SessionConfig::with_id(tempdir.path(), "contract-dump");
            session.brainstorm_mode_enabled = true;
            let tools = contract_dump_tools(&session, true);
            let selection = contract_dump_selection(&args, &session).unwrap();
            let tool_contracts = tools
                .iter()
                .filter(|tool| crate::agent::tools::mimir_tool_visible(selection, tool.tool()))
                .map(|tool| tool.descriptor().contract().clone())
                .collect::<Vec<_>>();

            let visible_names = tool_contracts
                .iter()
                .map(|tool| tool.name.clone())
                .collect::<Vec<_>>();
            if let Some(expected) = &expected_tools {
                assert_eq!(
                    &visible_names, expected,
                    "tool surface changed for {submode:?}"
                );
            } else {
                expected_tools = Some(visible_names);
            }
            let contract = mimir_agent::contract::render_agent_contract(
                &mimir_agent::contract::AgentContractOptions {
                    mode_selection: selection,
                    provider: Some(args.provider.clone()),
                    working_directory: Some(tempdir.path().display().to_string()),
                    request_guidance: Vec::new(),
                    ..Default::default()
                },
                tool_contracts,
            );

            assert!(
                contract
                    .request_local_instructions
                    .as_deref()
                    .unwrap_or_default()
                    .contains(submode.mode_id())
            );
        }
    }

    #[test]
    fn contract_dump_renders_plan_contract_and_brave_shell_surface() {
        let tempdir = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump-plan");
        let args = ContractDumpArgs {
            mode: SessionMode::Plan,
            submode: None,
            provider: "openai".to_string(),
            interactive: true,
            format: ContractDumpFormat::Markdown,
        };
        let tools = contract_dump_tools(&session, false);
        let selection = contract_dump_selection(&args, &session).unwrap();
        let tool_contracts = tools
            .iter()
            .filter(|tool| crate::agent::tools::mimir_tool_visible(selection, tool.tool()))
            .map(|tool| tool.descriptor().contract().clone())
            .collect::<Vec<_>>();
        let contract = mimir_agent::contract::render_agent_contract(
            &mimir_agent::contract::AgentContractOptions {
                mode_selection: selection,
                provider: Some(args.provider),
                working_directory: Some(tempdir.path().display().to_string()),
                ..Default::default()
            },
            tool_contracts,
        );

        assert!(
            contract
                .stable_instructions
                .contains("You are operating in [PLAN] mode.")
        );
        assert!(
            contract
                .stable_instructions
                .contains("## EVIDENCE-LED INVESTIGATION")
        );
        assert!(
            contract
                .stable_instructions
                .contains("There are no mandatory question rounds")
        );
        assert!(contract.stable_instructions.contains("brave-by-default"));
        assert!(contract.tools.iter().any(|tool| {
            tool.name == mimir_tools::tool_names::SHELL
                && tool.description.contains("no built-in command allowlist")
        }));
        let submit = contract
            .tools
            .iter()
            .find(|tool| tool.name == mimir_tools::tool_names::SUBMIT)
            .expect("Plan contract dump should expose submit");
        assert_eq!(
            submit.input_schema["required"],
            serde_json::json!(["proposal"])
        );
        assert!(submit.input_schema["properties"]["proposal"].is_object());
        assert!(submit.input_schema["properties"]["delivery_plan"].is_object());
        assert!(!contract.stable_instructions.contains("<COMMAND>"));
        assert!(!contract.stable_instructions.contains("<UPDATE>"));
    }

    #[test]
    fn contract_dump_requires_interactive_brainstorm() {
        let tempdir = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        session.brainstorm_mode_enabled = true;
        let headless_args = ContractDumpArgs {
            mode: SessionMode::Build,
            submode: Some(BuildSubmode::Brainstorm),
            provider: "openai".to_string(),
            interactive: false,
            format: ContractDumpFormat::Markdown,
        };

        let error = contract_dump_selection(&headless_args, &session)
            .expect_err("headless brainstorm dump should be rejected");

        assert!(error.to_string().contains("--interactive"));
    }

    #[test]
    fn contract_dump_rejects_submode_for_plan() {
        let tempdir = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        let args = ContractDumpArgs {
            mode: SessionMode::Plan,
            submode: Some(BuildSubmode::Code),
            provider: "openai".to_string(),
            interactive: true,
            format: ContractDumpFormat::Markdown,
        };

        let error = contract_dump_selection(&args, &session)
            .expect_err("plan mode should not accept build submodes");

        assert!(error.to_string().contains("--mode build"));
    }
}
