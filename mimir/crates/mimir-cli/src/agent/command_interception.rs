use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex},
};

use mimir_agent::{
    InterceptionOwner, InterceptionPlacement, InterceptionRegistration, ObservationOwner,
    ObservationRegistration, SessionEvent, SessionObservation, SessionObservationBroker,
    ToolPreExecutionOutcome, TurnEvent, TurnStoppingOutcome,
};
use mimir_hooks::{
    CommandDecision, CommandInput, CommandOutput, CommandPoint, CommandProcess, CommandToolResult,
};
use serde_json::{Value, json};

pub(crate) struct CommandRegistrations {
    interceptions: Vec<InterceptionRegistration>,
    observations: Vec<ObservationRegistration>,
}

impl CommandRegistrations {
    /// Close admission to both listener families, then await all accepted calls.
    /// The host retains this future across cancellation of its cleanup wait.
    pub(crate) async fn retire(self) {
        let interceptions = futures::future::join_all(
            self.interceptions
                .into_iter()
                .map(InterceptionRegistration::retire),
        );
        let observations = futures::future::join_all(
            self.observations
                .into_iter()
                .map(ObservationRegistration::retire),
        );
        futures::join!(interceptions, observations);
    }
}

#[derive(Clone, Default)]
struct CommandObservationState {
    current_message_count: usize,
    request_message_count: usize,
    model: Option<String>,
}

impl CommandObservationState {
    fn ingest(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::Lifecycle(mimir_agent::LifecycleEvent::Loaded {
                message_count, ..
            }) => self.current_message_count = *message_count,
            SessionEvent::Context(mimir_agent::events::ContextEvent::Snapshot(snapshot)) => {
                self.current_message_count = snapshot.message_count;
            }
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                model,
                message_count,
                ..
            }) => {
                self.model = Some(model.clone());
                self.request_message_count = *message_count;
            }
            SessionEvent::Turn(TurnEvent::ModelResponseStarted { model, .. }) => {
                self.model = Some(model.clone());
            }
            _ => {}
        }
    }
}

type CommandObservationStates = BTreeMap<(String, String), CommandObservationState>;

fn ingest_observation(
    states: &mut CommandObservationStates,
    observation: &SessionObservation,
) -> CommandObservationState {
    let source = &observation.source;
    let state = states
        .entry((source.agent_id.clone(), source.run_id.clone()))
        .or_default();
    state.ingest(&observation.event);
    state.clone()
}

pub(crate) fn register(
    processes: Vec<CommandProcess>,
    interception: &mimir_agent::AgentInterception,
    observations: &SessionObservationBroker,
    session_id: &str,
    cwd: &Path,
) -> CommandRegistrations {
    let mut registrations = CommandRegistrations {
        interceptions: Vec::new(),
        observations: Vec::new(),
    };
    let mut pre_tool = Vec::new();
    let mut observed = BTreeMap::<CommandPoint, Vec<Arc<CommandProcess>>>::new();
    for process in processes {
        let process = Arc::new(process);
        match process.point() {
            CommandPoint::PreToolUse => pre_tool.push(process),
            CommandPoint::PostToolUse => registrations.interceptions.push(register_post_tool(
                interception,
                process,
                session_id,
                cwd,
            )),
            CommandPoint::PostToolBatch => registrations.interceptions.push(register_tool_batch(
                interception,
                process,
                session_id,
                cwd,
            )),
            point @ (CommandPoint::TurnStart
            | CommandPoint::BeforeModelRequest
            | CommandPoint::AfterModelResponse
            | CommandPoint::TurnComplete) => observed.entry(point).or_default().push(process),
        }
    }
    if !observed.is_empty() {
        registrations
            .observations
            .push(register_observer(observations, observed, cwd));
    }
    if !pre_tool.is_empty() {
        registrations.interceptions.push(register_pre_tool(
            interception,
            pre_tool,
            session_id,
            cwd,
        ));
    }
    registrations
}

fn register_pre_tool(
    interception: &mimir_agent::AgentInterception,
    processes: Vec<Arc<CommandProcess>>,
    session_id: &str,
    cwd: &Path,
) -> InterceptionRegistration {
    let owner = InterceptionOwner::native("configured-command:PreToolUse");
    let session_id = session_id.to_string();
    let cwd = cwd.to_path_buf();
    interception.intercept_tool_pre_execution(
        owner,
        InterceptionPlacement::Normal,
        move |mut candidate| {
            let processes = processes.clone();
            let session_id = session_id.clone();
            let cwd = cwd.clone();
            async move {
                let original_input = candidate.input.clone();
                let mut input = command_input(
                    CommandPoint::PreToolUse,
                    &session_id,
                    &cwd,
                    candidate.turn(),
                    candidate.message_count(),
                );
                input.tool_id = Some(candidate.tool_call_id().to_string());
                input.tool_name = Some(candidate.tool_name().to_string());
                input.tool_input = Some(original_input.clone());
                let output = run_pre_tool_processes(&processes, &input).await;
                candidate.context.extend(output.context);
                if let Some(update) = output.updated_input {
                    candidate.input = apply_input_update(&original_input, update);
                }
                let denial = match output.decision {
                    CommandDecision::Deny { reason } => Some(reason),
                    CommandDecision::NoOpinion | CommandDecision::Allow => None,
                };
                if let Some(mut reason) = denial {
                    if !candidate.context.is_empty() {
                        reason.push('\n');
                        reason.push_str(&candidate.context.join("\n"));
                    }
                    Ok(ToolPreExecutionOutcome::Deny(candidate, reason))
                } else {
                    Ok(ToolPreExecutionOutcome::Continue(candidate))
                }
            }
        },
    )
}

fn register_post_tool(
    interception: &mimir_agent::AgentInterception,
    process: Arc<CommandProcess>,
    session_id: &str,
    cwd: &Path,
) -> InterceptionRegistration {
    let owner = InterceptionOwner::native(format!("command:{}", process.name()));
    let session_id = session_id.to_string();
    let cwd = cwd.to_path_buf();
    interception.intercept_tool_post_execution(
        owner,
        InterceptionPlacement::Normal,
        move |mut completed| {
            let process = Arc::clone(&process);
            let session_id = session_id.clone();
            let cwd = cwd.clone();
            async move {
                let mut input = command_input(
                    CommandPoint::PostToolUse,
                    &session_id,
                    &cwd,
                    completed.turn(),
                    completed.message_count(),
                );
                input.tool_id = Some(completed.tool_call_id().to_string());
                input.tool_name = Some(completed.tool_name().to_string());
                input.tool_input = Some(completed.input().clone());
                input.tool_result = Some(completed.result.content.clone());
                input.tool_is_error = Some(completed.result.is_error);
                let output = process.run(&input).await;
                warn_ignored_control(&process, CommandPoint::PostToolUse, &output);
                completed.context.extend(output.context);
                Ok(completed)
            }
        },
    )
}

fn register_tool_batch(
    interception: &mimir_agent::AgentInterception,
    process: Arc<CommandProcess>,
    session_id: &str,
    cwd: &Path,
) -> InterceptionRegistration {
    let owner = InterceptionOwner::native(format!("command:{}", process.name()));
    let session_id = session_id.to_string();
    let cwd = cwd.to_path_buf();
    interception.intercept_turn_stopping(owner, InterceptionPlacement::Normal, move |stopping| {
        let process = Arc::clone(&process);
        let session_id = session_id.clone();
        let cwd = cwd.clone();
        async move {
            if stopping.tool_calls.is_empty() {
                return Ok(TurnStoppingOutcome::Continue);
            }
            let mut input = command_input(
                CommandPoint::PostToolBatch,
                &session_id,
                &cwd,
                stopping.turn,
                stopping.message_count,
            );
            input.tool_batch = stopping
                .tool_calls
                .iter()
                .map(|tool| CommandToolResult {
                    tool_name: tool.name.clone(),
                    tool_input: tool.input.clone(),
                    tool_result: tool.result.clone(),
                    tool_is_error: tool.is_error,
                })
                .collect();
            let output = process.run(&input).await;
            warn_ignored_control(&process, CommandPoint::PostToolBatch, &output);
            let steering = output.context.join("\n");
            if steering.trim().is_empty() {
                Ok(TurnStoppingOutcome::Continue)
            } else {
                Ok(TurnStoppingOutcome::Steer(steering))
            }
        }
    })
}

fn register_observer(
    broker: &SessionObservationBroker,
    processes: BTreeMap<CommandPoint, Vec<Arc<CommandProcess>>>,
    cwd: &Path,
) -> ObservationRegistration {
    let states = Arc::new(Mutex::new(CommandObservationStates::default()));
    let owner = ObservationOwner::native("configured-command:observations");
    let cwd = cwd.to_path_buf();
    broker.observe(owner, move |observation| {
        let processes = processes.clone();
        let cwd = cwd.clone();
        let states = Arc::clone(&states);
        async move {
            let state = {
                let mut states = states.lock().expect("command observation state lock");
                ingest_observation(&mut states, &observation)
            };
            run_observation_commands(&processes, &cwd, &observation, &state).await;
            Ok(())
        }
    })
}

async fn run_observation_commands(
    processes: &BTreeMap<CommandPoint, Vec<Arc<CommandProcess>>>,
    cwd: &Path,
    observation: &SessionObservation,
    state: &CommandObservationState,
) {
    for (point, point_processes) in processes {
        let Some(input) = observation_input(*point, cwd, observation, state) else {
            continue;
        };
        run_observation_processes(point_processes, &input).await;
    }
}

async fn run_observation_processes(processes: &[Arc<CommandProcess>], input: &CommandInput) {
    for process in processes {
        let output = process.run(input).await;
        warn_ignored_control(process, process.point(), &output);
    }
}

fn observation_input(
    point: CommandPoint,
    cwd: &Path,
    observation: &SessionObservation,
    state: &CommandObservationState,
) -> Option<CommandInput> {
    let turn = observation.source.turn.unwrap_or_default();
    let message_count = match point {
        CommandPoint::AfterModelResponse | CommandPoint::BeforeModelRequest => {
            state.request_message_count
        }
        _ => state.current_message_count,
    };
    let mut input = command_input(
        point,
        &observation.source.session_id,
        cwd,
        turn,
        message_count,
    );
    match (point, &observation.event) {
        (CommandPoint::TurnStart, SessionEvent::Turn(TurnEvent::Started { turn })) => {
            input.turn = *turn;
        }
        (
            CommandPoint::BeforeModelRequest,
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                turn,
                model,
                message_count,
                token_estimate,
                system_prompt_tokens,
                tool_definitions_tokens,
                conversation_history_tokens,
                tool_results_tokens,
                attachments_tokens,
                request_local_guidance,
                ..
            }),
        ) => {
            input.turn = *turn;
            input.message_count = *message_count;
            input.model = Some(json!({
                "model": model,
                "token_estimate": token_estimate,
                "system_prompt_tokens": system_prompt_tokens,
                "tool_definitions_tokens": tool_definitions_tokens,
                "conversation_history_tokens": conversation_history_tokens,
                "tool_results_tokens": tool_results_tokens,
                "attachments_tokens": attachments_tokens,
                "request_local_guidance": request_local_guidance,
            }));
        }
        (
            CommandPoint::AfterModelResponse | CommandPoint::TurnComplete,
            SessionEvent::Turn(TurnEvent::Completed {
                turn,
                stop_reason,
                usage,
            }),
        ) => {
            input.turn = *turn;
            input.model = Some(json!({
                "model": state.model,
                "stop_reason": stop_reason,
                "usage": usage,
            }));
        }
        _ => return None,
    }
    Some(input)
}

fn command_input(
    point: CommandPoint,
    session_id: &str,
    cwd: &Path,
    turn: u32,
    message_count: usize,
) -> CommandInput {
    let mut input = CommandInput::new(point, turn, message_count);
    input.session_id = Some(session_id.to_string());
    input.cwd = Some(cwd.to_path_buf());
    input
}

fn apply_input_update(original: &Value, update: Value) -> Value {
    match (original, update) {
        (Value::Object(original), Value::Object(update)) => {
            let mut effective = original.clone();
            effective.extend(update);
            Value::Object(effective)
        }
        (_, update) => update,
    }
}

async fn run_pre_tool_processes(
    processes: &[Arc<CommandProcess>],
    input: &CommandInput,
) -> CommandOutput {
    let mut combined = CommandOutput::default();
    for process in processes {
        let CommandOutput {
            decision,
            updated_input,
            context,
        } = process.run(input).await;
        match (&combined.decision, decision) {
            (CommandDecision::Deny { .. }, _) | (_, CommandDecision::NoOpinion) => {}
            (_, CommandDecision::Allow) => combined.decision = CommandDecision::Allow,
            (_, CommandDecision::Deny { reason }) => {
                combined.decision = CommandDecision::Deny { reason };
            }
        }
        if let Some(update) = updated_input {
            merge_input_update(&mut combined.updated_input, update);
        }
        combined.context.extend(context);
    }
    combined
}

fn merge_input_update(existing: &mut Option<Value>, update: Value) {
    let Some(current) = existing else {
        *existing = Some(update);
        return;
    };
    match (current, update) {
        (Value::Object(current), Value::Object(next)) => current.extend(next),
        (current, next) => *current = next,
    }
}

fn warn_ignored_control(process: &CommandProcess, point: CommandPoint, output: &CommandOutput) {
    if !matches!(output.decision, CommandDecision::NoOpinion) || output.updated_input.is_some() {
        tracing::warn!(
            command = process.name(),
            point = %point,
            "Command process control output ignored at observation/additive boundary"
        );
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use mimir_hooks::CommandDefinition;

    fn process(point: CommandPoint, name: &str, command: String) -> CommandProcess {
        CommandProcess::from_definition_with_source(
            point,
            CommandDefinition {
                enabled: true,
                name: Some(name.to_string()),
                matcher: None,
                command,
                timeout_seconds: 2,
            },
            None,
        )
        .expect("test command should be valid")
    }

    fn shell_path(path: &Path) -> String {
        format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
    }

    #[tokio::test]
    async fn observation_commands_share_one_registration_and_run_in_configuration_order() {
        let temp = tempfile::tempdir().unwrap();
        let log = temp.path().join("order.log");
        let log_path = shell_path(&log);
        let first = process(
            CommandPoint::TurnStart,
            "first",
            format!(
                "printf 'first-start\\n' >> {log_path}; sleep 0.1; printf 'first-end\\n' >> {log_path}"
            ),
        );
        let second = process(
            CommandPoint::TurnStart,
            "second",
            format!("printf 'second\\n' >> {log_path}"),
        );

        let interception = mimir_agent::AgentInterception::default();
        let observations = SessionObservationBroker::new();
        let registrations = register(
            vec![first.clone(), second.clone()],
            &interception,
            &observations,
            "session",
            temp.path(),
        );
        assert_eq!(registrations.observations.len(), 1);

        let processes = vec![Arc::new(first), Arc::new(second)];
        let input = command_input(CommandPoint::TurnStart, "session", temp.path(), 1, 0);
        run_observation_processes(&processes, &input).await;

        assert_eq!(
            std::fs::read_to_string(log).unwrap(),
            "first-start\nfirst-end\nsecond\n"
        );
    }

    #[tokio::test]
    async fn completed_event_orders_after_model_response_before_turn_complete() {
        let temp = tempfile::tempdir().unwrap();
        let log = temp.path().join("cross-point-order.log");
        let log_path = shell_path(&log);
        let after_model = Arc::new(process(
            CommandPoint::AfterModelResponse,
            "after-model",
            format!(
                "printf 'response-start\\n' >> {log_path}; sleep 0.1; printf 'response-end\\n' >> {log_path}"
            ),
        ));
        let turn_complete = Arc::new(process(
            CommandPoint::TurnComplete,
            "turn-complete",
            format!("printf 'turn-complete\\n' >> {log_path}"),
        ));
        let processes = BTreeMap::from([
            (CommandPoint::AfterModelResponse, vec![after_model]),
            (CommandPoint::TurnComplete, vec![turn_complete]),
        ]);
        let observation = SessionObservation {
            sequence: 1,
            source: mimir_agent::SessionObservationSource {
                command_invocation: None,
                session_id: "session".to_string(),
                run_id: "run".to_string(),
                agent_id: "agent".to_string(),
                parent_agent_id: None,
                turn: Some(1),
                model_attempt: Some(1),
                tool_call_id: None,
            },
            event: SessionEvent::Turn(TurnEvent::Completed {
                turn: 1,
                stop_reason: mimir_types::StopReason::EndTurn,
                usage: mimir_types::Usage::default(),
            }),
        };
        let state = CommandObservationState {
            current_message_count: 2,
            request_message_count: 1,
            model: Some("effective-model".to_string()),
        };

        run_observation_commands(&processes, temp.path(), &observation, &state).await;

        assert_eq!(
            std::fs::read_to_string(log).unwrap(),
            "response-start\nresponse-end\nturn-complete\n"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
    )]
    async fn interleaved_agent_observations_keep_command_state_in_each_lineage() {
        fn observation(
            sequence: u64,
            agent_id: &str,
            run_id: &str,
            parent_agent_id: Option<&str>,
            event: SessionEvent,
        ) -> SessionObservation {
            SessionObservation {
                sequence,
                source: mimir_agent::SessionObservationSource {
                    command_invocation: None,
                    session_id: "session".to_string(),
                    run_id: run_id.to_string(),
                    agent_id: agent_id.to_string(),
                    parent_agent_id: parent_agent_id.map(str::to_string),
                    turn: Some(1),
                    model_attempt: Some(1),
                    tool_call_id: None,
                },
                event,
            }
        }

        fn request_started(model: &str, message_count: usize) -> SessionEvent {
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                model: model.to_string(),
                reasoning_effort: None,
                turn: 1,
                message_count,
                token_estimate: 0,
                system_prompt_tokens: 0,
                tool_definitions_tokens: 0,
                conversation_history_tokens: 0,
                tool_results_tokens: 0,
                attachments_tokens: 0,
                request_local_guidance: Vec::new(),
                acceptance_pack_ids: Vec::new(),
                workspace_revision: 0,
                current_validation_count: 0,
                stale_validation_count: 0,
                stable_instructions_hash: String::new(),
                tool_schema_hash: String::new(),
                prompt_cache_key_hash: None,
                provider_session_id_hash: None,
            })
        }

        fn context_snapshot(message_count: usize) -> SessionEvent {
            SessionEvent::Context(mimir_agent::events::ContextEvent::Snapshot(
                mimir_agent::events::ContextSnapshot {
                    message_count,
                    ..Default::default()
                },
            ))
        }

        fn completed() -> SessionEvent {
            SessionEvent::Turn(TurnEvent::Completed {
                turn: 1,
                stop_reason: mimir_types::StopReason::EndTurn,
                usage: mimir_types::Usage::default(),
            })
        }

        let temp = tempfile::tempdir().unwrap();
        let log = temp.path().join("lineages.jsonl");
        let command = format!("{{ cat; printf '\\n'; }} >> {}", shell_path(&log));
        let processes = BTreeMap::from([
            (
                CommandPoint::AfterModelResponse,
                vec![Arc::new(process(
                    CommandPoint::AfterModelResponse,
                    "after-model",
                    command.clone(),
                ))],
            ),
            (
                CommandPoint::TurnComplete,
                vec![Arc::new(process(
                    CommandPoint::TurnComplete,
                    "turn-complete",
                    command,
                ))],
            ),
        ]);
        let parent_snapshot = observation(1, "parent", "parent-run", None, context_snapshot(11));
        let parent_request = observation(
            2,
            "parent",
            "parent-run",
            None,
            request_started("model-parent", 7),
        );
        let child_snapshot = observation(
            3,
            "child",
            "child-run",
            Some("parent"),
            context_snapshot(22),
        );
        let child_request = observation(
            4,
            "child",
            "child-run",
            Some("parent"),
            request_started("model-child", 19),
        );
        let parent_completed = observation(5, "parent", "parent-run", None, completed());
        let child_completed = observation(6, "child", "child-run", Some("parent"), completed());

        let mut states = CommandObservationStates::default();
        for observation in [
            parent_snapshot,
            parent_request,
            child_snapshot,
            child_request,
        ] {
            ingest_observation(&mut states, &observation);
        }
        let parent_state = ingest_observation(&mut states, &parent_completed);
        run_observation_commands(&processes, temp.path(), &parent_completed, &parent_state).await;
        let child_state = ingest_observation(&mut states, &child_completed);
        run_observation_commands(&processes, temp.path(), &child_completed, &child_state).await;

        let records = std::fs::read_to_string(log)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(records.len(), 4);
        for (record, (event, message_count, model)) in records.iter().zip([
            ("AfterModelResponse", 7, "model-parent"),
            ("TurnComplete", 11, "model-parent"),
            ("AfterModelResponse", 19, "model-child"),
            ("TurnComplete", 22, "model-child"),
        ]) {
            assert_eq!(record["event"], event);
            assert_eq!(record["message_count"], message_count);
            assert_eq!(record["model"]["model"], model);
        }
    }

    #[tokio::test]
    async fn pre_tool_commands_fold_outputs_against_one_immutable_input() {
        let temp = tempfile::tempdir().unwrap();
        let original = serde_json::json!({ "keep": true, "value": "original" });
        let cases = [
            (
                "first",
                r#"{"decision":"deny","reason":"first deny","updatedInput":"scalar","context":["first"]}"#,
            ),
            (
                "second",
                r#"{"decision":"allow","updatedInput":{"second":2},"context":["second"]}"#,
            ),
            (
                "third",
                r#"{"updatedInput":{"third":3},"context":["third"]}"#,
            ),
        ];
        let mut logs = Vec::new();
        let mut processes = Vec::new();
        for (name, envelope) in cases {
            let log = temp.path().join(format!("{name}.json"));
            let command = format!("cat > {}; printf '%s' '{}'", shell_path(&log), envelope);
            logs.push(log);
            processes.push(Arc::new(process(CommandPoint::PreToolUse, name, command)));
        }
        let mut input = command_input(CommandPoint::PreToolUse, "session", temp.path(), 3, 7);
        input.tool_id = Some("tool-1".to_string());
        input.tool_name = Some("shell".to_string());
        input.tool_input = Some(original.clone());

        let output = run_pre_tool_processes(&processes, &input).await;

        assert_eq!(
            output.decision,
            CommandDecision::Deny {
                reason: "first deny".to_string()
            }
        );
        assert_eq!(
            output.updated_input,
            Some(serde_json::json!({ "second": 2, "third": 3 }))
        );
        assert_eq!(output.context, ["first", "second", "third"]);
        assert_eq!(
            apply_input_update(&original, output.updated_input.unwrap()),
            serde_json::json!({
                "keep": true,
                "value": "original",
                "second": 2,
                "third": 3
            })
        );
        for log in logs {
            let observed: Value =
                serde_json::from_str(&std::fs::read_to_string(log).unwrap()).unwrap();
            assert_eq!(observed["tool_input"], original);
        }
    }
}
