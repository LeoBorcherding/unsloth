//! Lightweight mode router for each Build request.

use mimir_provider::{CompletionRequest, Provider, ProviderOptions};
use mimir_tools::{
    RuntimeObservation, RuntimeObservationKind, ToolRuntimeState, WorkspaceRuntimeState,
    status_update::StatusItemStatus,
};
use mimir_types::{
    BuildSubmode, Message, SelectedMode, TurnMode, Usage, text::truncate_middle_with_marker,
};
use std::{fmt::Write as _, sync::Arc};

use super::spec::{decision_ordered_specs, default_build_selection};
use crate::RunInput;

pub(super) const ROUTER_MAX_TASK_CHARS: usize = 6_000;
pub(super) const ROUTER_MAX_RECENT_MESSAGES: usize = 6;
pub(super) const ROUTER_MAX_RECENT_MESSAGE_CHARS: usize = 1_000;
const ROUTER_MAX_OBSERVATIONS: usize = 6;
const ROUTER_MAX_STATUS_TEXT_CHARS: usize = 240;
const ROUTER_MAX_TOKENS: u32 = 128;
pub(super) const ROUTER_TRUNCATION_MARKER: &str = "\n...[middle truncated]...\n";

/// Compact execution evidence supplied to the request router.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RoutingContext {
    current_mode: Option<TurnMode>,
    work_status: Option<RoutingWorkStatus>,
    latest_command: Option<RoutingCommandOutcome>,
    workspace: WorkspaceRuntimeState,
    recent_observations: Vec<RuntimeObservation>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RoutingWorkStatus {
    terminal: bool,
    completed: usize,
    in_progress: usize,
    pending: usize,
    failed: usize,
    cancelled: usize,
    active: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RoutingCommandOutcome {
    summary: String,
    failed: bool,
}

impl RoutingContext {
    pub(crate) fn assemble(
        runtime: &ToolRuntimeState,
        active_selection: Option<&SelectedMode>,
    ) -> Self {
        let retained_observations = runtime.runtime_observations(usize::MAX);
        let latest_command = retained_observations
            .iter()
            .rev()
            .find(|observation| observation.kind == RuntimeObservationKind::Shell)
            .map(|observation| RoutingCommandOutcome {
                summary: observation.summary.clone(),
                failed: observation.is_error,
            });
        let workspace = runtime.workspace_runtime_state();
        let recent_observations = retained_observations
            .into_iter()
            .rev()
            .take(ROUTER_MAX_OBSERVATIONS)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let work_status = runtime.get_status_update().map(|snapshot| {
            let count = |status| {
                snapshot
                    .items
                    .iter()
                    .filter(|item| item.status == status)
                    .count()
            };
            RoutingWorkStatus {
                terminal: snapshot.items.iter().all(|item| item.status.is_terminal()),
                completed: count(StatusItemStatus::Completed),
                in_progress: count(StatusItemStatus::InProgress),
                pending: count(StatusItemStatus::Pending),
                failed: count(StatusItemStatus::Failed),
                cancelled: count(StatusItemStatus::Cancelled),
                active: snapshot
                    .items
                    .iter()
                    .find(|item| item.status == StatusItemStatus::InProgress)
                    .map(|item| {
                        truncate_middle_with_marker(
                            &item.active_form,
                            ROUTER_MAX_STATUS_TEXT_CHARS,
                            " ... [truncated] ... ",
                        )
                    }),
            }
        });

        Self {
            current_mode: active_selection.map(|selection| selection.mode()),
            work_status,
            latest_command,
            workspace,
            recent_observations,
        }
    }
}

/// Classifier provider and model used for mode routing.
pub struct ModeRouter {
    runtime: crate::model_runtime::ModelRuntime,
    selection: mimir_provider::catalog::CatalogModel,
    _registration: Option<mimir_provider::catalog::ProviderRegistration>,
    options: ProviderOptions,
    cache_scope_id: String,
    session_id: String,
}

pub(crate) struct ModeRoutingResult {
    pub mode: TurnMode,
    pub usage: Usage,
}

impl ModeRouter {
    /// Creates a mode router.
    ///
    /// # Panics
    /// Panics if the provider identity or model descriptor is invalid.
    #[must_use]
    pub fn new(
        provider: Arc<dyn Provider>,
        model: impl Into<String>,
        options: ProviderOptions,
    ) -> Self {
        let model = model.into();
        let provider_id = provider.name().to_string();
        let descriptor = mimir_provider::catalog::ModelDescriptor {
            id: model.clone(),
            name: None,
            context_window: Some(provider.context_window(&model)),
            max_output_tokens: Some(ROUTER_MAX_TOKENS),
            capabilities: provider.capabilities(&model),
            thinking_level_map: None,
            thinking_toggle: false,
            cache_hints: provider.cache_hint_policy(),
        };
        let catalog = mimir_provider::catalog::ModelProviderCatalog::new();
        let factory = Arc::new(mimir_provider::catalog::NativeProviderFactory::from_models(
            vec![(descriptor.clone(), provider)],
        ));
        let registration = catalog
            .register_models("native-router", &provider_id, factory, vec![descriptor])
            .expect("direct router model must be valid");
        let selection = catalog
            .model(&format!("{provider_id}/{model}"))
            .expect("newly registered router model must resolve");
        Self {
            runtime: crate::model_runtime::ModelRuntime::new(catalog),
            selection,
            _registration: Some(registration),
            options,
            cache_scope_id: String::new(),
            session_id: String::new(),
        }
    }

    /// Creates a mode router pinned to the selected catalog snapshot.
    ///
    /// # Errors
    /// Returns an error if the qualified model is not visible in the catalog.
    pub fn new_catalog(
        catalog: mimir_provider::catalog::ModelProviderCatalog,
        model: impl Into<String>,
        options: ProviderOptions,
    ) -> mimir_types::Result<Self> {
        let runtime = crate::model_runtime::ModelRuntime::new(catalog);
        let selection = runtime.resolve(&model.into())?;
        Ok(Self {
            runtime,
            selection,
            _registration: None,
            options,
            cache_scope_id: String::new(),
            session_id: String::new(),
        })
    }

    pub(crate) fn with_cache_identity(mut self, scope_id: String, session_id: String) -> Self {
        self.cache_scope_id = scope_id;
        self.session_id = session_id;
        self
    }

    /// Returns the classifier provider name.
    #[must_use]
    pub fn provider_name(&self) -> &str {
        &self.selection.provider_id
    }

    /// Returns the classifier model.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.selection.model.id
    }

    /// Classifies one Build request into one active workflow.
    ///
    /// # Errors
    /// Returns provider errors. Unparseable responses safely fall back to Code.
    #[expect(
        clippy::result_large_err,
        reason = "routing failures retain typed provider diagnostics and observed usage"
    )]
    pub(crate) async fn classify(
        &self,
        input: &RunInput,
        messages: &[Message],
        context: &RoutingContext,
        brainstorm_enabled: bool,
        observed_usage: &mut Option<mimir_types::Usage>,
    ) -> std::result::Result<ModeRoutingResult, crate::CompletionFailure> {
        let stable_instructions = router_system_prompt(brainstorm_enabled);
        let stable_hash = crate::cache_affinity::shape_hash(&stable_instructions);
        let tool_hash = crate::cache_affinity::shape_hash("[]");
        let policy = self.selection.model.cache_hints;
        let mut options = self.options.clone();
        options.cache_affinity = crate::cache_affinity::for_request(
            crate::cache_affinity::CacheIdentity {
                scope_id: &self.cache_scope_id,
                session_id: &self.session_id,
                provider_id: &self.selection.provider_id,
                model: &self.selection.model.id,
                lane: "classifier",
                stable_prompt_hash: &stable_hash,
                tool_schema_hash: &tool_hash,
            },
            policy,
        );
        options.prompt_cache_breakpoint = policy.prompt_cache_breakpoint;
        options.local_cache_prompt = policy.local_cache_prompt;
        let request = CompletionRequest {
            model: self.selection.id.clone(),
            messages: vec![Message::user(router_user_message(input, messages, context))],
            instructions: mimir_provider::CompletionInstructions {
                stable: Some(stable_instructions),
                request_local: None,
            },
            tools: Vec::new(),
            max_tokens: ROUTER_MAX_TOKENS,
            temperature: Some(0.0),
            stop_sequences: Vec::new(),
            options,
        };
        let invocation = mimir_provider::catalog::InvocationContext {
            workspace: std::path::PathBuf::from("."),
            workspace_id: ".".to_string(),
            session_id: Some(self.session_id.clone()),
            conversation_revision: None,
            operation_id: uuid::Uuid::new_v4().to_string(),
            deadline: None,
            cancellation: tokio_util::sync::CancellationToken::new(),
        };
        let mut stream = self
            .runtime
            .complete_exact(&self.selection, request, invocation)
            .await
            .map_err(|error| crate::CompletionFailure { error, usage: None })?;
        let mut accumulator = mimir_provider::StreamAccumulator::new();
        while let Some(event) = stream.recv().await {
            if let mimir_types::StreamEvent::Error { failure } = &event {
                return Err(crate::CompletionFailure {
                    error: mimir_types::MimirError::ProviderStream {
                        failure: failure.clone(),
                    },
                    usage: observed_usage.clone(),
                });
            }
            let reports_usage = matches!(
                event,
                mimir_types::StreamEvent::MessageDelta { usage: Some(_), .. }
            );
            accumulator.process_event(event);
            if reports_usage {
                *observed_usage = Some(accumulator.usage().clone());
            }
        }
        let outcome = stream.finish().await;
        if let Some(usage) = &outcome.usage {
            *observed_usage = Some(usage.clone());
        }
        let response = accumulator
            .into_response()
            .and_then(|response| outcome.apply(response))
            .map_err(|error| crate::CompletionFailure {
                error,
                usage: observed_usage.clone(),
            })?;
        Ok(ModeRoutingResult {
            mode: parse_router_response(&response.message.display_text(), brainstorm_enabled),
            usage: response.usage,
        })
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "the routing prompt assembles all explicitly labelled context sections together"
)]
#[expect(
    clippy::similar_names,
    reason = "these names distinguish established domain concepts whose spelling is naturally similar"
)]
fn router_user_message(input: &RunInput, messages: &[Message], context: &RoutingContext) -> String {
    let mut text = String::new();
    text.push_str("## CURRENT USER REQUEST\n");
    text.push_str(&truncate_middle_with_marker(
        input.visible_text(),
        ROUTER_MAX_TASK_CHARS,
        ROUTER_TRUNCATION_MARKER,
    ));
    text.push_str("\n\n## ACTIVE TASK CONTEXT\nRequest kind: ");
    text.push_str(prompt_intent_label(input.prompt_intent()));
    text.push_str("\nCurrent mode: ");
    if let Some(mode) = context.current_mode {
        text.push('[');
        text.push_str(mode.mode_id());
        text.push(']');
    } else {
        text.push_str("none");
    }
    if let Some(status) = &context.work_status {
        let _ = write!(
            text,
            "\nWork status: {}; {} completed, {} in progress, {} pending, {} failed, {} cancelled",
            if status.terminal {
                "terminal"
            } else {
                "active"
            },
            status.completed,
            status.in_progress,
            status.pending,
            status.failed,
            status.cancelled,
        );
        if let Some(active) = &status.active {
            let _ = write!(text, "; current: {active}");
        }
    }
    if let Some(command) = &context.latest_command {
        let _ = write!(
            text,
            "\nLatest command outcome: {} — {}",
            if command.failed {
                "failed"
            } else {
                "completed"
            },
            command.summary
        );
    }
    let current_validations = context
        .workspace
        .validations
        .iter()
        .filter(|validation| validation.revision == context.workspace.revision)
        .count();
    let stale_validations = context
        .workspace
        .validations
        .len()
        .saturating_sub(current_validations);
    let _ = write!(
        text,
        "\nWorkspace revision: {}; validations: {current_validations} current, {stale_validations} stale",
        context.workspace.revision
    );
    if !context.workspace.mutations.is_empty() {
        text.push_str("\nRecent mutations:");
        for mutation in context.workspace.mutations.iter().rev().take(4).rev() {
            let paths = mutation
                .paths
                .iter()
                .take(4)
                .map(|path| {
                    truncate_middle_with_marker(
                        path,
                        ROUTER_MAX_STATUS_TEXT_CHARS,
                        " ... [truncated] ... ",
                    )
                })
                .collect::<Vec<_>>();
            let _ = write!(
                text,
                "\n- r{} {}: {}",
                mutation.revision,
                truncate_middle_with_marker(
                    &mutation.tool_name,
                    ROUTER_MAX_STATUS_TEXT_CHARS,
                    " ... [truncated] ... ",
                ),
                paths.join(", ")
            );
        }
    }
    if !context.workspace.validations.is_empty() {
        text.push_str("\nRecent validations:");
        for validation in context.workspace.validations.iter().rev().take(4).rev() {
            let freshness = if validation.revision == context.workspace.revision {
                "current"
            } else {
                "stale"
            };
            let outcome = if validation.succeeded {
                "passed"
            } else {
                "failed"
            };
            let _ = write!(
                text,
                "\n- {freshness} r{} {outcome}: {}",
                validation.revision,
                truncate_middle_with_marker(
                    &validation.command,
                    ROUTER_MAX_STATUS_TEXT_CHARS,
                    " ... [truncated] ... "
                )
            );
        }
    }
    if !context.recent_observations.is_empty() {
        text.push_str("\nRecent runtime evidence:");
        for observation in &context.recent_observations {
            let _ = write!(
                text,
                "\n- r{} {}:{}{} — {}",
                observation.workspace_revision,
                observation.kind.label(),
                observation.tool_name,
                if observation.is_error { " failed" } else { "" },
                observation.summary,
            );
        }
    }

    let recent = messages
        .iter()
        .rev()
        .filter_map(|message| {
            let role = match message {
                Message::User(_) => "user",
                Message::Assistant(_) => "assistant",
                Message::System(_) | Message::ToolResult(_) => return None,
            };
            let content = message.display_text();
            (!content.trim().is_empty()).then_some((role, content))
        })
        .take(ROUTER_MAX_RECENT_MESSAGES)
        .collect::<Vec<_>>();
    if !recent.is_empty() {
        text.push_str("\n\n## RECENT TASK TRANSCRIPT\n");
        for (role, content) in recent.into_iter().rev() {
            text.push_str("\n### ");
            text.push_str(role);
            text.push('\n');
            text.push_str(&truncate_middle_with_marker(
                &content,
                ROUTER_MAX_RECENT_MESSAGE_CHARS,
                ROUTER_TRUNCATION_MARKER,
            ));
            text.push('\n');
        }
    }
    text
}

const fn prompt_intent_label(intent: mimir_types::PromptIntent) -> &'static str {
    match intent {
        mimir_types::PromptIntent::Fresh => "fresh",
        mimir_types::PromptIntent::Ask => "ask",
        mimir_types::PromptIntent::Continue => "continue",
        mimir_types::PromptIntent::RealtimeFollowUp => "realtime_follow_up",
    }
}

fn router_system_prompt(brainstorm_enabled: bool) -> String {
    let mut known_modes = String::new();
    for spec in decision_ordered_specs()
        .into_iter()
        .filter(|spec| brainstorm_enabled || spec.mode != BuildSubmode::Brainstorm)
    {
        write!(
            known_modes,
            "\n- [{}] - {}: {}.",
            spec.mode.mode_id(),
            spec.title,
            spec.router_trigger
        )
        .expect("writing to a String cannot fail");
    }
    let brainstorm_fallback = if brainstorm_enabled {
        ""
    } else {
        "\n- Brainstorm mode is unavailable; select [CODE] for large unclear feature work."
    };
    format!(
        "You are Mimir's mode router. Select exactly one active mode for the effective latest request.\n\n\
         Return ONLY one exact line:\nMODE: [MODE]\n\n\
         Known modes:{known_modes}\n\n\
         Rules:\n\
         - Route every request anew. The current mode is context, not a lock.\n\
         - Interpret short follow-ups using the recent task transcript, work status, command outcome, file-change flag, and runtime evidence.\n\
         - Select the workflow whose guidance best fits the effective latest request; workflows never change tool availability.\n\
         - Select [RUN_VERIFY] for explicit requests to run tests, an app, or commands and report evidence.\n\
         - After failed execution, select [CODE] for ambiguous corrective follow-ups such as `fix it`.\n\
         - Select [INVESTIGATE] for explanation or evidence gathering without requested implementation.\n\
         - Select [CODE] for implementation, setup/configuration, and whenever coding scope is ambiguous.{brainstorm_fallback}"
    )
}

fn parse_router_response(text: &str, brainstorm_enabled: bool) -> TurnMode {
    mode_from_response(text, brainstorm_enabled).unwrap_or_else(|| {
        default_build_selection()
            .single_mode()
            .expect("the default Build candidate set contains one mode")
    })
}

fn mode_from_response(text: &str, brainstorm_enabled: bool) -> Option<TurnMode> {
    let label = text.trim().strip_prefix("MODE: [")?.strip_suffix(']')?;
    super::spec::BUILD_MODE_SPECS
        .iter()
        .filter(|spec| brainstorm_enabled || spec.mode != BuildSubmode::Brainstorm)
        .find(|spec| spec.mode.mode_id() == label)
        .map(|spec| TurnMode::Build(spec.mode))
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::spec::BUILD_MODE_SPECS;

    #[test]
    fn parser_requires_one_exact_enabled_label() {
        for (response, expected_label) in [
            ("MODE: [RUN_VERIFY]", "run_verify"),
            ("MODE: [CHAT]", "chat"),
            ("MODE: [INVESTIGATE]", "investigate"),
            ("MODE: [CODE]", "code"),
            ("  MODE: [BRAINSTORM]\n", "brainstorm"),
        ] {
            assert_eq!(
                parse_router_response(response, true).as_str(),
                expected_label
            );
        }
        for response in [
            "MODE: [RUN_VERIFY] [CODE]",
            "MODE: [RUN_VERIFY]\nMODE: [CODE]",
            "reason: [CHAT]\nMODE: [RUN_VERIFY]",
            "mode: [CODE]",
            "MODE: CODE",
            "MODE: [ADVANCED_CHAT]",
            "MODE: [FAST_CODE]",
            "MODE: [SETUP]",
            "MODE: [NICHE]",
            "not a valid response",
        ] {
            assert_eq!(parse_router_response(response, true).as_str(), "code");
        }
        assert_eq!(
            parse_router_response("MODE: [BRAINSTORM]", false).as_str(),
            "code"
        );
    }

    #[test]
    fn router_known_modes_are_rendered_from_catalog() {
        let enabled = router_system_prompt(true);
        let disabled = router_system_prompt(false);

        for spec in BUILD_MODE_SPECS {
            let marker = format!(
                "[{}] - {}: {}",
                spec.mode.mode_id(),
                spec.title,
                spec.router_trigger
            );
            assert!(enabled.contains(&marker));
            assert_eq!(
                enabled
                    .matches(&format!("[{}] -", spec.mode.mode_id()))
                    .count(),
                1
            );
        }
        assert!(!disabled.contains("[BRAINSTORM] -"));
        assert!(disabled.contains("Brainstorm mode is unavailable"));
    }
    #[test]
    fn router_context_preserves_head_and_newest_tail_constraints() {
        let request = format!(
            "request-head:{}:newest-request-tail",
            "middle".repeat(2_000)
        );
        let recent = format!("recent-head:{}:newest-recent-tail", "history".repeat(300));
        let routing = RoutingContext::assemble(&ToolRuntimeState::new(), None);
        let context =
            router_user_message(&RunInput::new(request), &[Message::user(recent)], &routing);

        assert!(context.contains("request-head:"));
        assert!(context.contains("newest-request-tail"));
        assert!(context.contains("recent-head:"));
        assert!(context.contains("newest-recent-tail"));
    }

    #[test]
    fn routing_context_includes_bounded_status_command_and_change_evidence() {
        use mimir_tools::status_update::{StatusItem, StatusSnapshot};

        let runtime = ToolRuntimeState::new();
        runtime.set_status_update(StatusSnapshot {
            analysis: Some("raw status analysis must not be routed".to_string()),
            items: vec![StatusItem {
                step: "Repair failing test".to_string(),
                active_form: "Repairing the failing test".to_string(),
                status: StatusItemStatus::InProgress,
                blocked_by: vec![],
            }],
            next_step: Some("raw next step must not be routed".to_string()),
        });
        runtime.record_runtime_observation(
            RuntimeObservation::new(
                RuntimeObservationKind::Shell,
                "shell",
                "shell exited 101: cargo test -p demo",
            )
            .with_error(true),
        );
        runtime.record_runtime_observation(RuntimeObservation::new(
            RuntimeObservationKind::FileChange,
            "edit_file",
            "changed 1 file(s), +2/-1",
        ));
        runtime.record_workspace_mutation("edit_file", ["src/lib.rs".to_string()]);
        runtime.record_validation("cargo test -p demo", false);
        let routing = RoutingContext::assemble(&runtime, None);
        let rendered = router_user_message(&RunInput::continue_task("fix it"), &[], &routing);

        assert!(rendered.contains("Latest command outcome: failed"));
        assert!(rendered.contains("cargo test -p demo"));
        assert!(rendered.contains("Workspace revision: 1; validations: 1 current, 0 stale"));
        assert!(rendered.contains("r1 edit_file: src/lib.rs"));
        assert!(rendered.contains("current r1 failed: cargo test -p demo"));
        assert!(rendered.contains("current: Repairing the failing test"));
        assert!(!rendered.contains("raw status analysis"));
        assert!(!rendered.contains("raw next step"));
    }

    #[test]
    fn router_context_preserves_active_mode_without_tool_noise() {
        let input = RunInput::new("also run the focused tests").realtime_follow_up();
        let active = SelectedMode::new(
            TurnMode::Build(BuildSubmode::Code),
            mimir_types::ModeSelectionOrigin::Persisted,
        );
        let messages = vec![
            Message::user("implement the parser change"),
            Message::assistant("I found the parser and started editing."),
            Message::tool_result("tool-1", "read_file", "large tool output", false),
            Message::system("internal lifecycle state"),
        ];

        let routing = RoutingContext::assemble(&ToolRuntimeState::new(), Some(&active));
        let context = router_user_message(&input, &messages, &routing);

        assert!(context.contains("Request kind: realtime_follow_up"));
        assert!(context.contains("Current mode: [CODE]"));
        assert!(context.contains("implement the parser change"));
        assert!(context.contains("I found the parser and started editing."));
        assert!(!context.contains("large tool output"));
        assert!(!context.contains("internal lifecycle state"));
    }
}
