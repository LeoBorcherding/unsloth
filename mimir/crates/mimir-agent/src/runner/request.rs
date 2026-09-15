#[cfg(test)]
mod catalog_tests;

use std::time::Duration;

use mimir_provider::{
    CompletionInstructions, CompletionOutcome, CompletionRequest, CompletionResponse,
    CompletionStream, CompletionTerminal, StreamAccumulator,
};
use mimir_types::{
    Message, MessageContent, MessageMetadata, MimirError, ProviderFailure, Result, StopReason,
    StreamEvent as ProviderStreamEvent, Usage,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, ExecutionController,
    contract::{AgentContractOptions, ContractBlock, RequestGuidance, render_agent_contract},
    events::{AgentControl, SessionEvent},
    plan_worker::{PlanPromptContext, PlanWorker},
    turn_mode::{SelectedMode, tool_policy as turn_tool_policy},
};

#[cfg(test)]
use super::guidance::GuidanceQueue;
use super::{
    cancel,
    context_events::{emit_agent_event, emit_required_agent_event, record_auxiliary_usage_event},
    execution_state,
    tool_invocation::tool_presentation,
};
#[cfg(test)]
use crate::turn_mode::{BuildSubmode, TurnMode};

pub(super) const ASSISTANT_RETRY_MAX_RETRIES: u32 = 3;
pub(super) const STREAM_ATTEMPT_MAX_RETRIES: u32 = 1;
const ASSISTANT_RETRY_BASE_DELAY: Duration = Duration::from_secs(2);
const ASSISTANT_RETRY_MAX_DELAY: Duration = Duration::from_mins(1);
const PLAN_CONTEXT_NAME_CHARS: usize = 500;

/// Maximum silence allowed while opening or consuming one model response.
///
/// This exceeds the built-in providers' five-minute transport idle timeout so
/// their retryable failure wins first. It remains a last-resort bound for
/// custom providers and transports that never terminate.
pub(super) const MODEL_PROGRESS_TIMEOUT: Duration = Duration::from_mins(10);

pub(super) struct CompletionRequestBundle {
    pub(super) request: CompletionRequest,
    pub(super) model: String,
    pub(super) message_count: usize,
    pub(super) model_selection: mimir_provider::catalog::CatalogModel,

    pub(super) tool_snapshot: mimir_tools::ToolCatalogSnapshot,

    pub(super) prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
}

pub(super) struct StreamRequestContext<'a> {
    pub(super) event_tx: &'a crate::SessionEventEmitter,

    pub(super) tool_snapshot: &'a mimir_tools::ToolCatalogSnapshot,
    pub(super) control_rx: &'a mut mpsc::Receiver<AgentControl>,
    pub(super) grant: Option<crate::execution::RunnerGrant>,
    pub(super) turn: u32,

    pub(super) run_cancel: &'a CancellationToken,
    pub(super) graceful_cancel: &'a CancellationToken,
    pub(super) model: &'a str,
    pub(super) provider_id: &'a str,
    pub(super) usage_source: mimir_memory::UsageSource,
}

#[derive(Debug)]
pub(super) enum ModelAttemptError {
    Cancelled {
        graceful: bool,
        response: Option<CompletionResponse>,
    },

    Boundary {
        boundary: crate::execution::ExecutionBoundary,
        response: Option<CompletionResponse>,
    },
    Fatal(MimirError),
    Failed {
        error: MimirError,
        semantic_output: bool,
    },
}

#[cfg(test)]
pub(super) fn build_completion_request(
    agent: &Agent,
    _turn: u32,
    messages: Vec<Message>,
    guidance: &mut GuidanceQueue,
    selection: SelectedMode,
) -> CompletionRequestBundle {
    let request_guidance = merge_request_guidance(agent, guidance.drain());
    let execution = ExecutionController::new(None);
    build_completion_request_with_guidance(agent, messages, request_guidance, selection, &execution)
}

#[cfg(test)]
pub(super) fn build_completion_request_with_guidance(
    agent: &Agent,
    messages: Vec<Message>,
    request_guidance: Vec<RequestGuidance>,
    selection: SelectedMode,
    execution: &ExecutionController,
) -> CompletionRequestBundle {
    build_completion_request_with_prompt_context(
        agent,
        messages,
        request_guidance,
        selection,
        execution,
        agent.prompt_context.snapshot(),
    )
    .expect("test model remains catalog-visible")
}

pub(super) fn build_completion_request_with_prompt_context(
    agent: &Agent,
    messages: Vec<Message>,
    request_guidance: Vec<RequestGuidance>,
    selection: SelectedMode,
    execution: &ExecutionController,
    prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
) -> Result<CompletionRequestBundle> {
    let model = super::resolved_model(agent);

    let has_existing_plan = agent.runtime.tools.tool_runtime.plan_file().is_some();

    let goal_phase = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .and_then(|goal| goal.controller.snapshot())
        .map(|record| record.phase);
    let tool_snapshot = agent.tools.snapshot_where(|tool| {
        model_visible_tool(selection, tool, has_existing_plan, goal_phase.is_some())
    });
    let tool_contracts = tool_snapshot
        .iter()
        .map(|tool| {
            PlanWorker::tool_contract(tool.descriptor().contract().clone(), has_existing_plan)
        })
        .collect::<Vec<_>>();
    let contract = render_agent_contract(
        &contract_options_for_turn(
            agent,
            &messages,
            request_guidance,
            selection,
            execution,
            prompt_context.clone(),
        ),
        tool_contracts,
    );
    let model_selection = agent.model_selection(&model)?;
    let cache_policy = model_selection.model.cache_hints;
    let lane = match selection.session_mode() {
        crate::SessionMode::Build => "build",
        crate::SessionMode::Plan => "plan",
    };
    let cache_affinity = crate::cache_affinity::for_request(
        crate::cache_affinity::CacheIdentity {
            scope_id: agent.cache_scope_id(),
            session_id: agent.session_id(),
            provider_id: &model_selection.provider_id,
            model: &model_selection.model.id,
            lane,
            stable_prompt_hash: &contract.request_shape.stable_prompt_hash,
            tool_schema_hash: &contract.request_shape.tool_schema_hash,
        },
        cache_policy,
    );
    let reasoning = *agent.model.reasoning.lock();
    let message_count = messages.len();

    Ok(CompletionRequestBundle {
        request: CompletionRequest {
            model: model.clone(),
            messages,
            instructions: CompletionInstructions {
                stable: Some(contract.stable_instructions),
                request_local: contract.request_local_instructions,
            },
            tools: contract.tools,
            max_tokens: agent.model.max_tokens,
            temperature: agent.model.temperature,
            stop_sequences: Vec::new(),
            options: mimir_provider::ProviderOptions {
                provider_turn_id: Some(execution.provider_turn_id().to_string()),
                thinking_budget: reasoning.thinking_budget,
                reasoning_effort: reasoning.effort,
                cache_affinity,
                prompt_cache_breakpoint: cache_policy.prompt_cache_breakpoint,
                local_cache_prompt: cache_policy.local_cache_prompt,
                tool_choice: mimir_provider::ToolChoice::Auto,
                openai: agent.model.openai.clone(),
            },
        },
        model,
        message_count,
        model_selection,
        tool_snapshot,
        prompt_context,
    })
}

pub(super) fn finalize_effective_model_request(
    agent: &Agent,
    bundle: &mut CompletionRequestBundle,
) {
    let descriptor = &bundle.model_selection.model;
    if let Some(max_output_tokens) = descriptor.max_output_tokens {
        bundle.request.max_tokens = bundle.request.max_tokens.min(max_output_tokens);
    }
    if !descriptor.capabilities.thinking {
        bundle.request.options.thinking_budget = None;
        bundle.request.options.reasoning_effort = None;
    }
    if agent.model.model.as_deref() != Some(bundle.model.as_str()) {
        bundle.request.options.openai = mimir_provider::OpenAiProviderOptions::default();
    }
    let stable_hash = crate::cache_affinity::shape_hash(
        bundle
            .request
            .instructions
            .stable
            .as_deref()
            .unwrap_or_default(),
    );
    let tool_hash = crate::cache_affinity::shape_hash(
        &serde_json::to_string(&bundle.request.tools).unwrap_or_default(),
    );
    let lane = match agent.mode() {
        crate::SessionMode::Build => "build",
        crate::SessionMode::Plan => "plan",
    };
    let policy = descriptor.cache_hints;
    bundle.request.options.cache_affinity = crate::cache_affinity::for_request(
        crate::cache_affinity::CacheIdentity {
            scope_id: agent.cache_scope_id(),
            session_id: agent.session_id(),
            provider_id: &bundle.model_selection.provider_id,
            model: &descriptor.id,
            lane,
            stable_prompt_hash: &stable_hash,
            tool_schema_hash: &tool_hash,
        },
        policy,
    );
    bundle.request.options.prompt_cache_breakpoint = policy.prompt_cache_breakpoint;
    bundle.request.options.local_cache_prompt = policy.local_cache_prompt;
}

fn model_visible_tool(
    selection: SelectedMode,
    tool: &dyn mimir_tools::Tool,
    has_existing_plan: bool,
    active_goal: bool,
) -> bool {
    turn_tool_policy::model_visible_tool(&selection, tool, has_existing_plan, active_goal)
}

#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
)]
pub(super) async fn open_stream(
    agent: &Agent,
    (request, model_selection): (CompletionRequest, &mimir_provider::catalog::CatalogModel),
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &crate::ExecutionController,
    grant: Option<crate::execution::RunnerGrant>,
) -> std::result::Result<(CompletionStream, StreamAccumulator), ModelAttemptError> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(ModelAttemptError::Cancelled {
            graceful: false,
            response: None,
        });
    }
    if graceful_cancel.is_cancelled() {
        return Err(ModelAttemptError::Cancelled {
            graceful: true,
            response: None,
        });
    }
    let provider_context = agent
        .provider_call_context(
            execution.provider_turn_id().to_string(),
            grant.map(|grant| grant.deadline),
            run_cancel.clone(),
        )
        .await;

    let complete_result = tokio::select! {
        biased;
        () = agent.runtime.cancel_token.cancelled() => {
            return Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            });
        }
        () = run_cancel.cancelled() => {
            return Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            });
        }
        () = graceful_cancel.cancelled() => {
            return Err(ModelAttemptError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            });
        }
        control = control_rx.recv() => {
            if matches!(control, Some(AgentControl::Cancel)) {
                graceful_cancel.cancel();
            } else {
                run_cancel.cancel();
            }
            return Err(ModelAttemptError::Cancelled {
                graceful: matches!(control, Some(AgentControl::Cancel))
                    && !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            });
        }
        () = tokio::time::sleep(MODEL_PROGRESS_TIMEOUT) => {
            return Err(model_stalled("provider setup", false));
        }
        result = admit_provider_call(
            execution,
            grant,
            agent.model_runtime.complete_exact(model_selection, request, provider_context),
        ) => {
            match result {
                Ok(result) => result,
                Err(boundary) => {
                    return Err(ModelAttemptError::Boundary {
                        boundary,
                        response: None,
                    });
                }
            }
        },
    };

    complete_result
        .map(|stream| {
            (
                intercept_model_stream(agent.interception.clone(), stream),
                StreamAccumulator::new(),
            )
        })
        .map_err(|error| ModelAttemptError::Failed {
            error,
            semantic_output: false,
        })
}

fn intercept_model_stream(
    interception: crate::AgentInterception,
    source: CompletionStream,
) -> CompletionStream {
    let (sender, receiver) = mpsc::channel(64);
    let cancel = CancellationToken::new();
    let (stream, completion) = CompletionStream::pending(receiver, cancel.clone());
    let dispatch_cancel = cancel.clone();
    tokio::spawn(async move {
        let opened = interception.model_response_stream(source, dispatch_cancel.clone());
        let mut effective = tokio::select! {
            biased;
            () = sender.closed() => {
                dispatch_cancel.cancel();
                return;
            }
            outcome = opened => match outcome {
                Ok(stream) => stream,
                Err(failure) => {
                    completion.finish(CompletionOutcome {
                        terminal: CompletionTerminal::Failed(ProviderFailure::fatal(
                            failure.to_string(),
                            None,
                        )),
                        usage: None,
                    });
                    return;
                }
            },
        };
        loop {
            let event = tokio::select! {
                biased;
                () = sender.closed() => {
                    dispatch_cancel.cancel();
                    return;
                }
                event = effective.recv() => event,
            };
            let Some(event) = event else {
                completion.finish(effective.finish().await);
                return;
            };
            if sender.send(event).await.is_err() {
                dispatch_cancel.cancel();
                return;
            }
        }
    });
    stream
}

pub(super) async fn admit_provider_call<T, F>(
    execution: &crate::ExecutionController,
    grant: Option<crate::execution::RunnerGrant>,
    call: F,
) -> std::result::Result<T, crate::execution::ExecutionBoundary>
where
    F: std::future::Future<Output = T>,
{
    tokio::select! {
        biased;
        boundary = wait_for_grant(grant) => Err(boundary),
        result = async {
            execution.record_model_call();
            call.await
        } => Ok(result),
    }
}

async fn wait_for_grant(
    grant: Option<crate::execution::RunnerGrant>,
) -> crate::execution::ExecutionBoundary {
    match grant {
        Some(grant) => {
            tokio::time::sleep_until(grant.deadline).await;
            crate::execution::ExecutionBoundary::HardDeadline
        }
        None => std::future::pending().await,
    }
}

fn response_with_stop_reason(
    mut response: CompletionResponse,
    stop_reason: StopReason,
) -> CompletionResponse {
    response.stop_reason = stop_reason.clone();
    if let Message::Assistant(message) = &mut response.message {
        message.stop_reason = Some(stop_reason);
    }
    response
}

pub(super) fn deadline_response(response: CompletionResponse) -> CompletionResponse {
    response_with_stop_reason(response, StopReason::Deadline)
}

fn display_model(model: &str) -> &str {
    model.split_once('/').map_or(model, |(_, local)| local)
}

pub(super) fn cancelled_response(model: &str) -> CompletionResponse {
    let model = display_model(model);
    let usage = Usage::default();
    CompletionResponse {
        message: Message::assistant_with_metadata(
            MessageContent::Text(String::new()),
            MessageMetadata {
                model: Some(model.to_string()),
                usage: Some(usage.clone()),
                stop_reason: Some(StopReason::Cancelled),
                ..MessageMetadata::default()
            },
        ),
        usage,
        stop_reason: StopReason::Cancelled,
    }
}

pub(super) fn provider_error_response(model: &str, error: &MimirError) -> CompletionResponse {
    let model = display_model(model);
    let usage = Usage::default();
    CompletionResponse {
        message: Message::assistant_with_metadata(
            MessageContent::Text(error.to_string()),
            MessageMetadata {
                model: Some(model.to_string()),
                usage: Some(usage.clone()),
                stop_reason: Some(StopReason::Error),
                ..MessageMetadata::default()
            },
        ),
        usage,
        stop_reason: StopReason::Error,
    }
}

#[expect(
    clippy::result_large_err,
    reason = "failure returns the complete owned outcome for diagnostics or rollback without an additional error-path allocation"
)]
fn hard_cancelled_stream_response(
    accumulator: StreamAccumulator,
    model: &str,
    semantic_output: bool,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    if !accumulator.has_output() && accumulator.usage() == &Usage::default() {
        return Err(ModelAttemptError::Cancelled {
            graceful: false,
            response: None,
        });
    }
    accumulator
        .into_cancelled_response(model)
        .map_err(|error| ModelAttemptError::Failed {
            error,
            semantic_output,
        })
        .and_then(|response| {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: Some(response),
            })
        })
}

#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
)]
pub(super) async fn collect_stream_response(
    agent: &Agent,
    rx: CompletionStream,
    accumulator: StreamAccumulator,
    context: StreamRequestContext<'_>,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    let model = context.model;
    let provider_id = context.provider_id;
    let source = context.usage_source;
    let event_tx = context.event_tx;
    let mut observed_usage = None;
    let result =
        collect_stream_response_inner(agent, rx, accumulator, context, &mut observed_usage).await;

    let fact_usage = match &result {
        Ok(response) => Some(&response.usage),
        Err(_) => observed_usage.as_ref(),
    };
    if let (Err(error), Some(usage)) = (&result, observed_usage.as_ref())
        && !attempt_error_has_response(error)
    {
        record_auxiliary_usage_event(agent, event_tx, usage).await;
    }
    if let Some(usage) = fact_usage
        && let Err(journal) = agent
            .record_usage_fact(source, provider_id, display_model(model), usage)
            .await
    {
        return Err(match result {
            Ok(_) => ModelAttemptError::Fatal(journal),
            Err(original) => ModelAttemptError::Fatal(MimirError::Other(anyhow::anyhow!(
                "{original:?}; additionally failed to persist the usage fact: {journal}"
            ))),
        });
    }
    result
}

fn attempt_error_has_response(error: &ModelAttemptError) -> bool {
    matches!(
        error,
        ModelAttemptError::Cancelled {
            response: Some(_),
            ..
        } | ModelAttemptError::Boundary {
            response: Some(_),
            ..
        }
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "the stream event loop keeps terminal events and cancellation handling in one state machine"
)]
#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
)]
async fn collect_stream_response_inner(
    agent: &Agent,
    mut rx: CompletionStream,
    mut accumulator: StreamAccumulator,
    context: StreamRequestContext<'_>,
    observed_usage: &mut Option<Usage>,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    let StreamRequestContext {
        event_tx,

        tool_snapshot,
        control_rx,
        grant,
        turn,

        run_cancel,
        graceful_cancel,
        model,
        provider_id: _,
        usage_source: _,
    } = context;
    let mut response_started = false;
    let mut semantic_output = false;
    let mut progress_deadline = tokio::time::Instant::now() + MODEL_PROGRESS_TIMEOUT;

    loop {
        if cancel::hard_cancelled(agent, run_cancel) {
            return hard_cancelled_stream_response(accumulator, model, semantic_output);
        }
        tokio::select! {
            biased;
            () = agent.runtime.cancel_token.cancelled() => {
                return hard_cancelled_stream_response(accumulator, model, semantic_output);
            }
            () = run_cancel.cancelled() => {
                return hard_cancelled_stream_response(accumulator, model, semantic_output);
            }
            () = graceful_cancel.cancelled() => {
                if cancel::hard_cancelled(agent, run_cancel) {
                    return hard_cancelled_stream_response(accumulator, model, semantic_output);
                }
                return accumulator
                    .into_cancelled_response(model)
                    .map_err(|error| ModelAttemptError::Failed {
                        error,
                        semantic_output,
                    });
            }
            control = control_rx.recv() => {
                if matches!(control, Some(AgentControl::Cancel)) {
                    graceful_cancel.cancel();
                    if cancel::hard_cancelled(agent, run_cancel) {
                        return hard_cancelled_stream_response(accumulator, model, semantic_output);
                    }
                    return accumulator
                        .into_cancelled_response(model)
                        .map_err(|error| ModelAttemptError::Failed {
                            error,
                            semantic_output,
                        });
                }
                run_cancel.cancel();
                return hard_cancelled_stream_response(accumulator, model, semantic_output);
            }
            () = tokio::time::sleep_until(progress_deadline) => {
                return Err(model_stalled("response stream", semantic_output));
            }
            boundary = wait_for_grant(grant) => {
                let mut stream_finished = false;
                loop {
                    match rx.try_recv() {
                        Ok(event) => {
                            accumulator.process_event(event.clone());
                            observe_attempt_event(&event, &accumulator, observed_usage);
                            let response_start = response_start_for_event(
                                &event,
                                turn,
                                model,
                                &mut progress_deadline,
                                response_started,
                            );
                            let event_is_semantic = semantic_output || event.commits_output();
                            match process_stream_event_bounded(
                                agent,
                                event_tx,

                                tool_snapshot,
                                &event,
                                response_start,
                                grant,
                                run_cancel,
                                graceful_cancel,
                                event_is_semantic,
                            )
                            .await
                            {
                                Ok(()) => {
                                    response_started |= response_start.is_some();
                                    semantic_output = event_is_semantic;
                                }
                                Err(ModelAttemptError::Boundary { .. }) => {}
                                Err(ModelAttemptError::Cancelled {
                                    graceful: true, ..
                                }) => {
                                    return accumulator
                                        .into_cancelled_response(model)
                                        .map_err(|error| ModelAttemptError::Failed {
                                            error,
                                            semantic_output,
                                        });
                                }
                                Err(ModelAttemptError::Cancelled {
                                    graceful: false, ..
                                }) => {
                                    return hard_cancelled_stream_response(
                                        accumulator,
                                        model,
                                        semantic_output,
                                    );
                                }
                                Err(error @ ModelAttemptError::Failed { .. }) => {
                                    return Err(error);
                                }
                                Err(error) => return Err(error),
                            }
                        }
                        Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                            stream_finished = true;
                            break;
                        }
                    }
                }
                if stream_finished {
                    return finish_provider_response(
                        &mut rx,
                        accumulator,
                        observed_usage,
                        semantic_output,
                    )
                    .await;
                }
                let response = accumulator
                    .into_cancelled_response(model)
                    .map_err(|error| ModelAttemptError::Failed {
                        error,
                        semantic_output,
                    })?;
                return Err(ModelAttemptError::Boundary {
                    boundary,
                    response: Some(deadline_response(response)),
                });
            }
            event = rx.recv() => {
                let Some(event) = event else {
                    break;
                };

                accumulator.process_event(event.clone());
                observe_attempt_event(&event, &accumulator, observed_usage);
                let response_start = response_start_for_event(
                    &event,
                    turn,
                    model,
                    &mut progress_deadline,
                    response_started,
                );
                let event_is_semantic = semantic_output || event.commits_output();
                match process_stream_event_bounded(
                    agent,
                    event_tx,

                    tool_snapshot,
                    &event,
                    response_start,
                    grant,
                    run_cancel,
                    graceful_cancel,
                    event_is_semantic,
                )
                .await
                {
                    Ok(()) => {
                        response_started |= response_start.is_some();
                        semantic_output = event_is_semantic;
                    }
                    Err(ModelAttemptError::Cancelled {
                        graceful: true, ..
                    }) => {
                        return accumulator
                            .into_cancelled_response(model)
                            .map_err(|error| ModelAttemptError::Failed {
                                error,
                                semantic_output,
                            });
                    }
                    Err(ModelAttemptError::Boundary { boundary, .. }) => {
                        let response = accumulator
                            .into_cancelled_response(model)
                            .map_err(|error| ModelAttemptError::Failed {
                                error,
                                semantic_output,
                            })?;
                        return Err(ModelAttemptError::Boundary {
                            boundary,
                            response: Some(deadline_response(response)),
                        });
                    }
                    Err(ModelAttemptError::Cancelled {
                        graceful: false, ..
                    }) => {
                        return hard_cancelled_stream_response(accumulator, model, semantic_output);
                    }
                    Err(error @ ModelAttemptError::Failed { .. }) => {
                        return Err(error);
                    }
                    Err(error) => return Err(error),
                }
            }
        }
    }

    finish_provider_response(&mut rx, accumulator, observed_usage, semantic_output).await
}
#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for terminal recovery"
)]
async fn finish_provider_response(
    stream: &mut CompletionStream,
    accumulator: StreamAccumulator,
    observed_usage: &mut Option<Usage>,
    semantic_output: bool,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    let mut outcome = stream.finish().await;
    if let Some(usage) = &outcome.usage {
        *observed_usage = Some(usage.clone());
    }
    if matches!(outcome.terminal, CompletionTerminal::Cancelled) {
        outcome = CompletionOutcome {
            terminal: CompletionTerminal::Failed(ProviderFailure::fatal(
                "provider request was cancelled",
                None,
            )),
            usage: outcome.usage,
        };
    }
    let response = accumulator
        .into_response()
        .and_then(|response| outcome.apply(response));
    response.map_err(|error| ModelAttemptError::Failed {
        error,
        semantic_output,
    })
}

fn observe_attempt_event(
    event: &ProviderStreamEvent,
    accumulator: &StreamAccumulator,
    observed_usage: &mut Option<Usage>,
) {
    if matches!(
        event,
        ProviderStreamEvent::MessageDelta { usage: Some(_), .. }
    ) {
        *observed_usage = Some(accumulator.usage().clone());
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation and deadline recovery"
)]
async fn process_stream_event_bounded(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,

    tool_snapshot: &mimir_tools::ToolCatalogSnapshot,
    event: &ProviderStreamEvent,
    response_start: Option<(u32, &str)>,
    grant: Option<crate::execution::RunnerGrant>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    semantic_output: bool,
) -> std::result::Result<(), ModelAttemptError> {
    tokio::select! {
        biased;
        () = agent.runtime.cancel_token.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            })
        }
        () = run_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            })
        }
        () = graceful_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            })
        }
        boundary = wait_for_grant(grant) => {
            Err(ModelAttemptError::Boundary {
                boundary,
                response: None,
            })
        }
        result = async {
            if let Some((turn, model)) = response_start {
                emit_required_agent_event(
                    agent,
                    event_tx,
                    SessionEvent::Turn(crate::events::TurnEvent::ModelResponseStarted {
                        turn,
                        model: model.to_string(),
                    }),
                )
                .await?;
            }
            process_stream_event(agent, event_tx, tool_snapshot, event)
        } => {
            result.map_err(|error| ModelAttemptError::Failed {
                error,
                semantic_output,
            })
        }
    }
}

fn response_start_for_event<'a>(
    event: &ProviderStreamEvent,
    turn: u32,
    model: &'a str,
    progress_deadline: &mut tokio::time::Instant,
    response_started: bool,
) -> Option<(u32, &'a str)> {
    if matches!(
        event,
        ProviderStreamEvent::Ping
            | ProviderStreamEvent::CacheDecision(_)
            | ProviderStreamEvent::Error { .. }
    ) {
        return None;
    }

    if event.commits_output() {
        *progress_deadline = tokio::time::Instant::now() + MODEL_PROGRESS_TIMEOUT;
    }
    (!response_started).then_some((turn, model))
}

fn model_stalled(stage: &str, semantic_output: bool) -> ModelAttemptError {
    ModelAttemptError::Failed {
        error: MimirError::ProviderStream {
            failure: ProviderFailure::retryable(
                format!(
                    "Model {stage} made no progress for {} seconds",
                    MODEL_PROGRESS_TIMEOUT.as_secs()
                ),
                None,
            ),
        },
        semantic_output,
    }
}

fn process_stream_event(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,

    tool_snapshot: &mimir_tools::ToolCatalogSnapshot,
    event: &ProviderStreamEvent,
) -> Result<()> {
    match event {
        ProviderStreamEvent::CacheDecision(decision) => {
            event_tx.emit(SessionEvent::Cache(decision.clone()));
            Ok(())
        }
        ProviderStreamEvent::ContentBlockStart {
            index,
            block_type,
            id,
            name,
            provider_data,
        } => {
            let presentation =
                name.as_deref()
                    .filter(|_| block_type == "tool_use")
                    .map(|tool_name| {
                        tool_presentation(tool_snapshot, tool_name, &serde_json::Value::Null)
                    });
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ContentBlockStart {
                    index: *index,
                    block_type: block_type.clone(),
                    id: id.clone(),
                    name: name.clone(),
                    presentation,
                    provider_data: provider_data.clone(),
                },
            );
            Ok(())
        }
        ProviderStreamEvent::TextDelta { index, text } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::TextDelta {
                    index: *index,
                    text: text.clone(),
                },
            );
            Ok(())
        }
        ProviderStreamEvent::ThinkingDelta {
            index,
            thinking,
            kind,
        } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ThinkingDelta {
                    index: *index,
                    thinking: thinking.clone(),
                    kind: *kind,
                },
            );
            Ok(())
        }
        ProviderStreamEvent::InputJsonDelta {
            index,
            partial_json,
        } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::InputJsonDelta {
                    index: *index,
                    partial_json: partial_json.clone(),
                },
            );
            Ok(())
        }
        ProviderStreamEvent::ContentBlockStop { index } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ContentBlockStop { index: *index },
            );
            Ok(())
        }
        ProviderStreamEvent::Error { failure } => Err(MimirError::ProviderStream {
            failure: failure.clone(),
        }),
        ProviderStreamEvent::MessageStart { .. }
        | ProviderStreamEvent::ThinkingSignatureDelta { .. }
        | ProviderStreamEvent::MessageDelta { .. }
        | ProviderStreamEvent::MessageStop
        | ProviderStreamEvent::Ping => Ok(()),
    }
}

fn emit_session_stream_event(
    _agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    stream_event: crate::events::StreamEvent,
) {
    event_tx.emit(SessionEvent::Stream(stream_event));
}

fn contract_options_for_turn(
    agent: &Agent,
    messages: &[Message],
    request_guidance: Vec<RequestGuidance>,
    selection: SelectedMode,
    execution: &ExecutionController,
    prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
) -> AgentContractOptions {
    AgentContractOptions {
        mode_selection: selection,
        provider: agent.model_provider_id(&super::resolved_model(agent)).ok(),
        model: agent.model.model.clone(),
        working_directory: Some(agent.runtime.tools.working_dir.display().to_string()),
        role_prompt: non_empty_prompt(agent.prompts.role_prompt.as_deref()).map(str::to_string),
        prompt_context,
        dynamic_context: {
            let mut context = plan_lifecycle_context(agent)
                .into_iter()
                .collect::<Vec<_>>();
            if let Some(task) = agent
                .runtime
                .tool_extensions
                .get::<mimir_types::GoalContext>()
                && let Some(record) = task.controller.snapshot()
            {
                let text = format!(
                    "[GOAL_STATE]\n{}",
                    serde_json::json!({
                        "objective": record.objective,
                        "phase": record.phase,
                        "cause": record.cause,
                        "reason": record.reason,
                        "workTurn": record.work_rounds_started,
                        "checkFeedback": record.check_feedback,
                        "proposal": record.proposal,
                        "completion": record.completion,
                    })
                );
                context.push(ContractBlock::new("goal_state", text));
            }
            context
        },
        execution_state: Some(execution_state::assemble(agent, execution, messages)),

        goal: agent
            .runtime
            .tool_extensions
            .get::<mimir_types::GoalContext>()
            .is_some(),
        plan_context: plan_prompt_context(agent),
        request_guidance,
    }
}

fn plan_prompt_context(agent: &Agent) -> PlanPromptContext {
    PlanPromptContext {
        existing_plan_path: agent
            .runtime
            .tools
            .tool_runtime
            .plan_file()
            .map(|artifact| artifact.path().display().to_string()),
    }
}

fn plan_lifecycle_context(agent: &Agent) -> Option<ContractBlock> {
    let lifecycle = agent.runtime.latest_plan_lifecycle.lock().clone()?;

    let display_name = lifecycle
        .artifact
        .display_name
        .trim()
        .chars()
        .take(PLAN_CONTEXT_NAME_CHARS)
        .collect::<String>();
    let path = lifecycle.artifact.path_in(&agent.runtime.tools.working_dir);
    let status = match lifecycle.status {
        mimir_memory::PlanLifecycleStatus::Drafting => "drafting",
        mimir_memory::PlanLifecycleStatus::ReviewPending => "review_pending",
        mimir_memory::PlanLifecycleStatus::SavedStopped => "saved_stopped",
        mimir_memory::PlanLifecycleStatus::Accepted => "accepted",
        mimir_memory::PlanLifecycleStatus::Implementing => "implementing",
        mimir_memory::PlanLifecycleStatus::Completed => "completed",
        mimir_memory::PlanLifecycleStatus::Abandoned => "abandoned",
    };
    Some(ContractBlock::new(
        "plan_lifecycle",
        format!(
            "Artifact: {}\nName: {display_name}\nStatus: {status}",
            path.display()
        ),
    ))
}

pub(super) fn merge_request_guidance(
    agent: &Agent,
    mut guidance: Vec<RequestGuidance>,
) -> Vec<RequestGuidance> {
    if let Some(file_guidance) = file_context_changed_guidance(agent) {
        guidance.push(file_guidance);
    }
    guidance
}

fn file_context_changed_guidance(agent: &Agent) -> Option<RequestGuidance> {
    let paths = agent.runtime.tools.tool_runtime.stale_file_context_paths();
    if paths.is_empty() {
        return None;
    }
    Some(RequestGuidance::FileContextChanged(
        paths
            .into_iter()
            .map(|path| execution_state::display_path(&path, &agent.runtime.tools.working_dir))
            .collect(),
    ))
}

fn non_empty_prompt(prompt: Option<&str>) -> Option<&str> {
    prompt.map(str::trim).filter(|prompt| !prompt.is_empty())
}

pub(super) fn can_retry_assistant(retry_count: u32) -> bool {
    retry_count < ASSISTANT_RETRY_MAX_RETRIES
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry wait needs explicit event, cancellation, and failure context"
)]
#[expect(
    clippy::result_large_err,
    reason = "attempt errors retain partial responses needed for cancellation recovery"
)]
pub(super) async fn wait_before_assistant_retry(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    retry_count: u32,
    max_retries: u32,
    error: &MimirError,
) -> std::result::Result<(), ModelAttemptError> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(ModelAttemptError::Cancelled {
            graceful: false,
            response: None,
        });
    }
    if graceful_cancel.is_cancelled() {
        return Err(ModelAttemptError::Cancelled {
            graceful: true,
            response: None,
        });
    }
    let delay = assistant_retry_wait_duration(error, retry_count);
    tracing::warn!(
        error = %error,
        retry_count,
        max_retries,
        retry_delay_ms = delay.as_millis(),
        "model attempt failed; retrying assistant turn"
    );
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(crate::events::RunEvent::ModelRetryScheduled(
            crate::events::ModelRetryScheduled {
                attempt: retry_count,
                max_attempts: max_retries,
                delay,
                retry_after: error.retry_after(),
                reason: error.to_string(),
            },
        )),
    )
    .await;
    tokio::select! {
        () = tokio::time::sleep(delay) => Ok(()),
        () = agent.runtime.cancel_token.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            })
        }
        () = run_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: false,
                response: None,
            })
        }
        () = graceful_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            })
        }
        control = control_rx.recv() => {
            if matches!(control, Some(AgentControl::Cancel)) {
                graceful_cancel.cancel();
            } else {
                run_cancel.cancel();
            }
            Err(ModelAttemptError::Cancelled {
                graceful: matches!(control, Some(AgentControl::Cancel))
                    && !cancel::hard_cancelled(agent, run_cancel),

                response: None,
            })
        }
    }
}

fn assistant_retry_delay(retry_count: u32) -> Duration {
    let factor = 2u32.saturating_pow(retry_count.saturating_sub(1));
    ASSISTANT_RETRY_BASE_DELAY
        .saturating_mul(factor)
        .min(ASSISTANT_RETRY_MAX_DELAY)
}

pub(crate) fn assistant_retry_wait_duration(error: &MimirError, retry_count: u32) -> Duration {
    error.retry_after().map_or_else(
        || assistant_retry_delay(retry_count),
        |delay| delay.min(ASSISTANT_RETRY_MAX_DELAY),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use mimir_provider::{
        CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
    };

    use mimir_tools::Tool as _;

    struct CacheProvider(&'static str);

    #[async_trait]
    impl Provider for CacheProvider {
        fn name(&self) -> &str {
            self.0
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
            ProviderCacheHintPolicy::openai_responses()
        }

        async fn complete(&self, _: CompletionRequest) -> mimir_types::Result<CompletionStream> {
            Err(mimir_types::MimirError::Provider(
                "cache provider should not run".to_string(),
            ))
        }
    }

    fn planning_tools() -> Vec<Box<dyn mimir_tools::Tool>> {
        vec![
            Box::new(mimir_tools::status_update::StatusUpdateTool),
            Box::new(mimir_tools::submit::SubmitTool),
            Box::new(mimir_tools::intermediate_answer::IntermediateAnswerTool),
        ]
    }

    fn coding_tools() -> Vec<Box<dyn mimir_tools::Tool>> {
        vec![
            Box::new(mimir_tools::file_read::ReadFileTool),
            Box::new(mimir_tools::file_write::WriteFileTool),
            Box::new(mimir_tools::anchor_edit::EditFileTool),
            Box::new(mimir_tools::glob_tool::GlobTool),
            Box::new(mimir_tools::grep_tool::GrepTool),
            Box::new(mimir_tools::shell::ShellTool),
            Box::new(mimir_tools::web_fetch::WebFetchTool),
            Box::new(mimir_tools::web_search::WebSearchTool::default()),
        ]
    }

    fn planning_agent() -> Agent {
        Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tools(planning_tools())
            .build()
            .expect("planning agent should build")
    }

    fn coding_planning_agent() -> Agent {
        let mut tools = coding_tools();
        tools.extend(planning_tools());
        Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tools(tools)
            .build()
            .expect("coding planning agent should build")
    }

    fn cache_agent(
        provider_name: &'static str,
        model: &str,
        system_prompt: Option<&str>,
        tools: Vec<Box<dyn mimir_tools::Tool>>,
    ) -> Agent {
        let mut builder = Agent::builder()
            .provider(CacheProvider(provider_name))
            .model(model)
            .tools(tools)
            .working_dir("/repo")
            .session_id("cache-session");
        if let Some(system_prompt) = system_prompt {
            let registry = mimir_tools::prompt_context::PromptContextRegistry::new();
            registry
                .add_section(
                    mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
                    mimir_tools::prompt_context::PromptSectionSpec {
                        local_name: "guidelines".to_string(),
                        content: system_prompt.to_string(),
                        stability: mimir_tools::prompt_context::PromptStability::Stable,
                        layer: mimir_tools::prompt_context::PromptLayer::Project,
                        order: 0,
                    },
                )
                .unwrap();
            builder = builder.prompt_context_registry(registry);
        }
        builder.build().expect("cache agent should build")
    }

    fn request_for(agent: &Agent) -> CompletionRequest {
        let mut guidance = GuidanceQueue::new();
        let turn_mode = match agent.mode() {
            crate::SessionMode::Build => TurnMode::Build(BuildSubmode::Code),
            crate::SessionMode::Plan => TurnMode::Plan,
        };
        let selection = selection_for(turn_mode);
        build_completion_request(agent, 0, Vec::new(), &mut guidance, selection).request
    }

    fn selection_for(turn_mode: TurnMode) -> SelectedMode {
        SelectedMode::new(turn_mode, crate::turn_mode::ModeSelectionOrigin::Requested)
    }
    #[test]
    fn build_contract_preserves_block_and_request_tool_structure() {
        let expected_tools = vec![
            mimir_tools::file_read::ReadFileTool
                .contract()
                .to_definition(),
        ];
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tools(vec![Box::new(mimir_tools::file_read::ReadFileTool)])
            .working_dir("/repo")
            .build()
            .expect("boundary-test agent should build");
        let request = build_completion_request_with_guidance(
            &agent,
            vec![Message::user("inspect the repository")],
            Vec::new(),
            selection_for(TurnMode::Build(BuildSubmode::Code)),
            &ExecutionController::new(None),
        )
        .request;

        let stable = request
            .instructions
            .stable
            .as_deref()
            .expect("the production request must retain its system prompt");
        let block_identities = [
            "## ENVIRONMENT",
            "### PRIMARY OBJECTIVE",
            "### EFFECTIVE REQUEST",
            "GENERAL: If the User's instructions directly contradict any of these workflow steps, follow the User's instructions first within system and tool-safety constraints.",
            "### TOOL USAGE RULES",
            "### GIT CLEANUP",
        ];
        let positions = block_identities.map(|identity| {
            assert_eq!(
                stable.matches(identity).count(),
                1,
                "request system prompt must contain exactly one `{identity}` block"
            );
            stable
                .find(identity)
                .expect("count assertion guarantees the block is present")
        });
        assert!(
            positions.windows(2).all(|pair| pair[0] < pair[1]),
            "request system-prompt blocks must retain their exact identities and order"
        );

        assert!(!stable.contains("### TASK INTERPRETATION"));
        assert_eq!(
            request.tools, expected_tools,
            "the production request must retain the exact rendered tool definitions"
        );
        let request_local = request
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default();
        assert!(request_local.contains("### ACTIVE MODE"));
        assert!(request_local.contains("### MODE WORKFLOW"));
        assert!(request_local.contains("<response_format>"));
    }

    fn has_tool(request: &CompletionRequest, name: &str) -> bool {
        request.tools.iter().any(|tool| tool.name == name)
    }

    fn cache_key_for(agent: &Agent, turn_mode: TurnMode) -> String {
        let mut guidance = GuidanceQueue::new();
        let selection = selection_for(turn_mode);
        build_completion_request(agent, 0, Vec::new(), &mut guidance, selection)
            .request
            .options
            .cache_affinity
            .prompt_cache_key
            .expect("cache key should be set")
    }

    fn cache_key_for_selection(agent: &Agent, selection: SelectedMode) -> String {
        let mut guidance = GuidanceQueue::new();
        build_completion_request(agent, 0, Vec::new(), &mut guidance, selection)
            .request
            .options
            .cache_affinity
            .prompt_cache_key
            .expect("cache key should be set")
    }

    #[tokio::test]
    async fn cache_key_survives_equivalent_registration_updates_and_restart() {
        use mimir_tools::prompt_context::{
            PromptContextRegistry, PromptLayer, PromptOwner, PromptSectionSpec, PromptStability,
        };

        let registry = PromptContextRegistry::new();
        let owner = PromptOwner::native("mimir.test");
        let stable_spec = PromptSectionSpec {
            local_name: "guidelines".to_string(),
            content: "Reusable instructions".to_string(),
            stability: PromptStability::Stable,
            layer: PromptLayer::Project,
            order: 0,
        };
        let stable = registry
            .add_section(owner.clone(), stable_spec.clone())
            .unwrap();
        let agent_for = |registry: PromptContextRegistry| {
            Agent::builder()
                .provider(CacheProvider("cache-a"))
                .working_dir("/repo")
                .session_id("cache-session")
                .prompt_context_registry(registry)
                .build()
                .unwrap()
        };
        let agent = agent_for(registry.clone());
        let request_for = |agent: &Agent| {
            build_completion_request(
                agent,
                0,
                Vec::new(),
                &mut GuidanceQueue::new(),
                selection_for(TurnMode::Build(BuildSubmode::Code)),
            )
            .request
        };
        let initial = request_for(&agent);
        registry
            .replace_section(owner.clone(), stable.generation(), stable_spec.clone())
            .unwrap();
        let replaced = request_for(&agent);
        assert_eq!(initial.instructions.stable, replaced.instructions.stable);
        assert_eq!(
            initial.options.cache_affinity.prompt_cache_key,
            replaced.options.cache_affinity.prompt_cache_key
        );

        registry
            .add_section(
                owner.clone(),
                PromptSectionSpec {
                    local_name: "progress".to_string(),
                    content: "Current progress has changed".to_string(),
                    stability: PromptStability::RequestLocal,
                    layer: PromptLayer::Project,
                    order: 1,
                },
            )
            .unwrap();
        let updated = request_for(&agent);
        assert_ne!(
            initial.instructions.request_local,
            updated.instructions.request_local
        );
        assert_eq!(initial.instructions.stable, updated.instructions.stable);
        assert_eq!(
            initial.options.cache_affinity.prompt_cache_key,
            updated.options.cache_affinity.prompt_cache_key
        );

        let restarted_registry = PromptContextRegistry::new();
        restarted_registry.add_section(owner, stable_spec).unwrap();
        let restarted = request_for(&agent_for(restarted_registry));
        assert_eq!(updated.instructions.stable, restarted.instructions.stable);
        assert_eq!(updated.tools, restarted.tools);
        assert_eq!(
            updated.options.cache_affinity.prompt_cache_key,
            restarted.options.cache_affinity.prompt_cache_key
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
    )]
    async fn request_pins_prompt_and_skill_generations_across_live_replacement() {
        use mimir_tools::prompt_context::{
            PromptContextRegistry, PromptLayer, PromptOwner, PromptSectionSpec, PromptStability,
            SkillDescriptor,
        };

        let registry = PromptContextRegistry::new();
        let owner = PromptOwner::native("mimir.test");
        let stable = registry
            .add_section(
                owner.clone(),
                PromptSectionSpec {
                    local_name: "stable-marker".to_string(),
                    content: "stable-old".to_string(),
                    stability: PromptStability::Stable,
                    layer: PromptLayer::Project,
                    order: 0,
                },
            )
            .unwrap();
        let request_local = registry
            .add_section(
                owner.clone(),
                PromptSectionSpec {
                    local_name: "request-marker".to_string(),
                    content: "request-old".to_string(),
                    stability: PromptStability::RequestLocal,
                    layer: PromptLayer::Project,
                    order: 0,
                },
            )
            .unwrap();
        let skill = registry
            .add_skill(
                owner.clone(),
                SkillDescriptor {
                    local_name: "live-skill".to_string(),
                    description: "old description".to_string(),
                    source_path: None,
                    bundled: false,
                    layer: PromptLayer::Project,
                    order: 0,
                },
                std::sync::Arc::new(|_, _| {
                    Box::pin(std::future::ready(Ok("old body".to_string())))
                }),
            )
            .unwrap();
        let agent = Agent::builder()
            .provider(CacheProvider("cache-a"))
            .prompt_context_registry(registry.clone())
            .build()
            .unwrap();
        let selection = selection_for(TurnMode::Build(BuildSubmode::Code));
        let execution = ExecutionController::new(None);
        let build_request = || {
            build_completion_request_with_guidance(
                &agent,
                vec![Message::user("use the live context")],
                Vec::new(),
                selection,
                &execution,
            )
        };

        let first = build_request();
        let first_cache_key = first
            .request
            .options
            .cache_affinity
            .prompt_cache_key
            .clone();

        registry
            .replace_section(
                owner.clone(),
                stable.generation(),
                PromptSectionSpec {
                    local_name: "stable-marker".to_string(),
                    content: "stable-new".to_string(),
                    stability: PromptStability::Stable,
                    layer: PromptLayer::Project,
                    order: 0,
                },
            )
            .unwrap();
        registry
            .replace_section(
                owner.clone(),
                request_local.generation(),
                PromptSectionSpec {
                    local_name: "request-marker".to_string(),
                    content: "request-new".to_string(),
                    stability: PromptStability::RequestLocal,
                    layer: PromptLayer::Project,
                    order: 0,
                },
            )
            .unwrap();
        registry
            .replace_skill(
                owner,
                skill.generation(),
                SkillDescriptor {
                    local_name: "live-skill".to_string(),
                    description: "new description".to_string(),
                    source_path: None,
                    bundled: false,
                    layer: PromptLayer::Project,
                    order: 0,
                },
                std::sync::Arc::new(|_, _| {
                    Box::pin(std::future::ready(Ok("new body".to_string())))
                }),
            )
            .unwrap();

        let first_stable = first
            .request
            .instructions
            .stable
            .as_deref()
            .unwrap_or_default();
        let first_local = first
            .request
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default();
        assert!(first_stable.contains("stable-old"));
        assert!(!first_stable.contains("stable-new"));
        assert!(first_local.contains("request-old"));
        assert!(!first_local.contains("request-new"));
        assert_eq!(
            first
                .prompt_context
                .find_skill_named("live-skill")
                .unwrap()
                .load_body(mimir_tools::prompt_context::SkillLoadContext::new(
                    tokio_util::sync::CancellationToken::new(),
                    None,
                ))
                .await
                .unwrap(),
            "old body"
        );

        let second = build_request();
        let second_stable = second
            .request
            .instructions
            .stable
            .as_deref()
            .unwrap_or_default();
        let second_local = second
            .request
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default();
        assert!(second_stable.contains("stable-new"));
        assert!(!second_stable.contains("stable-old"));
        assert!(second_local.contains("request-new"));
        assert!(!second_local.contains("request-old"));
        assert_eq!(
            second
                .prompt_context
                .find_skill_named("live-skill")
                .unwrap()
                .load_body(mimir_tools::prompt_context::SkillLoadContext::new(
                    tokio_util::sync::CancellationToken::new(),
                    None,
                ))
                .await
                .unwrap(),
            "new body"
        );
        assert_ne!(
            first_cache_key,
            second.request.options.cache_affinity.prompt_cache_key
        );
    }

    #[test]
    fn effort_changes_preserve_request_prefix_and_cache_identity() {
        let agent = cache_agent("cache-a", "model-a", Some("project rules"), coding_tools());
        let selection = selection_for(TurnMode::Build(BuildSubmode::Code));
        let execution = ExecutionController::new(None);
        let request = |agent: &Agent| {
            build_completion_request_with_guidance(
                agent,
                vec![Message::user("continue the same task")],
                Vec::new(),
                selection,
                &execution,
            )
            .request
        };
        agent.set_reasoning(
            Some(mimir_provider::registry::ReasoningEffort::Medium),
            None,
        );
        let before = request(&agent);
        agent.set_reasoning(Some(mimir_provider::registry::ReasoningEffort::High), None);
        let after = request(&agent);
        assert_eq!(before.instructions, after.instructions);
        assert_eq!(before.messages, after.messages);
        assert_eq!(before.tools, after.tools);
        assert_eq!(before.options.cache_affinity, after.options.cache_affinity);
        assert_ne!(
            before.options.reasoning_effort,
            after.options.reasoning_effort
        );
    }

    #[tokio::test(start_paused = true)]
    async fn timing_changes_only_request_local_execution_state() {
        let agent = cache_agent("cache-a", "model-a", Some("project rules"), coding_tools());
        let selection = selection_for(TurnMode::Build(BuildSubmode::Code));
        let window = crate::ExecutionWindow::new(
            Duration::from_secs(100),
            crate::ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));
        let request = || {
            build_completion_request_with_guidance(
                &agent,
                vec![Message::user("finish the delegated task")],
                Vec::new(),
                selection,
                &execution,
            )
            .request
        };

        let explore = request();
        tokio::time::advance(Duration::from_secs(65)).await;
        let validate = request();

        assert_eq!(explore.instructions.stable, validate.instructions.stable);
        assert_eq!(explore.tools, validate.tools);
        assert_eq!(
            explore.options.cache_affinity,
            validate.options.cache_affinity
        );
        assert!(
            explore
                .instructions
                .request_local
                .as_deref()
                .is_some_and(|context| {
                    context.contains("<execution_state>")
                        && context.contains("0s elapsed; 1m 40s remaining")
                        && !context.contains("phase ")
                })
        );
        assert!(
            validate
                .instructions
                .request_local
                .as_deref()
                .is_some_and(|context| {
                    context.contains("1m 5s elapsed; 35s remaining") && !context.contains("phase ")
                })
        );
        assert!(
            !validate
                .instructions
                .request_local
                .as_deref()
                .unwrap_or_default()
                .contains("turn")
        );
    }
    #[tokio::test]
    async fn authoritative_plan_lifecycle_is_request_local_in_build_and_plan_modes() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let memory = mimir_memory::JsonlSessionStore::temporary();
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .memory(memory)
            .session_id("session-plan-context")
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let artifact = mimir_types::PlanArtifactIdentity::new(
            "persisted-plan",
            "session-plan-context-persisted-plan-2",
            "Persisted Plan",
        );
        agent
            .append_plan_lifecycle(mimir_memory::SessionPlanLifecycle {
                artifact: artifact.clone(),

                notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                status: mimir_memory::PlanLifecycleStatus::ReviewPending,
                source_tool_id: Some("submit-1".to_string()),
            })
            .await
            .expect("submitted lifecycle should persist");

        assert!(agent.plan_file_artifact().is_none());
        for mode in [TurnMode::Build(BuildSubmode::Code), TurnMode::Plan] {
            let request = build_completion_request_with_guidance(
                &agent,
                vec![Message::user("Where is the plan?")],
                Vec::new(),
                selection_for(mode),
                &ExecutionController::new(None),
            )
            .request;
            let request_local = request
                .instructions
                .request_local
                .as_deref()
                .unwrap_or_default();
            assert!(request_local.contains("[source: plan_lifecycle]"));
            assert!(request_local.contains(&format!(
                "Artifact: {}",
                artifact.path_in(temp.path()).display()
            )));
            assert!(request_local.contains("Name: Persisted Plan"));
            assert!(request_local.contains("Status: review_pending"));
        }

        agent
            .append_plan_lifecycle(mimir_memory::SessionPlanLifecycle {
                artifact,

                notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                status: mimir_memory::PlanLifecycleStatus::SavedStopped,
                source_tool_id: None,
            })
            .await
            .expect("saved-and-stopped lifecycle should persist");
        let failed = agent
            .append_plan_lifecycle(mimir_memory::SessionPlanLifecycle {
                artifact: mimir_types::PlanArtifactIdentity::new("invalid", "", "Invalid"),

                notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                status: mimir_memory::PlanLifecycleStatus::Abandoned,
                source_tool_id: None,
            })
            .await;
        assert!(failed.is_err());
        assert_eq!(
            agent
                .latest_plan_lifecycle()
                .expect("failed append must preserve retained lifecycle")
                .status,
            mimir_memory::PlanLifecycleStatus::SavedStopped
        );
        let ordinary = request_for(&agent);
        let request_local = ordinary
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default();
        assert!(request_local.contains("Status: saved_stopped"));
        assert!(!request_local.contains("Status: review_pending"));

        let long_name = "x".repeat(PLAN_CONTEXT_NAME_CHARS + 100);
        agent
            .append_plan_lifecycle(mimir_memory::SessionPlanLifecycle {
                artifact: mimir_types::PlanArtifactIdentity::new(
                    "persisted-plan",
                    "session-plan-context-persisted-plan-2",
                    long_name,
                ),
                status: mimir_memory::PlanLifecycleStatus::SavedStopped,

                notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                source_tool_id: None,
            })
            .await
            .expect("bounded lifecycle should persist");
        let bounded = request_for(&agent)
            .instructions
            .request_local
            .unwrap_or_default();
        assert!(bounded.contains(&format!("Name: {}", "x".repeat(PLAN_CONTEXT_NAME_CHARS))));
        assert!(!bounded.contains(&"x".repeat(PLAN_CONTEXT_NAME_CHARS + 1)));
    }

    #[test]
    fn non_git_fact_renders_on_repeated_requests_from_build_time_snapshot() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let non_git_agent = Agent::builder()
            .provider(CacheProvider("cache-a"))
            .working_dir(temp.path())
            .build()
            .expect("non-Git agent should build");

        std::fs::create_dir(temp.path().join(".git")).expect(".git directory should be created");
        let git_agent = Agent::builder()
            .provider(CacheProvider("cache-a"))
            .working_dir(temp.path())
            .build()
            .expect("Git agent should build");

        for request in [request_for(&non_git_agent), request_for(&non_git_agent)] {
            let context = request
                .instructions
                .request_local
                .as_deref()
                .expect("execution state should be request-local");
            assert_eq!(
                context
                    .matches("Git: working directory is not in a Git worktree")
                    .count(),
                1
            );
            assert!(
                !request
                    .instructions
                    .stable
                    .as_deref()
                    .unwrap_or_default()
                    .contains("not in a Git worktree")
            );
        }

        assert!(
            request_for(&git_agent)
                .instructions
                .request_local
                .as_deref()
                .is_some_and(|context| !context.contains("not in a Git worktree"))
        );
    }

    #[test]
    fn ordinary_requests_keep_canonical_build_and_plan_tool_visibility() {
        let agent = coding_planning_agent();
        let execution = ExecutionController::new(None);
        let build = build_completion_request_with_guidance(
            &agent,
            vec![Message::user("continue")],
            Vec::new(),
            selection_for(TurnMode::Build(BuildSubmode::Code)),
            &execution,
        )
        .request;
        let plan = build_completion_request_with_guidance(
            &agent,
            vec![Message::user("prepare a plan")],
            Vec::new(),
            selection_for(TurnMode::Plan),
            &execution,
        )
        .request;

        assert!(!build.tools.is_empty());
        assert_eq!(build.options.tool_choice, mimir_provider::ToolChoice::Auto);
        // Web search availability is environment-dependent and covered by mimir-tools.
        // This assertion isolates the mode policy's deterministic tool set.
        let plan_tools = plan
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .filter(|name| *name != mimir_tools::tool_names::WEB_SEARCH)
            .collect::<Vec<_>>();
        assert_eq!(
            plan_tools,
            vec![
                mimir_tools::tool_names::WEB_FETCH,
                mimir_tools::tool_names::INTERMEDIATE_ANSWER,
                mimir_tools::tool_names::READ_FILE,
                mimir_tools::tool_names::GREP,
                mimir_tools::tool_names::GLOB,
                mimir_tools::tool_names::SHELL,
                mimir_tools::tool_names::SUBMIT,
            ]
        );
        assert!(
            plan.instructions
                .request_local
                .as_deref()
                .is_some_and(|context| { context.contains("<execution_state>") })
        );
    }

    #[test]
    fn goal_request_exposes_lifecycle_tools_compact_state_and_stable_cache_prefix() {
        let agent = Agent::builder()
            .provider(CacheProvider("cache"))
            .tool(mimir_tools::goal::UpdateGoalTool)
            .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
            .tool(mimir_tools::file_read::ReadFileTool)
            .build()
            .expect("goal request agent should build");
        let id = mimir_types::GoalId::new("goal-test");
        let duration = mimir_types::GoalDuration::from_seconds(300);
        let controller = mimir_types::GoalController::restored(mimir_types::GoalRecord {
            id: id.clone(),
            revision: 7,
            objective: "Implement compact goal state".to_string(),
            phase: mimir_types::GoalPhase::Active,
            cause: mimir_types::GoalCause::NaturalContinuation,
            reason: None,
            check_feedback: None,
            work_rounds_started: 2,
            proposal: None,
            completion: None,
            requested_duration: duration,
        });
        agent
            .runtime
            .tool_extensions
            .insert(mimir_types::GoalContext::with_controller(
                id,
                duration,
                controller.clone(),
            ));
        let build_request = || {
            build_completion_request_with_guidance(
                &agent,
                vec![Message::user("finish the goal")],
                Vec::new(),
                selection_for(TurnMode::Build(BuildSubmode::Code)),
                &ExecutionController::new(None),
            )
            .request
        };
        let first = build_request();

        assert_eq!(first.tools.len(), 3);
        for expected in [
            mimir_tools::tool_names::UPDATE_GOAL,
            mimir_tools::tool_names::FINISH_GOAL,
            mimir_tools::tool_names::READ_FILE,
        ] {
            assert!(first.tools.iter().any(|tool| tool.name == expected));
        }
        assert_eq!(first.options.tool_choice, mimir_provider::ToolChoice::Auto);
        let local = first
            .instructions
            .request_local
            .as_deref()
            .expect("goal state should be request-local");
        for expected in [
            "<goal_execution>",
            "[GOAL_STATE]",
            "Implement compact goal state",
            "natural_continuation",
            "\"workTurn\":2",
        ] {
            assert!(local.contains(expected), "missing {expected}");
        }
        for removed in [
            "set_goal_plan",
            "acceptance",
            "pendingAmendments",
            "checkpoint",
        ] {
            assert!(!local.contains(removed), "stale goal state: {removed}");
        }

        controller
            .change(7, |record| {
                record.reason = Some("Waiting for a user decision".to_string());
                Ok(())
            })
            .unwrap();
        let second = build_request();
        assert_eq!(
            first.options.cache_affinity.prompt_cache_key,
            second.options.cache_affinity.prompt_cache_key
        );
        assert_eq!(first.instructions.stable, second.instructions.stable);
        assert_eq!(first.tools, second.tools);
        assert_ne!(
            first.instructions.request_local,
            second.instructions.request_local
        );
        assert!(
            second
                .instructions
                .request_local
                .as_deref()
                .is_some_and(|text| text.contains("Waiting for a user decision"))
        );
    }

    #[test]
    fn cache_key_is_stable_for_repeated_same_mode_turns() {
        let agent = cache_agent("cache-a", "model-a", Some("project rules"), coding_tools());
        let mode = TurnMode::Build(BuildSubmode::Code);

        let first = cache_key_for(&agent, mode);
        let second = cache_key_for(&agent, mode);

        assert_eq!(first, second);
    }

    #[test]
    fn acceptance_guidance_is_request_local_and_preserves_cache_key() {
        let agent = cache_agent("cache-a", "model-a", Some("project rules"), coding_tools());
        let selection = selection_for(TurnMode::Build(BuildSubmode::Code));
        let execution = ExecutionController::new(None);
        let build = |guidance| {
            build_completion_request_with_guidance(
                &agent,
                vec![Message::user("fix the responsive React page")],
                guidance,
                selection,
                &execution,
            )
            .request
        };

        let plain = build(Vec::new());
        let guided = build(vec![RequestGuidance::AcceptancePacks {
            identifiers: vec!["test_pack".to_string()],
            text: "selected acceptance pack".to_string(),
        }]);

        assert_eq!(plain.instructions.stable, guided.instructions.stable);
        assert!(
            guided
                .instructions
                .request_local
                .as_deref()
                .is_some_and(|context| {
                    context.contains("<request_local_guidance>")
                        && context.contains("selected acceptance pack")
                })
        );
        assert_eq!(
            plain.options.cache_affinity.prompt_cache_key,
            guided.options.cache_affinity.prompt_cache_key
        );
    }

    #[test]
    fn openai_responses_cache_policy_sets_provider_session_id() {
        let agent = Agent::builder()
            .provider(CacheProvider("openai"))
            .model("gpt-5.5")
            .tools(coding_tools())
            .working_dir("/repo")
            .session_id("session-a")
            .build()
            .expect("cache agent should build");

        let request = request_for(&agent);

        assert!(request.options.cache_affinity.prompt_cache_key.is_some());
        assert!(
            request
                .options
                .cache_affinity
                .provider_session_id
                .as_deref()
                .is_some_and(|session_id| session_id.starts_with("mimir-"))
        );
    }

    #[test]
    fn cache_key_tracks_stable_request_shape_model_and_provider() {
        let base = cache_agent("cache-a", "model-a", Some("project rules"), coding_tools());
        let base_key = cache_key_for(&base, TurnMode::Build(BuildSubmode::Code));

        let chat_key = cache_key_for(&base, TurnMode::Build(BuildSubmode::Chat));
        let tools_key = cache_key_for(
            &cache_agent(
                "cache-a",
                "model-a",
                Some("project rules"),
                planning_tools(),
            ),
            TurnMode::Build(BuildSubmode::Code),
        );
        let prompt_key = cache_key_for(
            &cache_agent(
                "cache-a",
                "model-a",
                Some("different project rules"),
                coding_tools(),
            ),
            TurnMode::Build(BuildSubmode::Code),
        );
        let model_key = cache_key_for(
            &cache_agent("cache-a", "model-b", Some("project rules"), coding_tools()),
            TurnMode::Build(BuildSubmode::Code),
        );
        let provider_key = cache_key_for(
            &cache_agent("cache-b", "model-a", Some("project rules"), coding_tools()),
            TurnMode::Build(BuildSubmode::Code),
        );

        assert_eq!(base_key, chat_key);
        assert_ne!(base_key, tools_key);
        assert_ne!(base_key, prompt_key);
        assert_ne!(base_key, model_key);
        assert_ne!(base_key, provider_key);
    }

    #[test]
    fn cache_key_is_stable_across_selected_build_modes() {
        let agent = cache_agent("cache-a", "model-a", Some("project rules"), coding_tools());
        let code = selection_for(TurnMode::Build(BuildSubmode::Code));
        let run_verify = selection_for(TurnMode::Build(BuildSubmode::RunVerify));

        assert_eq!(
            cache_key_for_selection(&agent, code),
            cache_key_for_selection(&agent, run_verify)
        );
    }

    #[test]
    fn build_mode_request_excludes_plan_only_tools_and_plan_instructions() {
        let agent = planning_agent();

        let request = request_for(&agent);
        let system = request
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default();

        assert!(!has_tool(&request, "submit_plan"));
        assert!(!has_tool(&request, mimir_tools::tool_names::SUBMIT));
        assert!(!has_tool(
            &request,
            mimir_tools::tool_names::INTERMEDIATE_ANSWER
        ));
        assert!(!system.contains("Planning only"));
        assert!(!system.contains("call submit"));
        assert!(system.contains("### MODE WORKFLOW"));
        assert!(!system.contains("<COMMAND>"));
        assert!(!system.contains("<UPDATE>"));
    }

    #[test]
    fn code_submode_request_allows_source_editing_tools() {
        let agent = coding_planning_agent();

        let request = request_for(&agent);

        assert!(has_tool(&request, mimir_tools::tool_names::WRITE_FILE));
        assert!(has_tool(&request, mimir_tools::tool_names::EDIT_FILE));
        assert!(has_tool(&request, mimir_tools::tool_names::UPDATE_STATUS));
        let system = request
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default();
        assert!(system.contains("`update_status` tool"));
        assert!(system.contains("selected Build workflow is advisory"));
    }

    #[test]
    fn every_build_workflow_exposes_the_same_build_tools() {
        let agent = coding_planning_agent();
        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::Investigate,
            BuildSubmode::Brainstorm,
            BuildSubmode::RunVerify,
            BuildSubmode::Code,
        ] {
            let mut guidance = GuidanceQueue::new();
            let request = build_completion_request(
                &agent,
                0,
                Vec::new(),
                &mut guidance,
                selection_for(TurnMode::Build(submode)),
            )
            .request;
            for name in [
                mimir_tools::tool_names::READ_FILE,
                mimir_tools::tool_names::EDIT_FILE,
                mimir_tools::tool_names::SHELL,
                mimir_tools::tool_names::UPDATE_STATUS,
            ] {
                assert!(
                    has_tool(&request, name),
                    "{name} missing in {}",
                    submode.as_str()
                );
            }
            assert!(!has_tool(&request, mimir_tools::tool_names::SUBMIT));
            assert!(
                request
                    .instructions
                    .request_local
                    .as_deref()
                    .is_some_and(|system| system.contains("Tool availability is independent"))
            );
        }
    }

    #[test]
    fn plan_session_request_exposes_submit_and_intermediate_answer() {
        let agent = planning_agent();
        agent.set_mode(crate::SessionMode::Plan);

        let request = request_for(&agent);
        let system = request
            .instructions
            .stable
            .as_deref()
            .expect("plan mode should add system instructions");

        assert!(!has_tool(&request, "submit_plan"));
        assert!(has_tool(&request, mimir_tools::tool_names::SUBMIT));
        assert!(has_tool(
            &request,
            mimir_tools::tool_names::INTERMEDIATE_ANSWER
        ));
        assert!(!has_tool(&request, mimir_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("## Mode Contract"));
        assert!(!system.contains("<mode_contract>"));
        assert!(system.contains("You are operating in [PLAN] mode."));
        assert!(system.contains("Call `submit` with `name`, `proposal`, and `delivery_plan`"));
        assert!(system.contains("There are no mandatory question rounds"));
        assert!(system.contains("exactly one terminal tool"));
        assert!(!system.contains("submit_plan"));
    }

    #[test]
    fn existing_plan_request_uses_artifact_prompt_with_empty_submit_schema() {
        let agent = planning_agent();
        agent.set_mode(crate::SessionMode::Plan);
        agent
            .runtime
            .tools
            .tool_runtime
            .set_plan_file(mimir_tools::PlanFileArtifact::new(
                "/repo/.mimir/plans/session-plan.md",
                Some("session-plan".into()),
            ));

        let request = request_for(&agent);
        let system = request
            .instructions
            .stable
            .as_deref()
            .expect("plan mode should add system instructions");

        assert!(system.contains("## SAVED-PLAN REFINEMENT"));
        assert!(system.contains("/repo/.mimir/plans/session-plan.md"));
        assert!(system.contains("call `submit` with an empty object: `{}`"));
        assert!(system.contains("include_anchors=true"));
        assert!(system.contains("current full `Anchor§line`"));
        assert!(system.contains("Do not pass `name`, `proposal`, or `delivery_plan`"));
        assert!(system.contains("`intermediate_answer`"));
        assert!(!system.contains("submit_plan"));
        assert!(!has_tool(&request, "submit_plan"));
        let submit = request
            .tools
            .iter()
            .find(|tool| tool.name == mimir_tools::tool_names::SUBMIT)
            .expect("existing plan request should expose submit");
        assert_eq!(
            submit.input_schema,
            mimir_tools::submit::existing_plan_submit_schema()
        );
    }

    #[test]
    fn existing_plan_request_exposes_edit_file_for_plan_artifact() {
        let agent = coding_planning_agent();
        agent.set_mode(crate::SessionMode::Plan);

        let request_without_plan = request_for(&agent);
        assert!(!has_tool(
            &request_without_plan,
            mimir_tools::tool_names::EDIT_FILE
        ));

        agent
            .runtime
            .tools
            .tool_runtime
            .set_plan_file(mimir_tools::PlanFileArtifact::new(
                "/repo/.mimir/plans/session-plan.md",
                Some("session-plan".into()),
            ));
        let request_with_plan = request_for(&agent);

        assert!(has_tool(
            &request_with_plan,
            mimir_tools::tool_names::EDIT_FILE
        ));
    }

    #[test]
    fn request_warns_when_tracked_file_changed_outside_mimir() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("sample.txt");
        std::fs::write(&file, "old\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_read::ReadFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        agent.runtime.tools.tool_runtime.record_file_context(
            &file,
            "old\n",
            mimir_tools::FileContextSource::ReadTool,
        );
        std::fs::write(&file, "changed\n").expect("external edit should be written");

        let request = request_for(&agent);
        let system = request
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default();

        assert!(system.contains("[FILE_STATE_ALERT]"));
        assert!(system.contains("sample.txt"));
        assert!(system.contains("read_file with include_anchors=true"));
        assert!(system.contains("Cached file context"));
    }

    #[tokio::test]
    async fn request_warns_after_reload_when_persisted_file_context_changed() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let sessions = temp.path().join("sessions");
        let file = temp.path().join("sample.txt");
        std::fs::write(&file, "old\n").expect("fixture should be written");
        let memory = mimir_memory::JsonlSessionStore::with_cwd(&sessions, temp.path());
        memory
            .checkpoint(
                "session-a",
                &[Message::user("hello")],
                &[mimir_memory::SessionFileContextRecord {
                    path: file.to_string_lossy().into_owned(),
                    content_fingerprint: mimir_tools::file_context::sha256_hex(b"old\n"),
                    source: mimir_memory::SessionFileContextSource::ReadTool,
                    observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                    requires_reread: false,
                }],
            )
            .await
            .expect("session context should be checkpointed");
        std::fs::write(&file, "changed\n").expect("external edit should be written");

        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_read::ReadFileTool)
            .memory(mimir_memory::JsonlSessionStore::with_cwd(
                &sessions,
                temp.path(),
            ))
            .session_id("session-a")
            .working_dir(temp.path())
            .build()
            .expect("agent should build");

        super::super::history::load_session_history_silent(&agent)
            .await
            .expect("history should load");

        let request = request_for(&agent);
        let system = request
            .instructions
            .request_local
            .as_deref()
            .unwrap_or_default();
        let reloaded = mimir_memory::JsonlSessionStore::with_cwd(&sessions, temp.path())
            .load_transcript("session-a")
            .await
            .expect("transcript should load");

        assert!(system.contains("[FILE_STATE_ALERT]"));
        assert!(system.contains("sample.txt"));
        assert!(reloaded.entries.iter().any(|entry| {
            entry.file_context().is_some_and(|context| {
                context.source == mimir_memory::SessionFileContextSource::UserEdited
                    && context.requires_reread
            })
        }));
    }

    #[test]
    fn assistant_retry_wait_honors_and_caps_retry_after() {
        let retry_after = MimirError::RateLimit {
            retry_after: Some(Duration::from_secs(2)),
        };
        assert_eq!(
            assistant_retry_wait_duration(&retry_after, 4),
            Duration::from_secs(2)
        );

        let excessive_retry_after = MimirError::RateLimit {
            retry_after: Some(Duration::from_mins(2)),
        };
        assert_eq!(
            assistant_retry_wait_duration(&excessive_retry_after, 1),
            ASSISTANT_RETRY_MAX_DELAY
        );

        assert_eq!(
            assistant_retry_wait_duration(
                &MimirError::Provider("HTTP 503: overloaded".to_string()),
                1
            ),
            Duration::from_secs(2)
        );
        assert_eq!(
            assistant_retry_wait_duration(
                &MimirError::Provider("HTTP 503: overloaded".to_string()),
                2
            ),
            Duration::from_secs(4)
        );
    }
}
