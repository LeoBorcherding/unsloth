pub(crate) fn guest_observation(
    observation: &mimir_agent::SessionObservation,
) -> mimir_plugin::GuestObservation {
    mimir_plugin::GuestObservation {
        sequence: observation.sequence,
        source: mimir_plugin::GuestObservationSource {
            session_id: observation.source.session_id.clone(),
            run_id: observation.source.run_id.clone(),
            agent_id: observation.source.agent_id.clone(),
            parent_agent_id: observation.source.parent_agent_id.clone(),
            turn: observation.source.turn,
            model_attempt: observation.source.model_attempt,
            tool_call_id: observation.source.tool_call_id.clone(),
        },
        event: guest_observation_event(&observation.event),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "the exhaustive event conversion keeps native and WIT payload parity reviewable in one match"
)]
pub(super) fn guest_observation_event(
    event: &mimir_agent::events::SessionEvent,
) -> mimir_plugin::session_observation::Event {
    use mimir_agent::events::{
        ContextEvent, LifecycleEvent, PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent,
        TreeEvent, TreeNavigationOutcome, TurnEvent, UsageEvent,
    };
    use mimir_plugin::session_observation as guest;

    match event {
        SessionEvent::Stream(event) => match event {
            StreamEvent::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            } => guest::Event::ContentBlockStart(guest::ContentBlockStart {
                index: usize_to_u64(*index),
                block_type: block_type.clone(),
                id: id.clone(),
                name: name.clone(),
                presentation: presentation.as_ref().map(guest_tool_presentation),
                provider_data_json: json_value(provider_data),
            }),
            StreamEvent::TextDelta { index, text } => {
                guest::Event::TextDelta(guest::IndexedValue {
                    index: usize_to_u64(*index),
                    value: text.clone(),
                })
            }
            StreamEvent::ThinkingDelta {
                index,
                thinking,
                kind,
            } => guest::Event::ThinkingDelta(guest::ThinkingDelta {
                index: usize_to_u64(*index),
                value: thinking.clone(),
                kind: match kind {
                    mimir_types::ThinkingKind::Hidden => guest::ThinkingKind::Hidden,
                    mimir_types::ThinkingKind::Summary => guest::ThinkingKind::Summary,
                },
            }),
            StreamEvent::InputJsonDelta {
                index,
                partial_json,
            } => guest::Event::InputJsonDelta(guest::IndexedValue {
                index: usize_to_u64(*index),
                value: partial_json.clone(),
            }),
            StreamEvent::ContentBlockStop { index } => {
                guest::Event::ContentBlockStop(guest::Indexed {
                    index: usize_to_u64(*index),
                })
            }
        },
        SessionEvent::Tool(event) => match event {
            ToolEvent::UserRequestReady {
                tool_call_id,
                request,
            } => guest::Event::UserRequestReady(guest::UserRequestReady {
                tool_call_id: tool_call_id.clone(),
                request: guest_user_request(request),
            }),
            ToolEvent::ApprovalRequested {
                id,
                name,
                questions,
            } => guest::Event::ToolApprovalRequested(guest::ToolApproval {
                id: id.clone(),
                name: name.clone(),
                questions: questions
                    .iter()
                    .map(|question| guest::ApprovalQuestion {
                        id: question.id.clone(),
                        prompt: question.prompt.clone(),
                        choices: question
                            .options
                            .iter()
                            .map(|choice| guest::ApprovalChoice {
                                label: choice.label.clone(),
                                description: choice.description.clone(),
                            })
                            .collect(),
                    })
                    .collect(),
            }),
            ToolEvent::ApprovalSettled { id } => guest::Event::ToolApprovalSettled(id.clone()),
            ToolEvent::Started {
                name,
                id,
                input,
                presentation,
            } => guest::Event::ToolStarted(guest::ToolStarted {
                name: name.clone(),
                id: id.clone(),
                input_json: json_value(input),
                presentation: guest_tool_presentation(presentation),
            }),
            ToolEvent::Finished(finished) => {
                guest::Event::ToolFinished(guest_finished_tool(finished))
            }
            ToolEvent::CompletionStatus { id, is_error } => {
                guest::Event::ToolCompletionStatus(guest::ToolStatus {
                    id: id.clone(),
                    is_error: *is_error,
                })
            }
            ToolEvent::TerminalAttached { id, terminal_id } => {
                guest::Event::ToolTerminalAttached(guest::ToolTerminal {
                    id: id.clone(),
                    terminal_id: terminal_id.clone(),
                })
            }
            ToolEvent::OutputDelta(delta) => guest::Event::ToolOutputDelta(guest::ToolOutput {
                tool_call_id: delta.tool_call_id.clone(),
                output_stream: match delta.stream {
                    mimir_tools::ShellOutputStream::Stdout => "stdout",
                    mimir_tools::ShellOutputStream::Stderr => "stderr",
                }
                .to_string(),
                bytes: delta.bytes.clone(),
            }),
            ToolEvent::Progress { id, text } => guest::Event::ToolProgress(guest::ToolProgress {
                id: id.clone(),
                text: text.clone(),
            }),
            ToolEvent::ResultCompacted(compaction) => {
                guest::Event::ToolResultCompacted(guest::ToolCompaction {
                    stage: compaction.stage.as_str().to_string(),
                    reduction_kind: match compaction.kind {
                        mimir_agent::OutputReductionKind::GenericExcerpt => "generic_excerpt",
                    }
                    .to_string(),
                    tool_call_id: compaction.tool_call_id.clone(),
                    tool_name: compaction.tool_name.clone(),
                    original_bytes: compaction.original_bytes,
                    compacted_bytes: compaction.compacted_bytes,
                    strategy: compaction.strategy.clone(),
                    detail: compaction.detail.clone(),
                    profile_kind: compaction.profile_kind.clone(),
                    artifact_path: compaction.artifact_path.clone(),
                    artifact_strategy: compaction.artifact_strategy.clone(),
                })
            }
        },
        SessionEvent::Plan(event) => match event {
            PlanEvent::Submitted {
                id,
                session_id,
                plan,
            } => guest::Event::PlanSubmitted(guest_plan(id, session_id, plan)),
            PlanEvent::Updated {
                id,
                session_id,
                plan,
                ..
            } => guest::Event::PlanUpdated(guest_plan(id, session_id, plan)),
        },
        SessionEvent::Turn(event) => match event {
            TurnEvent::ModeSelected {
                selected,
                previous_mode,
            } => guest::Event::ModeSelected(guest::ModeSelected {
                selected: guest_selected_mode(*selected),
                previous: previous_mode.map(|mode| mode.as_str().to_string()),
            }),

            TurnEvent::InputAccepted { visible_text }
            | TurnEvent::SteeringApplied { visible_text, .. } => {
                guest::Event::InputAccepted(guest::InputAccepted {
                    text: visible_text.clone(),
                })
            }
            TurnEvent::Started { turn } => {
                guest::Event::TurnStarted(guest::TurnStarted { turn: *turn })
            }
            TurnEvent::Completed {
                turn,
                stop_reason,
                usage,
            } => guest::Event::TurnCompleted(guest::TurnCompleted {
                turn: *turn,
                stop_reason: guest_stop_reason(stop_reason).to_string(),
                usage: guest_usage(usage),
            }),
            TurnEvent::ModelRequestStarted {
                turn,
                message_count,
                token_estimate,
                system_prompt_tokens,
                tool_definitions_tokens,
                conversation_history_tokens,
                tool_results_tokens,
                attachments_tokens,
                request_local_guidance,
                acceptance_pack_ids,
                workspace_revision,
                current_validation_count,
                stale_validation_count,
                stable_instructions_hash,
                tool_schema_hash,
                prompt_cache_key_hash,
                provider_session_id_hash,
                ..
            } => guest::Event::ModelRequestStarted(guest::ModelRequestStarted {
                turn: *turn,
                message_count: usize_to_u64(*message_count),
                token_estimate: *token_estimate,
                system_prompt_tokens: *system_prompt_tokens,
                tool_definitions_tokens: *tool_definitions_tokens,
                conversation_history_tokens: *conversation_history_tokens,
                tool_results_tokens: *tool_results_tokens,
                attachments_tokens: *attachments_tokens,
                request_local_guidance: request_local_guidance.clone(),
                acceptance_pack_ids: acceptance_pack_ids.clone(),
                workspace_revision: *workspace_revision,
                current_validation_count: usize_to_u64(*current_validation_count),
                stale_validation_count: usize_to_u64(*stale_validation_count),
                stable_instructions_hash: stable_instructions_hash.clone(),
                tool_schema_hash: tool_schema_hash.clone(),
                prompt_cache_key_hash: prompt_cache_key_hash.clone(),
                provider_session_id_hash: provider_session_id_hash.clone(),
            }),
            TurnEvent::ModelResponseStarted { turn, model } => {
                guest::Event::ModelResponseStarted(guest::ModelResponseStarted {
                    turn: *turn,
                    model: model.clone(),
                })
            }
        },
        SessionEvent::Context(event) => match event {
            ContextEvent::Snapshot(snapshot) => {
                guest::Event::ContextSnapshot(guest::ContextSnapshot {
                    turn: snapshot.turn,
                    message_count: usize_to_u64(snapshot.message_count),
                    used_prompt_tokens: snapshot.usage.used_prompt_tokens,
                    confirmed_prompt_tokens: snapshot.usage.confirmed_prompt_tokens,
                    estimated_tail_tokens: snapshot.usage.estimated_tail_tokens,
                    provider_confirmed: snapshot.usage.provider_confirmed,
                    system_prompt_tokens: snapshot.system_prompt_tokens,
                    tool_definitions_tokens: snapshot.tool_definitions_tokens,
                    conversation_history_tokens: snapshot.conversation_history_tokens,
                    tool_results_tokens: snapshot.tool_results_tokens,
                    attachments_tokens: snapshot.attachments_tokens,
                    context_window: snapshot.context_window,
                    tool_result_chars: usize_to_u64(snapshot.tool_result_chars),

                    tool_results_by_tool: snapshot
                        .tool_results_by_tool
                        .iter()
                        .map(|stats| guest::ToolResultStats {
                            tool_name: stats.tool_name.clone(),
                            count: usize_to_u64(stats.count),
                            chars: usize_to_u64(stats.chars),
                        })
                        .collect(),
                })
            }
            ContextEvent::Checkpoint(checkpoint) => {
                guest::Event::HistoryCheckpoint(guest::Checkpoint {
                    trigger: guest_compaction_trigger(checkpoint.trigger).to_string(),
                    phase: guest_checkpoint_phase(checkpoint.phase).to_string(),
                    reason: checkpoint.reason.clone(),
                    duration_ms: checkpoint.duration_ms,

                    execution: checkpoint.execution.as_ref().map(guest_execution_snapshot),
                })
            }
            ContextEvent::CheckpointMeasurement(measurement) => {
                guest::Event::HistoryCheckpointMeasurement(guest::CheckpointMeasurement {
                    trigger: guest_compaction_trigger(measurement.trigger).to_string(),
                    cause: measurement.cause.clone(),
                    before_request_tokens: measurement.before_request_tokens,
                    after_request_tokens: measurement.after_request_tokens,

                    execution: guest_execution_snapshot(&measurement.execution),
                })
            }
            ContextEvent::Projection {
                projection,
                usage,
                context_window,
            } => guest::Event::ContextProjection(guest::ContextProjection {
                projection: guest_projection_snapshot(projection),
                context_window: *context_window,
                prompt_usage: guest_prompt_usage(usage),
            }),
            ContextEvent::TokenWarning { pct_used, state } => {
                guest::Event::TokenWarning(guest::TokenWarning {
                    pct_used: *pct_used,
                    state: match state {
                        mimir_agent::events::WarningState::Normal => "normal",
                        mimir_agent::events::WarningState::Warning => "warning",
                        mimir_agent::events::WarningState::Critical => "critical",
                    }
                    .to_string(),
                })
            }
        },
        SessionEvent::Tree(TreeEvent::NavigationFinished(outcome)) => {
            guest::Event::TreeNavigationFinished(match outcome {
                TreeNavigationOutcome::Succeeded {
                    projection,
                    editor_text,
                } => guest::TreeNavigation {
                    outcome: "succeeded".to_string(),
                    projection: Some(guest_projection_snapshot(projection)),
                    editor_text: editor_text.clone(),
                    error: None,
                },
                TreeNavigationOutcome::Cancelled => guest::TreeNavigation {
                    outcome: "cancelled".to_string(),
                    projection: None,
                    editor_text: None,
                    error: None,
                },
                TreeNavigationOutcome::Failed(error) => guest::TreeNavigation {
                    outcome: "failed".to_string(),
                    projection: None,
                    editor_text: None,
                    error: Some(error.clone()),
                },
            })
        }
        SessionEvent::Usage(UsageEvent::Cumulative {
            request,
            cumulative,
        }) => guest::Event::CumulativeUsage(guest::CumulativeUsage {
            request: guest_usage(request),
            cumulative: guest_usage(cumulative),
        }),
        SessionEvent::Cache(decision) => guest::Event::CacheDecision(guest::CacheDecision {
            decision: guest_cache_decision(decision),
        }),
        SessionEvent::Lifecycle(event) => match event {
            LifecycleEvent::Loaded {
                session_id,
                message_count,
            } => guest::Event::SessionLoaded(guest::SessionLoaded {
                session_id: session_id.clone(),
                message_count: usize_to_u64(*message_count),
            }),
            LifecycleEvent::Saved { session_id } => {
                guest::Event::SessionSaved(guest::SessionSaved {
                    session_id: session_id.clone(),
                })
            }
        },
        SessionEvent::Run(event) => match event {
            RunEvent::Status(text) => guest::Event::Status(guest::Status { text: text.clone() }),
            RunEvent::ModelAttemptReset(reset) => {
                guest::Event::ModelAttemptReset(guest::ModelAttemptReset { turn: reset.turn })
            }
            RunEvent::ModelRetryScheduled(retry) => {
                guest::Event::ModelRetryScheduled(guest::ModelRetry {
                    attempt: retry.attempt,
                    max_attempts: retry.max_attempts,
                    delay_ms: duration_ms(retry.delay),
                    retry_after_ms: retry.retry_after.map(duration_ms),
                    reason: retry.reason.clone(),
                })
            }
            RunEvent::ExecutionStarted(execution) => {
                guest::Event::ExecutionStarted(guest_execution_snapshot(execution))
            }
            RunEvent::ExecutionFinished(execution) => {
                guest::Event::ExecutionFinished(guest_execution_summary(execution))
            }
            RunEvent::Error(message) => guest::Event::RunError(guest::RunError {
                message: message.clone(),
            }),
            RunEvent::Complete(output) => guest::Event::RunComplete(guest::RunComplete {
                stop_reason: guest_stop_reason(&output.stop_reason).to_string(),
                message: guest_message(&output.message),
                usage: guest_usage(&output.usage),
                turns: output.turns,
                tool_calls: output.tool_calls.iter().map(guest_finished_tool).collect(),
                execution: guest_execution_summary(&output.execution),
                goal_completion: output.goal_completion.as_ref().map(|completion| {
                    guest::GoalCompletion {
                        outcome: completion.outcome.clone(),
                        verification: completion.verification.clone(),
                    }
                }),
            }),
        },
    }
}

pub(super) fn guest_plan(
    id: &str,
    session_id: &str,
    plan: &mimir_types::PlanProposal,
) -> mimir_plugin::session_observation::Plan {
    mimir_plugin::session_observation::Plan {
        id: id.to_string(),
        session_id: session_id.to_string(),
        name: plan.name.clone(),
        tabs: plan
            .tabs
            .iter()
            .map(|tab| mimir_plugin::session_observation::PlanSection {
                title: tab.title.clone(),
                body: tab.body.clone(),
            })
            .collect(),
        delivery_steps: plan
            .delivery_steps
            .iter()
            .map(|step| mimir_plugin::session_observation::PlanSection {
                title: step.title.clone(),
                body: step.body.clone(),
            })
            .collect(),
    }
}

pub(super) fn guest_usage(usage: &mimir_types::Usage) -> mimir_plugin::session_observation::Usage {
    mimir_plugin::session_observation::Usage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage.reasoning_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        cache_write_tokens: usage.cache_write_tokens,
    }
}

pub(super) fn guest_prompt_usage(
    usage: &mimir_agent::context_analyzer::PromptTokenUsage,
) -> mimir_plugin::session_observation::PromptTokenUsage {
    mimir_plugin::session_observation::PromptTokenUsage {
        used_prompt_tokens: usage.used_prompt_tokens,
        confirmed_prompt_tokens: usage.confirmed_prompt_tokens,
        estimated_tail_tokens: usage.estimated_tail_tokens,
        provider_confirmed: usage.provider_confirmed,
    }
}

pub(super) fn guest_selected_mode(
    mode: mimir_types::SelectedMode,
) -> mimir_plugin::session_observation::SelectedMode {
    mimir_plugin::session_observation::SelectedMode {
        mode: mode.label().to_string(),
        origin: mode.origin().as_str().to_string(),
    }
}

pub(super) fn guest_projection_snapshot(
    projection: &mimir_memory::SessionProjectionSnapshot,
) -> mimir_plugin::session_observation::ProjectionSnapshot {
    mimir_plugin::session_observation::ProjectionSnapshot {
        session_id: projection.session_id.clone(),
        generation: projection.generation,
        active_leaf: guest_leaf(&projection.active_leaf),
        projected_entry_count: usize_to_u64(projection.projected_entries.len()),
        model_messages: projection
            .model_messages
            .iter()
            .map(guest_message)
            .collect(),
        display_item_count: usize_to_u64(projection.display_items.len()),
        selected_mode: projection.selected_mode.map(guest_selected_mode),
        cumulative_usage: guest_usage(&projection.usage),
    }
}

pub(super) fn guest_provider_metadata(
    metadata: &mimir_types::ProviderMetadata,
) -> mimir_plugin::session_observation::ProviderMetadata {
    mimir_plugin::session_observation::ProviderMetadata {
        openai_responses: metadata.openai_responses.as_ref().map(|openai| {
            mimir_plugin::session_observation::OpenaiResponsesMetadata {
                item_id: openai.item_id.clone(),
                phase: openai.phase.map(|phase| match phase {
                    mimir_types::OpenAiResponsesPhase::Commentary => {
                        mimir_plugin::session_observation::OpenaiResponsesPhase::Commentary
                    }
                    mimir_types::OpenAiResponsesPhase::FinalAnswer => {
                        mimir_plugin::session_observation::OpenaiResponsesPhase::FinalAnswer
                    }
                }),
            }
        }),
    }
}

pub(super) fn guest_content_block(
    block: &mimir_types::ContentBlock,
) -> mimir_plugin::session_observation::ContentBlock {
    use mimir_plugin::session_observation as guest;

    match block {
        mimir_types::ContentBlock::Text {
            text,
            provider_metadata,
        } => guest::ContentBlock::Text(guest::TextBlock {
            text: text.clone(),
            provider_metadata: guest_provider_metadata(provider_metadata),
        }),
        mimir_types::ContentBlock::DisplayText { text } => {
            guest::ContentBlock::DisplayText(text.clone())
        }
        mimir_types::ContentBlock::ModelContext { text } => {
            guest::ContentBlock::ModelContext(text.clone())
        }
        mimir_types::ContentBlock::Image { source } => {
            guest::ContentBlock::Image(guest::ImageSource {
                source_type: source.source_type.clone(),
                media_type: source.media_type.clone(),
                data: source.data.clone(),
                url: source.url.clone(),
                detail: source.detail.map(|detail| detail.as_str().to_string()),
            })
        }
        mimir_types::ContentBlock::ToolCall {
            id,
            name,
            arguments,
            provider_data,
            provider_metadata,
        } => guest::ContentBlock::ToolCall(guest::ToolCallBlock {
            id: id.clone(),
            name: name.clone(),
            arguments_json: json_value(arguments),
            provider_data_json: json_value(provider_data),
            provider_metadata: guest_provider_metadata(provider_metadata),
        }),
        mimir_types::ContentBlock::Thinking {
            thinking,
            signature,
            kind,
            duration_ms,
            provider_metadata,
        } => guest::ContentBlock::Thinking(guest::ThinkingBlock {
            thinking: thinking.clone(),
            signature: signature.clone(),
            kind: match kind {
                mimir_types::ThinkingKind::Hidden => guest::ThinkingKind::Hidden,
                mimir_types::ThinkingKind::Summary => guest::ThinkingKind::Summary,
            },
            duration_ms: *duration_ms,
            provider_metadata: guest_provider_metadata(provider_metadata),
        }),
        mimir_types::ContentBlock::RedactedThinking { data } => {
            guest::ContentBlock::RedactedThinking(data.clone())
        }
    }
}

pub(super) fn guest_message_content(
    content: &mimir_types::MessageContent,
) -> mimir_plugin::session_observation::MessageContent {
    match content {
        mimir_types::MessageContent::Text(text) => {
            mimir_plugin::session_observation::MessageContent::Text(text.clone())
        }
        mimir_types::MessageContent::Blocks(blocks) => {
            mimir_plugin::session_observation::MessageContent::Blocks(
                blocks.iter().map(guest_content_block).collect(),
            )
        }
    }
}

pub(super) fn guest_tool_result_content(
    content: &mimir_types::ToolResultContent,
) -> mimir_plugin::session_observation::ToolResultContent {
    match content {
        mimir_types::ToolResultContent::Text(text) => {
            mimir_plugin::session_observation::ToolResultContent::Text(text.clone())
        }
        mimir_types::ToolResultContent::Blocks(blocks) => {
            mimir_plugin::session_observation::ToolResultContent::Blocks(
                blocks.iter().map(guest_content_block).collect(),
            )
        }
    }
}

pub(crate) fn guest_message(
    message: &mimir_types::Message,
) -> mimir_plugin::session_observation::Message {
    use mimir_plugin::session_observation as guest;

    match message {
        mimir_types::Message::User(message) => guest::Message::User(guest::UserMessage {
            content: guest_message_content(&message.content),
            details_json: json_value(&message.details),
        }),
        mimir_types::Message::Assistant(message) => {
            guest::Message::Assistant(guest::AssistantMessage {
                content: guest_message_content(&message.content),
                model: message.model.clone(),
                usage: message.usage.as_ref().map(guest_usage),
                request_token_anchor: message.request_token_anchor.as_ref().map(|anchor| {
                    guest::RequestTokenAnchor {
                        confirmed_prompt_tokens: anchor.confirmed_prompt_tokens,
                        local_prompt_tokens: anchor.local_prompt_tokens,
                        local_messages_tokens: anchor.local_messages_tokens,
                    }
                }),
                stop_reason: message
                    .stop_reason
                    .as_ref()
                    .map(|reason| guest_stop_reason(reason).to_string()),
                provider_data_json: json_value(&message.provider_data),
            })
        }
        mimir_types::Message::System(message) => guest::Message::System(guest::SystemMessage {
            content: guest_message_content(&message.content),
        }),
        mimir_types::Message::ToolResult(message) => {
            guest::Message::ToolResult(guest::ToolResultMessage {
                tool_call_id: message.tool_call_id.clone(),
                tool_name: message.tool_name.clone(),
                content: guest_tool_result_content(&message.content),
                is_error: message.is_error,
                details_json: json_value(&message.details),
            })
        }
    }
}

pub(crate) fn guest_stop_reason(reason: &mimir_types::StopReason) -> &'static str {
    match reason {
        mimir_types::StopReason::EndTurn => "end_turn",
        mimir_types::StopReason::MaxTokens => "max_tokens",
        mimir_types::StopReason::ToolUse => "tool_use",
        mimir_types::StopReason::StopSequence => "stop_sequence",
        mimir_types::StopReason::ContentFilter => "content_filter",
        mimir_types::StopReason::Cancelled => "cancelled",
        mimir_types::StopReason::Deadline => "deadline",
        mimir_types::StopReason::Error => "error",
    }
}

pub(super) fn guest_terminal_cause(
    cause: mimir_types::ExecutionTerminalCause,
) -> mimir_plugin::session_observation::ExecutionTerminalCause {
    use mimir_plugin::session_observation::ExecutionTerminalCause as GuestCause;

    match cause {
        mimir_types::ExecutionTerminalCause::Completed => GuestCause::Completed,
        mimir_types::ExecutionTerminalCause::UserCancelled => GuestCause::UserCancelled,
        mimir_types::ExecutionTerminalCause::ParentCancelled => GuestCause::ParentCancelled,
        mimir_types::ExecutionTerminalCause::Deadline => GuestCause::Deadline,
        mimir_types::ExecutionTerminalCause::ProviderFailure => GuestCause::ProviderFailure,
        mimir_types::ExecutionTerminalCause::Error => GuestCause::Error,
    }
}

pub(super) fn guest_budget_source(
    source: mimir_types::ExecutionBudgetSource,
) -> mimir_plugin::session_observation::ExecutionBudgetSource {
    use mimir_plugin::session_observation::ExecutionBudgetSource as GuestSource;

    match source {
        mimir_types::ExecutionBudgetSource::InteractiveUnbounded => {
            GuestSource::InteractiveUnbounded
        }
        mimir_types::ExecutionBudgetSource::ConfiguredRoot => GuestSource::ConfiguredRoot,
        mimir_types::ExecutionBudgetSource::Goal => GuestSource::Goal,
        mimir_types::ExecutionBudgetSource::SubagentAllocation => GuestSource::SubagentAllocation,
    }
}

pub(super) fn guest_execution_snapshot(
    execution: &mimir_agent::ExecutionSnapshot,
) -> mimir_plugin::session_observation::ExecutionSnapshot {
    mimir_plugin::session_observation::ExecutionSnapshot {
        elapsed_ms: execution.elapsed_ms,
        remaining_ms: execution.remaining_ms,
        hard_deadline_reached: execution.hard_deadline_reached,
        model_calls: execution.model_calls,
        tool_calls: execution.tool_calls,
        budget_source: guest_budget_source(execution.budget_source),
        finalization_reserve_active: execution.finalization_reserve_active,
    }
}

pub(super) fn guest_execution_summary(
    execution: &mimir_agent::ExecutionSummary,
) -> mimir_plugin::session_observation::ExecutionSummary {
    mimir_plugin::session_observation::ExecutionSummary {
        budget_source: guest_budget_source(execution.budget_source),
        budget_limit_ms: execution.budget_limit_ms,
        started_at: execution.started_at.clone(),
        deadline_at: execution.deadline_at.clone(),
        consumed_ms: execution.consumed_ms,
        terminal_cause: guest_terminal_cause(execution.terminal_cause),
        model_calls: execution.model_calls,
        tool_calls: execution.tool_calls,
    }
}

pub(super) fn guest_compaction_trigger(
    trigger: mimir_memory::SessionCompactionTrigger,
) -> &'static str {
    match trigger {
        mimir_memory::SessionCompactionTrigger::Automatic => "automatic",
        mimir_memory::SessionCompactionTrigger::Manual => "manual",
    }
}

pub(super) fn guest_checkpoint_phase(
    phase: mimir_agent::events::HistoryCheckpointPhase,
) -> &'static str {
    match phase {
        mimir_agent::events::HistoryCheckpointPhase::Running => "running",
        mimir_agent::events::HistoryCheckpointPhase::Applied => "applied",
        mimir_agent::events::HistoryCheckpointPhase::Skipped => "skipped",
        mimir_agent::events::HistoryCheckpointPhase::Failed => "failed",
    }
}

pub(super) fn guest_leaf(leaf: &mimir_memory::SessionLeafTarget) -> String {
    match leaf {
        mimir_memory::SessionLeafTarget::Default => "default".to_string(),
        mimir_memory::SessionLeafTarget::Root => "root".to_string(),
        mimir_memory::SessionLeafTarget::Entry(id) => format!("entry:{id}"),
    }
}

pub(super) fn guest_cache_decision(decision: &mimir_types::CacheDecision) -> String {
    let transport = match decision.transport {
        mimir_types::CacheTransport::Websocket => "websocket",
        mimir_types::CacheTransport::Sse => "sse",
    };
    let continuation = match decision.continuation {
        mimir_types::CacheContinuation::Full => "full",
        mimir_types::CacheContinuation::Delta => "delta",
    };
    let reset = decision.reset_reason.map(|reason| match reason {
        mimir_types::CacheResetReason::RequestChangedOrHistoryNotAppendOnly => {
            "request_changed_or_history_not_append_only"
        }
        mimir_types::CacheResetReason::PreviousResponseNotFound => "previous_response_not_found",
        mimir_types::CacheResetReason::WebsocketFallback => "websocket_fallback",
        mimir_types::CacheResetReason::WebsocketRetry => "websocket_retry",
    });
    format!(
        "transport={transport};continuation={continuation};websocket_reused={};reset={}",
        decision.websocket_reused,
        reset.unwrap_or("none")
    )
}

pub(super) fn guest_tool_presentation(
    presentation: &mimir_tools::ToolPresentation,
) -> mimir_plugin::session_observation::ToolPresentation {
    let display_kind = match presentation.display_kind {
        mimir_tools::ToolDisplayKind::Generic => "generic",
        mimir_tools::ToolDisplayKind::Shell => "shell",
        mimir_tools::ToolDisplayKind::FileRead => "file_read",
        mimir_tools::ToolDisplayKind::ImageView => "image_view",
        mimir_tools::ToolDisplayKind::FileChange => "file_change",
        mimir_tools::ToolDisplayKind::FileContentSearch => "file_content_search",
        mimir_tools::ToolDisplayKind::FilePathSearch => "file_path_search",
        mimir_tools::ToolDisplayKind::Status => "status",
        mimir_tools::ToolDisplayKind::Plan => "plan",
        mimir_tools::ToolDisplayKind::Answer => "answer",
        mimir_tools::ToolDisplayKind::UserRequest => "user_request",
        mimir_tools::ToolDisplayKind::Web => "web",
        mimir_tools::ToolDisplayKind::Agent => "agent",
        mimir_tools::ToolDisplayKind::Mcp => "mcp",
    };
    let result_state = match presentation.result_state {
        mimir_tools::ToolResultState::Normal => "normal",
        mimir_tools::ToolResultState::Empty => "empty",
        mimir_tools::ToolResultState::NoMatches => "no_matches",
    };
    let preview = match presentation.preview {
        mimir_tools::ToolPreviewPolicy::Auto => "auto",
        mimir_tools::ToolPreviewPolicy::Compact => "compact",
    };
    let subagent = presentation.subagent.as_ref().map(|subagent| {
        mimir_plugin::session_observation::SubagentPresentation {
            agent_id: subagent.agent_id.clone(),
            agent: subagent.agent.clone(),
            model: subagent.model.clone(),
            description: subagent.description.clone(),
            status: subagent.status.as_str().to_string(),
            continued: subagent.continued,
            background: subagent.background,
            turns: subagent.turns,
            timeout_ms: subagent.timeout_ms,
            remaining_ms: subagent.remaining_ms,
            phase: subagent.phase.clone(),
            tool_uses: subagent.tool_uses,
            tokens: subagent.tokens,
            context_percent: subagent.context_percent,
            compactions: subagent.compactions,
            elapsed_ms: subagent.elapsed_ms,
        }
    });

    mimir_plugin::session_observation::ToolPresentation {
        display_kind: display_kind.to_string(),
        result_state: result_state.to_string(),
        preview: preview.to_string(),
        labels: mimir_plugin::session_observation::DisplayLabels {
            success: presentation.labels.success.clone(),
            error: presentation.labels.error.clone(),
            empty: presentation.labels.empty.clone(),
            no_matches: presentation.labels.no_matches.clone(),
        },
        summary: presentation.summary.clone(),
        subagent,
    }
}

pub(super) fn guest_tool_output_profile(
    profile: &mimir_tools::ToolOutputProfile,
) -> mimir_plugin::session_observation::ToolOutputProfile {
    use mimir_plugin::session_observation as guest;
    use mimir_tools::ToolOutputProfile;

    match profile {
        ToolOutputProfile::Generic => guest::ToolOutputProfile::Generic,
        ToolOutputProfile::FileRead(profile) => {
            guest::ToolOutputProfile::FileRead(guest::FileReadProfile {
                files: profile
                    .files
                    .iter()
                    .map(|file| guest::FileReadEntry {
                        path: file.path.clone(),
                        include_anchors: file.include_anchors,
                        file_hash: file.file_hash.clone(),
                        start_line: file.start_line,
                        end_line: file.end_line,
                        total_lines: file.total_lines,
                        lines_returned: file.lines_returned,
                        requested_start_line: file.requested_start_line,
                        requested_end_line: file.requested_end_line,
                        content_fingerprint: file.content_fingerprint.clone(),
                    })
                    .collect(),
                content_fingerprint: profile.content_fingerprint.clone(),
            })
        }
        ToolOutputProfile::FileChange(profile) => {
            guest::ToolOutputProfile::FileChange(guest::FileChangeProfile {
                files: profile
                    .files
                    .iter()
                    .map(|file| guest::FileChangeFile {
                        path: file.path.clone(),
                        status: match file.status {
                            mimir_tools::FileChangeStatus::Created => "created",
                            mimir_tools::FileChangeStatus::Updated => "updated",
                            mimir_tools::FileChangeStatus::Deleted => "deleted",
                        }
                        .to_string(),
                        additions: file.additions,
                        deletions: file.deletions,
                        replacements: file.replacements,
                        complete: file.complete.as_ref().map(|complete| {
                            guest::FileChangeContents {
                                old_text: complete.old_text.clone(),
                                new_text: complete.new_text.clone(),
                            }
                        }),
                        hunks: file
                            .hunks
                            .iter()
                            .map(|hunk| guest::FileChangeHunk {
                                lines: hunk
                                    .lines
                                    .iter()
                                    .map(|line| guest::FileChangeLine {
                                        old_line: line.old_line,
                                        new_line: line.new_line,
                                        kind: match line.kind {
                                            mimir_tools::FileChangeLineKind::Context => "context",
                                            mimir_tools::FileChangeLineKind::Added => "added",
                                            mimir_tools::FileChangeLineKind::Removed => "removed",
                                        }
                                        .to_string(),
                                        content: line.content.clone(),
                                    })
                                    .collect(),
                            })
                            .collect(),
                    })
                    .collect(),
            })
        }
        ToolOutputProfile::Retrieval(profile) => {
            guest::ToolOutputProfile::Retrieval(guest::RetrievalProfile {
                subject: profile.subject.clone(),
                total: profile.total,
                shown: profile.shown,
                anchors: profile
                    .anchors
                    .iter()
                    .map(|anchor| guest::RetrievalAnchor {
                        label: anchor.label.clone(),
                        read_path: anchor.read_path.clone(),
                        start_line: anchor.start_line,
                        end_line: anchor.end_line,
                    })
                    .collect(),
            })
        }
    }
}

pub(super) fn guest_finished_tool(
    finished: &mimir_agent::FinishedTool,
) -> mimir_plugin::session_observation::ToolFinished {
    mimir_plugin::session_observation::ToolFinished {
        name: finished.name.clone(),
        id: finished.id.clone(),
        input_json: json_value(&finished.input),
        output: finished.result.clone(),
        model_output: finished.model_result.clone(),
        is_error: finished.is_error,
        details_json: json_value(&finished.details),
        output_profile: guest_tool_output_profile(&finished.output_profile),
        presentation: guest_tool_presentation(&finished.presentation),
        duration_ms: finished.duration_ms(),
    }
}

pub(super) fn json_value(value: &serde_json::Value) -> String {
    serde_json::to_string(value).expect("JSON values are always serializable")
}

pub(super) fn duration_ms(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

pub(super) fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub(crate) fn guest_user_request(
    request: &mimir_tools::ask_user::UserRequest,
) -> mimir_plugin::session_observation::UserRequest {
    use mimir_plugin::session_observation as guest;
    guest::UserRequest {
        id: request.id.clone(),
        questions: request
            .questions
            .iter()
            .map(|question| guest::Question {
                id: question.id.clone(),
                prompt: question.prompt.clone(),
                allow_multiple: question.allow_multiple,
                options: question
                    .options
                    .iter()
                    .map(|option| guest::QuestionOption {
                        label: option.label.clone(),
                        description: option.description.clone(),
                    })
                    .collect(),
            })
            .collect(),
    }
}

#[cfg(test)]
mod observation_parity_tests {
    use super::{guest_finished_tool, guest_observation, guest_plan};
    use mimir_agent::{
        SessionObservation, SessionObservationSource,
        events::{SessionEvent, StreamEvent},
    };

    #[test]
    fn guest_observation_preserves_native_identity_and_delta_payload() {
        let native = SessionObservation {
            sequence: 42,
            source: SessionObservationSource {
                session_id: "session-1".to_string(),
                run_id: "run-2".to_string(),
                agent_id: "child-3".to_string(),
                parent_agent_id: Some("parent-1".to_string()),
                turn: Some(4),
                model_attempt: Some(2),
                tool_call_id: Some("tool-5".to_string()),
            },
            event: SessionEvent::Stream(StreamEvent::InputJsonDelta {
                index: 7,
                partial_json: "{\"path\":\"src".to_string(),
            }),
        };

        let guest = guest_observation(&native);

        assert_eq!(guest.sequence, native.sequence);
        assert_eq!(guest.source.session_id, native.source.session_id);
        assert_eq!(guest.source.run_id, native.source.run_id);
        assert_eq!(guest.source.agent_id, native.source.agent_id);
        assert_eq!(guest.source.parent_agent_id, native.source.parent_agent_id);
        assert_eq!(guest.source.turn, native.source.turn);
        assert_eq!(guest.source.model_attempt, native.source.model_attempt);
        assert_eq!(guest.source.tool_call_id, native.source.tool_call_id);
        let mimir_plugin::session_observation::Event::InputJsonDelta(delta) = guest.event else {
            panic!("input JSON delta should lower to its exact WIT variant");
        };
        assert_eq!(delta.index, 7);
        assert_eq!(delta.value, "{\"path\":\"src");
    }

    #[test]
    fn guest_observation_preserves_progress_and_output_delta_payloads() {
        let events = [
            SessionEvent::Tool(mimir_agent::events::ToolEvent::Progress {
                id: "tool-5".to_string(),
                text: "building".to_string(),
            }),
            SessionEvent::Tool(mimir_agent::events::ToolEvent::OutputDelta(
                mimir_tools::ShellOutputDelta {
                    tool_call_id: "tool-5".to_string(),
                    stream: mimir_tools::ShellOutputStream::Stdout,
                    bytes: b"chunk".to_vec(),
                },
            )),
        ];
        for (index, event) in events.into_iter().enumerate() {
            let native = SessionObservation {
                sequence: u64::try_from(index + 1).unwrap(),
                source: SessionObservationSource {
                    session_id: "session-1".to_string(),
                    run_id: "run-2".to_string(),
                    agent_id: "child-3".to_string(),
                    parent_agent_id: Some("parent-1".to_string()),
                    turn: Some(4),
                    model_attempt: Some(2),
                    tool_call_id: Some("tool-5".to_string()),
                },
                event,
            };
            let guest = guest_observation(&native);
            assert_eq!(guest.source.tool_call_id.as_deref(), Some("tool-5"));
            match (index, guest.event) {
                (0, mimir_plugin::session_observation::Event::ToolProgress(progress)) => {
                    assert_eq!(progress.id, "tool-5");
                    assert_eq!(progress.text, "building");
                }
                (1, mimir_plugin::session_observation::Event::ToolOutputDelta(output)) => {
                    assert_eq!(output.tool_call_id, "tool-5");
                    assert_eq!(output.output_stream, "stdout");
                    assert_eq!(output.bytes, b"chunk");
                }
                _ => panic!("event should lower to its exact WIT variant"),
            }
        }
    }

    #[test]
    fn guest_projection_preserves_every_declared_semantic_field() {
        let message = mimir_types::Message::user("projected message");
        let mut projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
            "session-projection",
            9,
            &mimir_memory::SessionTranscript::default(),
            &mimir_memory::SessionLeafTarget::Root,
        )
        .unwrap();
        projection.projected_entries = vec![mimir_memory::ProjectedSessionEntry::Message(
            mimir_memory::ProjectedMessage {
                entry_id: "entry-1".to_string(),
                message: message.clone(),
            },
        )];
        projection.model_messages = vec![message.clone()];
        projection.display_items = vec![
            mimir_memory::SessionDisplayItem::Message(message),
            mimir_memory::SessionDisplayItem::BranchSummary("summary".to_string()),
        ];
        projection.selected_mode = Some(mimir_types::SelectedMode::new(
            mimir_types::TurnMode::Build(mimir_types::BuildSubmode::Code),
            mimir_types::ModeSelectionOrigin::Router,
        ));
        projection.usage = mimir_types::Usage {
            input_tokens: 11,
            output_tokens: 12,
            reasoning_tokens: 13,
            cache_read_tokens: 14,
            cache_write_tokens: 15,

            ..mimir_types::Usage::default()
        };
        let native = SessionObservation {
            sequence: 1,
            source: SessionObservationSource {
                session_id: "session-projection".to_string(),
                run_id: "run".to_string(),
                agent_id: "agent".to_string(),
                parent_agent_id: None,
                turn: Some(1),
                model_attempt: Some(1),
                tool_call_id: None,
            },
            event: SessionEvent::Context(mimir_agent::events::ContextEvent::Projection {
                projection: std::sync::Arc::new(projection),
                usage: mimir_agent::context_analyzer::PromptTokenUsage {
                    used_prompt_tokens: 21,
                    confirmed_prompt_tokens: 22,
                    estimated_tail_tokens: -3,
                    provider_confirmed: true,
                },
                context_window: 200_000,
            }),
        };

        let mimir_plugin::session_observation::Event::ContextProjection(projected) =
            guest_observation(&native).event
        else {
            panic!("context projection should retain its typed WIT variant");
        };
        assert_eq!(projected.context_window, 200_000);
        assert_eq!(projected.prompt_usage.used_prompt_tokens, 21);
        assert_eq!(projected.prompt_usage.confirmed_prompt_tokens, 22);
        assert_eq!(projected.prompt_usage.estimated_tail_tokens, -3);
        assert!(projected.prompt_usage.provider_confirmed);

        let snapshot = projected.projection;
        assert_eq!(snapshot.session_id, "session-projection");
        assert_eq!(snapshot.generation, 9);
        assert_eq!(snapshot.active_leaf, "root");
        assert_eq!(snapshot.projected_entry_count, 1);
        assert_eq!(snapshot.display_item_count, 2);
        let selected = snapshot.selected_mode.expect("selected mode");
        assert_eq!(selected.mode, "code");
        assert_eq!(selected.origin, "router");
        assert_eq!(snapshot.cumulative_usage.input_tokens, 11);
        assert_eq!(snapshot.cumulative_usage.output_tokens, 12);
        assert_eq!(snapshot.cumulative_usage.reasoning_tokens, 13);
        assert_eq!(snapshot.cumulative_usage.cache_read_tokens, 14);
        assert_eq!(snapshot.cumulative_usage.cache_write_tokens, 15);
        let mimir_plugin::session_observation::Message::User(user) =
            snapshot.model_messages.first().expect("model message")
        else {
            panic!("projected model message should retain its role");
        };
        let mimir_plugin::session_observation::MessageContent::Text(text) = &user.content else {
            panic!("projected model message should retain its content shape");
        };
        assert_eq!(text, "projected message");
    }

    #[test]
    fn guest_observation_preserves_rich_semantic_payloads() {
        let thinking = SessionObservation {
            sequence: 1,
            source: SessionObservationSource {
                session_id: "session".to_string(),
                run_id: "run".to_string(),
                agent_id: "agent".to_string(),
                parent_agent_id: None,
                turn: Some(1),
                model_attempt: Some(1),
                tool_call_id: None,
            },
            event: SessionEvent::Stream(StreamEvent::ThinkingDelta {
                index: 3,
                thinking: "summary".to_string(),
                kind: mimir_types::ThinkingKind::Summary,
            }),
        };
        let mimir_plugin::session_observation::Event::ThinkingDelta(thinking) =
            guest_observation(&thinking).event
        else {
            panic!("thinking delta should retain its typed WIT variant");
        };
        assert_eq!(thinking.index, 3);
        assert_eq!(thinking.value, "summary");
        assert_eq!(
            thinking.kind,
            mimir_plugin::session_observation::ThinkingKind::Summary
        );

        let plan = guest_plan(
            "tool",
            "session",
            &mimir_types::PlanProposal {
                name: "cutover".to_string(),
                tabs: vec![mimir_types::PlanTab {
                    title: "Scope".to_string(),
                    body: "Everything".to_string(),
                }],
                delivery_steps: vec![mimir_types::PlanDeliveryStage {
                    title: "Ship".to_string(),
                    body: "Verify".to_string(),
                }],
            },
        );
        assert_eq!(plan.tabs[0].body, "Everything");
        assert_eq!(plan.delivery_steps[0].body, "Verify");

        let finished = guest_finished_tool(&mimir_agent::FinishedTool {
            name: "read_file".to_string(),
            id: "tool".to_string(),
            input: serde_json::json!({"path": "src/lib.rs"}),
            result: "display".to_string(),
            model_result: "model".to_string(),
            is_error: true,
            details: serde_json::json!({"reason": "test"}),
            output_profile: mimir_tools::ToolOutputProfile::Generic,
            presentation: mimir_tools::ToolPresentation::new(
                mimir_tools::ToolDisplayKind::FileRead,
            ),
            duration: std::time::Duration::from_millis(17),
        });
        assert_eq!(finished.model_output, "model");
        assert_eq!(finished.details_json, r#"{"reason":"test"}"#);
        assert!(matches!(
            finished.output_profile,
            mimir_plugin::session_observation::ToolOutputProfile::Generic
        ));
        assert_eq!(finished.presentation.display_kind, "file_read");
        assert_eq!(finished.duration_ms, 17);
    }
}
