//! mimir-types: provider-agnostic message, error, and stream types.
//!
//! The transcript message model uses role-specific enum variants so tool
//! results cannot be constructed without their required linkage fields.

mod compaction;

mod delegation;
mod display_content;
mod error;
mod tool_presentation;

mod execution;

mod goal;
pub mod markdown;
mod message;
pub mod metrics;
pub mod mode;
mod plan;
pub mod proposed_plan;
mod runtime_context;
mod session;
mod stream;
mod subagents;
pub mod text;
mod usage;

pub use display_content::{
    DisplayContent, MAX_DISPLAY_BLOCKS, MAX_DISPLAY_BYTES, MAX_DISPLAY_FIELD_BYTES,
    MAX_DISPLAY_TEXT_BYTES, bounded_display_content,
};
pub use tool_presentation::{
    ToolDisplayKind, ToolInvocation, ToolInvocationStart, ToolLocation, ToolPresentation,
    ToolPresentationOverride, ToolPreviewPolicy, ToolResultState, ToolRowGroup, ToolRowStyle,
    ToolSemanticContent,
};

#[doc(inline)]
pub use compaction::ContextTokenBreakdown;

#[doc(inline)]
pub use delegation::{
    DelegationAttemptRecord, DelegationAttemptRef, DelegationOperationKind, DelegationStep,
    SubagentStopSource,
};
#[doc(inline)]
pub use error::{
    FailureDiagnostic, MimirError, ProviderFailure, RETRYABLE_PROVIDER_STATUSES, Result,
    classify_provider_http_failure, classify_provider_stream_failure, is_retryable_provider_status,
    retry_after_from_headers,
};

#[doc(inline)]
pub use execution::{ExecutionBudgetSource, ExecutionTerminalCause};

#[doc(inline)]
pub use goal::*;
#[doc(inline)]
pub use message::{
    AssistantMessage, ContentBlock, IMAGE_SOURCE_TYPE_BASE64, IMAGE_SOURCE_TYPE_LOCAL_PATH,
    IMAGE_SOURCE_TYPE_SESSION_ARTIFACT, ImageDetail, ImageSource, Message, MessageContent,
    MessageMetadata, OpenAiResponsesMetadata, OpenAiResponsesPhase, ProviderMetadata,
    RequestTokenAnchor, Role, SystemMessage, TOOL_RESULT_MODEL_GUIDANCE_KEY, ThinkingKind,
    ToolOutcome, ToolResultContent, ToolResultMessage, USER_PLUGIN_NOTICES_KEY,
    USER_SELECTED_MENTION_RANGES_KEY, USER_SUBAGENT_COMPLETIONS_KEY, UserMessage,
};
#[doc(inline)]
pub use mode::SessionMode;
#[doc(inline)]
pub use plan::{
    AcceptedPlanContext, PlanArtifactIdentity, PlanDeliveryStage, PlanProposal, PlanTab,
    PluginNotice, PromptCommandLineRange, PromptCommandReference, PromptCommandReferenceKind,
    PromptCommandSkill, PromptCommandSubagentCompletion, PromptCommandSubagentMention,
    PromptCommandTextRange, PromptIntent, SubagentRunPresentation, SubagentRunStatus, TaskIntent,
};
#[doc(inline)]
pub use plan::{UserSubagentAction, UserSubagentActionKind};
#[doc(inline)]
pub use runtime_context::{
    MAX_WORKSPACE_FACTS, ValidationOutcome, WorkspaceMutation, WorkspaceRuntimeState,
};
#[doc(inline)]
pub use session::{SessionBranchState, SessionInfo};
#[doc(inline)]
pub use stream::{
    CacheContinuation, CacheDecision, CacheResetReason, CacheTransport, StopReason, StreamEvent,
    ToolDefinition,
};
#[doc(inline)]
pub use subagents::{SubagentBrief, SubagentRole};
#[doc(inline)]
pub use usage::Usage;

/// Internal tool-result metadata key used to account child-agent model usage exactly once.
pub const SUBAGENT_USAGE_METADATA_KEY: &str = "mimir_subagent_usage";

/// One-use host bootstrap capability; never a guest or provider environment input.
pub const STUDIO_LOCAL_FD_ENV: &str = "MIMIR_STUDIO_LOCAL_FD";

/// Environment names that must not resolve provider auth or cross host execution boundaries.
#[must_use]
pub fn is_host_private_environment_key(name: &str) -> bool {
    name.eq_ignore_ascii_case(STUDIO_LOCAL_FD_ENV)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use serde_json::{Value, json};
    use std::time::Duration;

    fn reviewable_plan() -> PlanProposal {
        PlanProposal {
            name: " Review plan ".to_string(),
            tabs: vec![PlanTab {
                title: " - [x] 1. Requirements ".to_string(),
                body: " Need it. ".to_string(),
            }],
            delivery_steps: vec![PlanDeliveryStage {
                title: " (2) Verify ".to_string(),
                body: " Run tests. ".to_string(),
            }],
        }
    }

    #[test]
    fn plan_proposal_normalizes_protocol_entry_titles() {
        let plan = reviewable_plan().normalized();

        assert_eq!(plan.name, "Review plan");
        assert_eq!(plan.tabs[0].title, "Requirements");
        assert_eq!(plan.tabs[0].body, "Need it.");
        assert_eq!(plan.delivery_steps[0].title, "Verify");
        assert_eq!(plan.delivery_steps[0].body, "Run tests.");
        assert!(plan.is_reviewable());
    }

    #[test]
    fn plan_proposal_rejects_unknown_fields() {
        let value = json!({
            "name": "Review plan",
            "tabs": [{"title": "Requirements", "body": "Need it."}],
            "delivery_steps": [{"title": "Verify", "body": "Run tests."}],
            "proposal": []
        });

        assert!(serde_json::from_value::<PlanProposal>(value).is_err());
    }

    #[test]
    fn plan_proposal_requires_alphanumeric_review_content() {
        let mut plan = reviewable_plan().normalized();
        plan.tabs[0].title = "---".to_string();

        assert!(!plan.is_reviewable());
    }

    #[test]
    fn assistant_tool_call_serializes_as_camel_case() {
        let message = Message::assistant_blocks(vec![
            ContentBlock::Text {
                text: "I'll check.".to_string(),

                provider_metadata: ProviderMetadata::default(),
            },
            ContentBlock::ToolCall {
                raw_arguments: None,
                invocation: None,
                id: "call_1".to_string(),
                name: "shell".to_string(),
                arguments: json!({ "command": "ls" }),
                provider_data: Value::Null,

                provider_metadata: ProviderMetadata::default(),
            },
        ]);

        let value = serde_json::to_value(message).expect("message should serialize");

        assert_eq!(value["role"], "assistant");
        assert_eq!(value["content"][1]["type"], "toolCall");
        assert_eq!(value["content"][1]["arguments"]["command"], "ls");
        assert!(value["content"][1].get("providerData").is_none());
    }

    #[test]
    fn a_tool_result_saves_its_outcome_and_an_older_one_reads_none() {
        let older = json!({"role": "toolResult", "toolCallId": "call", "toolName": "shell",
            "content": "The user denied this tool call.", "isError": true});
        let Message::ToolResult(mut result) =
            serde_json::from_value::<Message>(older.clone()).expect("older journal line")
        else {
            panic!("tool result")
        };
        assert_eq!(result.outcome, None);
        assert_eq!(
            serde_json::to_value(Message::ToolResult(result.clone())).unwrap(),
            older
        );

        result.outcome = Some(ToolOutcome::Denied {
            reason: Some("Use the staging database instead.".into()),
        });
        let saved = serde_json::to_value(Message::ToolResult(result.clone())).unwrap();
        assert_eq!(
            saved["outcome"],
            json!({"kind": "denied", "reason": "Use the staging database instead."})
        );
        assert_eq!(
            serde_json::from_value::<Message>(saved).unwrap(),
            Message::ToolResult(result)
        );
    }

    #[test]
    fn thinking_kind_defaults_hidden_and_serializes_summary() {
        let message = Message::assistant_blocks(vec![
            ContentBlock::Thinking {
                thinking: "raw".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Hidden,
                duration_ms: 1_250,

                provider_metadata: ProviderMetadata::default(),
            },
            ContentBlock::Thinking {
                thinking: "summary".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Summary,
                duration_ms: 2_500,

                provider_metadata: ProviderMetadata::default(),
            },
        ]);

        let value = serde_json::to_value(&message).expect("message should serialize");
        assert!(value["content"][0].get("kind").is_none());
        assert_eq!(value["content"][1]["kind"], "summary");

        assert_eq!(value["content"][0]["durationMs"], 1_250);
        assert_eq!(value["content"][1]["durationMs"], 2_500);

        let missing_duration = json!({
            "role": "assistant",
            "content": [{
                "type": "thinking",
                "thinking": "unsupported",
            }]
        });
        assert!(serde_json::from_value::<Message>(missing_duration).is_err());
    }
    #[test]
    fn openai_responses_metadata_roundtrips_item_ids_and_phase() {
        let message = Message::assistant_blocks(vec![ContentBlock::Text {
            text: "analysis complete".to_string(),
            provider_metadata: ProviderMetadata::openai_responses(
                "msg_123",
                Some(OpenAiResponsesPhase::FinalAnswer),
            ),
        }]);

        let value = serde_json::to_value(&message).expect("message should serialize");
        assert_eq!(
            value["content"][0]["providerMetadata"]["openaiResponses"]["itemId"],
            "msg_123"
        );
        assert_eq!(
            value["content"][0]["providerMetadata"]["openaiResponses"]["phase"],
            "final_answer"
        );

        let restored: Message = serde_json::from_value(value).expect("message should deserialize");
        assert_eq!(restored, message);
    }

    #[test]
    fn model_context_is_model_text_not_display_text() {
        let message = Message::user_blocks(vec![
            ContentBlock::Text {
                text: "@sample.txt whats in this file?".to_string(),

                provider_metadata: ProviderMetadata::default(),
            },
            ContentBlock::ModelContext {
                text: "sample.txt hidden file body".to_string(),
            },
        ]);

        assert_eq!(message.display_text(), "@sample.txt whats in this file?");
        assert!(
            message
                .model_text()
                .contains("@sample.txt whats in this file?")
        );
        assert!(message.model_text().contains("sample.txt hidden file body"));
    }

    #[test]
    fn display_text_block_is_not_model_text_after_round_trip() {
        let message = Message::user_blocks(vec![
            ContentBlock::DisplayText {
                text: "about sun actually".to_string(),
            },
            ContentBlock::ModelContext {
                text: "<real_time_follow_up>\nabout sun actually\n</real_time_follow_up>"
                    .to_string(),
            },
        ]);

        let value = serde_json::to_value(&message).expect("message should serialize");
        let restored: Message = serde_json::from_value(value).expect("message should deserialize");

        assert_eq!(restored.display_text(), "about sun actually");
        assert_eq!(
            restored.model_text(),
            "<real_time_follow_up>\nabout sun actually\n</real_time_follow_up>"
        );
    }

    #[test]
    fn tool_result_serializes_with_required_link_fields() {
        let message = Message::tool_result_with_details(
            "call_1",
            "shell",
            ToolResultContent::Text("file1\nfile2".to_string()),
            false,
            json!({ "exitCode": 0 }),
        );

        let value = serde_json::to_value(message).expect("message should serialize");

        assert_eq!(value["role"], "toolResult");
        assert_eq!(value["toolCallId"], "call_1");
        assert_eq!(value["toolName"], "shell");
        assert_eq!(value["isError"], false);
        assert_eq!(value["details"]["exitCode"], 0);
    }

    #[test]
    fn usage_merge_keeps_reasoning_tokens_separate() {
        let mut usage = Usage {
            input_tokens: 100,
            output_tokens: 40,
            reasoning_tokens: 12,
            cache_read_tokens: 10,
            cache_write_tokens: 2,
            provider_usage: json!({"provider": "first"}),
            ..Default::default()
        };

        usage.merge(&Usage {
            input_tokens: 7,
            output_tokens: 3,
            reasoning_tokens: 5,
            cache_read_tokens: 4,
            cache_write_tokens: 1,
            provider_usage: json!({"provider": "second"}),
            ..Default::default()
        });

        assert_eq!(usage.input_tokens, 107);
        assert_eq!(usage.output_tokens, 43);
        assert_eq!(usage.reasoning_tokens, 17);
        assert_eq!(usage.total_tokens, 167);
        assert_eq!(usage.total(), 167);
        assert_eq!(usage.cache_read_tokens, 14);
        assert_eq!(usage.cache_write_tokens, 3);
    }
    #[test]
    fn request_token_anchor_round_trips_with_assistant_metadata() {
        let message = Message::assistant_with_metadata(
            MessageContent::Text("answer".to_string()),
            MessageMetadata {
                request_token_anchor: Some(Box::new(RequestTokenAnchor {
                    provider_id: Some("provider".to_string()),
                    model_id: Some("model".to_string()),
                    local_accounting: Some("accounting-v1".to_string()),
                    confirmed_prompt_tokens: 120_000,
                    local_prompt_tokens: 118_000,
                    local_messages_tokens: 80_000,
                })),
                ..MessageMetadata::default()
            },
        );

        let encoded = serde_json::to_value(&message).expect("anchor should serialize");
        let decoded: Message = serde_json::from_value(encoded).expect("anchor should deserialize");
        assert_eq!(decoded.metadata(), message.metadata());

        let historical: RequestTokenAnchor = serde_json::from_value(serde_json::json!({
            "confirmedPromptTokens": 10,
            "localPromptTokens": 20,
            "localMessagesTokens": 15
        }))
        .expect("historical anchor should remain readable as unidentified");
        assert_eq!(historical.provider_id, None);
        assert_eq!(historical.model_id, None);
        assert_eq!(historical.local_accounting, None);
    }

    #[test]
    fn ordinary_task_is_default_and_explicit_modes_round_trip() {
        assert_eq!(TaskIntent::default(), TaskIntent::Task);
        let task = serde_json::to_value(TaskIntent::Task).unwrap();
        assert_eq!(task, json!({"type": "task"}));
        assert_eq!(
            serde_json::from_value::<TaskIntent>(task).unwrap(),
            TaskIntent::Task
        );
        for mode in [SessionMode::Build, SessionMode::Plan] {
            let intent = TaskIntent::Mode { mode };
            let value = serde_json::to_value(&intent).unwrap();
            assert_eq!(value, json!({"type": "mode", "mode": mode.as_str()}));
            assert_eq!(serde_json::from_value::<TaskIntent>(value).unwrap(), intent);
        }
    }

    #[test]
    fn subagent_run_status_serialized_spelling_is_stable() {
        let cases = [
            (SubagentRunStatus::Queued, "queued"),
            (SubagentRunStatus::Running, "running"),
            (SubagentRunStatus::Completed, "completed"),
            (SubagentRunStatus::Failed, "failed"),
            (SubagentRunStatus::Deadline, "deadline"),
            (SubagentRunStatus::Stopped, "stopped"),
            (SubagentRunStatus::Interrupted, "interrupted"),
        ];

        for (status, spelling) in cases {
            let encoded = serde_json::to_string(&status).expect("status should serialize");
            assert_eq!(encoded, format!("\"{spelling}\""));
            assert_eq!(
                serde_json::from_str::<SubagentRunStatus>(&encoded)
                    .expect("status should deserialize"),
                status
            );
        }
    }

    #[test]
    fn retry_after_headers_parse_millis_seconds_and_dates() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after-ms", "2500".parse().unwrap());
        headers.insert(reqwest::header::RETRY_AFTER, "10".parse().unwrap());
        assert_eq!(
            retry_after_from_headers(&headers),
            Some(Duration::from_millis(2_500))
        );

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(reqwest::header::RETRY_AFTER, "3".parse().unwrap());
        assert_eq!(
            retry_after_from_headers(&headers),
            Some(Duration::from_secs(3))
        );

        let mut headers = reqwest::header::HeaderMap::new();
        let future = (Utc::now() + chrono::Duration::seconds(30)).to_rfc2822();
        headers.insert(reqwest::header::RETRY_AFTER, future.parse().unwrap());
        let parsed = retry_after_from_headers(&headers).expect("date should parse");
        assert!(parsed <= Duration::from_secs(30));
        assert!(parsed > Duration::ZERO);
    }
}
