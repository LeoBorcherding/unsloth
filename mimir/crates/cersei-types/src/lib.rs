//! cersei-types: provider-agnostic message, error, and stream types.
//!
//! The transcript message model uses role-specific enum variants so tool
//! results cannot be constructed without their required linkage fields.

mod compaction;
mod error;
mod message;
pub mod mode;
mod plan;
mod session;
mod stream;
pub mod text;
mod usage;

#[doc(inline)]
pub use compaction::{
    ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown,
};
#[doc(inline)]
pub use error::{
    CerseiError, ProviderFailure, RETRYABLE_PROVIDER_STATUSES, Result,
    classify_provider_http_failure, classify_provider_stream_failure, is_retryable_provider_status,
    retry_after_from_headers,
};
#[doc(inline)]
pub use message::{
    AssistantMessage, CitationsConfig, ContentBlock, DocumentSource, IMAGE_SOURCE_TYPE_BASE64,
    IMAGE_SOURCE_TYPE_LOCAL_PATH, IMAGE_SOURCE_TYPE_SESSION_ARTIFACT, ImageDetail, ImageSource,
    Message, MessageContent, MessageMetadata, Role, SystemMessage, TOOL_RESULT_MODEL_GUIDANCE_KEY,
    ThinkingKind, ToolResultContent, ToolResultMessage, UserMessage,
};
#[doc(inline)]
pub use mode::{BuildSubmode, ModeSelection, ModeSelectionOrigin, SessionMode, TurnMode};
#[doc(inline)]
pub use plan::{
    AcceptedPlanContext, PlanArtifactRef, PlanDeliveryStage, PlanProposal, PlanTab,
    PromptCommandLineRange, PromptCommandReference, PromptCommandReferenceKind, PromptCommandSkill,
    PromptCommandSubagentCompletion, PromptCommandSubagentMention, PromptIntent,
    SubagentRunPresentation, SubagentRunStatus, TaskIntent,
};
#[doc(inline)]
pub use session::{MemoryEntry, SessionInfo};
#[doc(inline)]
pub use stream::{StopReason, StreamEvent, ToolDefinition};
#[doc(inline)]
pub use usage::Usage;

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
            },
            ContentBlock::ToolCall {
                id: "call_1".to_string(),
                name: "shell".to_string(),
                arguments: json!({ "command": "ls" }),
                provider_data: Value::Null,
            },
        ]);

        let value = serde_json::to_value(message).expect("message should serialize");

        assert_eq!(value["role"], "assistant");
        assert_eq!(value["content"][1]["type"], "toolCall");
        assert_eq!(value["content"][1]["arguments"]["command"], "ls");
        assert!(value["content"][1].get("providerData").is_none());
    }

    #[test]
    fn thinking_kind_defaults_hidden_and_serializes_summary() {
        let message = Message::assistant_blocks(vec![
            ContentBlock::Thinking {
                thinking: "raw".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Hidden,
            },
            ContentBlock::Thinking {
                thinking: "summary".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Summary,
            },
        ]);

        let value = serde_json::to_value(&message).expect("message should serialize");
        assert!(value["content"][0].get("kind").is_none());
        assert_eq!(value["content"][1]["kind"], "summary");

        let legacy = json!({
            "role": "assistant",
            "content": [{
                "type": "thinking",
                "thinking": "legacy",
            }]
        });
        let restored: Message = serde_json::from_value(legacy).expect("message should deserialize");
        let MessageContent::Blocks(blocks) = restored.content().expect("assistant has content")
        else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { kind, .. } if *kind == ThinkingKind::Hidden
        ));
    }

    #[test]
    fn model_context_is_model_text_not_display_text() {
        let message = Message::user_blocks(vec![
            ContentBlock::Text {
                text: "@sample.txt whats in this file?".to_string(),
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
    fn unknown_content_block_round_trips_all_raw_fields() {
        let raw = json!({
            "type": "providerThing",
            "alpha": 1,
            "nested": { "ok": true }
        });

        let block: ContentBlock = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(serde_json::to_value(block).unwrap(), raw);
    }

    #[test]
    fn usage_merge_keeps_reasoning_tokens_separate() {
        let mut usage = Usage {
            input_tokens: 100,
            output_tokens: 40,
            reasoning_tokens: 12,
            cost_usd: Some(0.10),
            provider_usage: json!({
                "cache_read_tokens": 10,
                "cache_write_tokens": 2,
                "cache_prompt_tokens": 50,
            }),
            ..Default::default()
        };

        usage.merge(&Usage {
            input_tokens: 7,
            output_tokens: 3,
            reasoning_tokens: 5,
            cost_usd: Some(0.02),
            provider_usage: json!({
                "cache_read_tokens": 4,
                "cache_write_tokens": 1,
                "cache_prompt_tokens": 25,
            }),
            ..Default::default()
        });

        assert_eq!(usage.input_tokens, 107);
        assert_eq!(usage.output_tokens, 43);
        assert_eq!(usage.reasoning_tokens, 17);
        assert_eq!(usage.total_tokens, 167);
        assert_eq!(usage.total(), 167);
        assert_eq!(usage.cache_read_tokens(), 14);
        assert_eq!(usage.cache_write_tokens(), 3);
        assert_eq!(usage.cache_prompt_tokens(), 75);
        assert!((usage.cost_usd.unwrap_or_default() - 0.12).abs() < f64::EPSILON);
    }

    #[test]
    fn retryable_errors_include_transient_provider_failures() {
        for status in RETRYABLE_PROVIDER_STATUSES {
            assert!(
                CerseiError::ProviderStatus {
                    status,
                    message: "provider returned error".to_string()
                }
                .is_retryable(),
                "{status} should be retryable"
            );
            assert!(
                CerseiError::Provider(format!("HTTP {status}: provider returned error"))
                    .is_retryable(),
                "HTTP {status} stream errors should be retryable"
            );
            assert!(
                CerseiError::ProviderStream {
                    failure: classify_provider_stream_failure(
                        format!("HTTP {status}: provider returned error"),
                        false,
                        None,
                    ),
                }
                .is_retryable(),
                "classified stream error should be retryable"
            );
        }

        assert!(CerseiError::RateLimit { retry_after: None }.is_retryable());

        for message in [
            "fetch failed: other side closed",
            "upstream connect reset before headers",
            "HTTP/2 request did not get a response",
            "Please retry your request later",
        ] {
            assert!(
                classify_provider_stream_failure(message, false, None).is_retryable(),
                "{message} should be retryable"
            );
        }
        assert!(
            classify_provider_stream_failure(
                "OpenAI Responses stream ended before a terminal response event",
                true,
                None,
            )
            .is_retryable()
        );
    }

    #[test]
    fn retryable_errors_exclude_auth_quota_and_context_failures() {
        assert!(!CerseiError::Auth("missing key".to_string()).is_retryable());
        assert!(
            !CerseiError::ProviderStatus {
                status: 401,
                message: "missing auth".to_string()
            }
            .is_retryable()
        );
        assert!(!CerseiError::Provider("HTTP 401: missing auth".to_string()).is_retryable());
        assert!(
            !CerseiError::ProviderStream {
                failure: classify_provider_stream_failure(
                    "HTTP 429: Monthly usage limit reached",
                    false,
                    None,
                ),
            }
            .is_retryable()
        );

        let throttling = classify_provider_stream_failure(
            "ThrottlingException: Too many tokens, please wait before trying again.",
            false,
            None,
        );
        assert!(!throttling.is_context_overflow());
        assert!(throttling.is_retryable());
        assert!(
            !CerseiError::ContextOverflow {
                used: 200_000,
                limit: 128_000,
                breakdown: ContextTokenBreakdown::default()
            }
            .is_retryable()
        );

        for message in [
            "request_too_large: Request exceeds the maximum size",
            "The input token count (1196265) exceeds the maximum number of tokens allowed",
            "prompt too long; exceeded max context length by 1 tokens",
            "Prompt has 300000 tokens, but the configured context size is 262144 tokens",
        ] {
            let failure = classify_provider_stream_failure(message, false, None);
            assert!(
                failure.is_context_overflow(),
                "{message} should be context overflow"
            );
            assert!(!failure.is_retryable());
        }

        let overflow = classify_provider_http_failure(
            400,
            "This model's maximum context length is 128000 tokens.",
            None,
        );
        assert!(overflow.is_context_overflow());
        assert!(CerseiError::ProviderStream { failure: overflow }.is_context_limit());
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
