//! Context analyzer: token breakdown by category.

use mimir_types::{ContentBlock, Message, MessageContent, RequestTokenAnchor, ToolResultContent};

// The fallback estimator uses a chars/4 heuristic when provider usage is
// unavailable. Keep Mimir aligned so fallback estimates do not trigger
// compaction far earlier than provider-reported usage would.
const APPROX_CHARS_PER_TOKEN: u64 = 4;

// Provider image tokenization varies substantially. A fixed upper-biased estimate keeps context
// pressure useful without coupling the core analyzer to provider or model naming conventions.
const CONSERVATIVE_IMAGE_TOKENS: u64 = 8_192;

/// Reserve shared by request admission and proactive history checkpoints.
pub(crate) const CONTEXT_SAFETY_TOKENS: u64 = 4_096;

/// Identity of the local estimator used by persisted request-token anchors.
pub const LOCAL_TOKEN_ACCOUNTING: &str = "mimir_chars4_images8192_v1";

// ─── Context analysis ────────────────────────────────────────────────────────

/// Token count breakdown of the current context.
#[derive(Debug, Clone, Default)]
pub struct ContextAnalysis {
    pub system_prompt_tokens: u64,
    pub tool_definitions_tokens: u64,
    pub conversation_history_tokens: u64,
    pub tool_results_tokens: u64,
    pub attachments_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct PromptTokenUsage {
    pub used_prompt_tokens: u64,
    pub confirmed_prompt_tokens: u64,
    pub estimated_tail_tokens: i64,
    pub provider_confirmed: bool,
}

/// Reconciles a fully assembled local prompt with a matching provider-confirmed boundary.
#[must_use]
pub fn reconcile_prompt_tokens(
    messages: &[Message],
    local_prompt_tokens: u64,
    provider_id: &str,
    model_id: &str,
) -> PromptTokenUsage {
    reconcile_prompt_tokens_from_anchor(
        messages,
        local_prompt_tokens,
        |anchor| anchor.local_prompt_tokens,
        |anchor| {
            anchor.provider_id.as_deref() == Some(provider_id)
                && anchor.model_id.as_deref() == Some(model_id)
                && anchor.local_accounting.as_deref() == Some(LOCAL_TOKEN_ACCOUNTING)
        },
    )
}

/// Reconciles a persisted message projection when its anchor has known local provenance.
#[must_use]
pub fn reconcile_projected_prompt_tokens(messages: &[Message]) -> PromptTokenUsage {
    let local_messages_tokens = analyze_context(None, None, messages).total_tokens;
    reconcile_prompt_tokens_from_anchor(
        messages,
        local_messages_tokens,
        |anchor| anchor.local_messages_tokens,
        |anchor| {
            anchor.provider_id.is_some()
                && anchor.model_id.is_some()
                && anchor.local_accounting.as_deref() == Some(LOCAL_TOKEN_ACCOUNTING)
        },
    )
}

fn reconcile_prompt_tokens_from_anchor(
    messages: &[Message],
    local_tokens: u64,
    anchor_tokens: impl FnOnce(&RequestTokenAnchor) -> u64,
    accepts_anchor: impl FnOnce(&RequestTokenAnchor) -> bool,
) -> PromptTokenUsage {
    let anchor = messages.iter().rev().find_map(|message| match message {
        Message::Assistant(assistant) => assistant.request_token_anchor.as_ref(),
        Message::User(_) | Message::System(_) | Message::ToolResult(_) => None,
    });
    let Some(anchor) = anchor.filter(|anchor| accepts_anchor(anchor)) else {
        return PromptTokenUsage {
            used_prompt_tokens: local_tokens,
            confirmed_prompt_tokens: 0,
            estimated_tail_tokens: i64::try_from(local_tokens).unwrap_or(i64::MAX),
            provider_confirmed: false,
        };
    };
    let delta = i128::from(local_tokens) - i128::from(anchor_tokens(anchor));
    let used = (i128::from(anchor.confirmed_prompt_tokens) + delta).clamp(0, i128::from(u64::MAX));
    PromptTokenUsage {
        used_prompt_tokens: u64::try_from(used).unwrap_or(u64::MAX),
        confirmed_prompt_tokens: anchor.confirmed_prompt_tokens,
        estimated_tail_tokens: i64::try_from(delta).unwrap_or(if delta < 0 {
            i64::MIN
        } else {
            i64::MAX
        }),
        provider_confirmed: true,
    }
}

// ─── Analysis ────────────────────────────────────────────────────────────────

fn estimate_tokens(text: &str) -> u64 {
    let len = u64::try_from(text.len()).unwrap_or(u64::MAX);
    len.div_ceil(APPROX_CHARS_PER_TOKEN)
}

/// Analyze context window usage by category.
#[must_use]
pub fn analyze_context(
    system_prompt: Option<&str>,
    tool_defs_json: Option<&str>,
    messages: &[Message],
) -> ContextAnalysis {
    let system_prompt_tokens = system_prompt.map_or(0, estimate_tokens);
    let tool_definitions_tokens = tool_defs_json.map_or(0, estimate_tokens);

    let mut conversation_tokens: u64 = 0;
    let mut tool_result_tokens: u64 = 0;
    let mut attachment_tokens: u64 = 0;

    for msg in messages {
        if let Message::ToolResult(tool_result) = msg {
            let (tokens, attachments) = estimate_tool_result_tokens(&tool_result.content);
            tool_result_tokens = tool_result_tokens.saturating_add(tokens);
            attachment_tokens = attachment_tokens.saturating_add(attachments);
            continue;
        }

        let (message_tokens, attachments) = match msg.content() {
            Some(MessageContent::Text(text)) => (estimate_tokens(text), 0),
            Some(MessageContent::Blocks(blocks)) => estimate_content_blocks(blocks),
            None => (0, 0),
        };
        conversation_tokens = conversation_tokens.saturating_add(message_tokens);
        attachment_tokens = attachment_tokens.saturating_add(attachments);
    }

    let total = system_prompt_tokens
        .saturating_add(tool_definitions_tokens)
        .saturating_add(conversation_tokens)
        .saturating_add(tool_result_tokens)
        .saturating_add(attachment_tokens);

    ContextAnalysis {
        system_prompt_tokens,
        tool_definitions_tokens,
        conversation_history_tokens: conversation_tokens,
        tool_results_tokens: tool_result_tokens,
        attachments_tokens: attachment_tokens,
        total_tokens: total,
    }
}

fn estimate_tool_result_tokens(content: &ToolResultContent) -> (u64, u64) {
    match content {
        ToolResultContent::Text(text) => (estimate_tokens(text), 0),
        ToolResultContent::Blocks(blocks) => estimate_content_blocks(blocks),
    }
}

fn estimate_content_blocks(blocks: &[ContentBlock]) -> (u64, u64) {
    blocks.iter().fold((0u64, 0u64), |(text, images), block| {
        if matches!(block, ContentBlock::Image { .. }) {
            (text, images.saturating_add(CONSERVATIVE_IMAGE_TOKENS))
        } else {
            (
                text.saturating_add(estimate_content_block_tokens(block)),
                images,
            )
        }
    })
}

fn estimate_content_block_tokens(block: &ContentBlock) -> u64 {
    match block {
        ContentBlock::Text { text, .. } | ContentBlock::ModelContext { text } => {
            estimate_tokens(text)
        }
        ContentBlock::ToolCall { arguments, .. } => {
            estimate_tokens(&serde_json::to_string(arguments).unwrap_or_default())
        }
        ContentBlock::Thinking { thinking, .. } => estimate_tokens(thinking),
        _ => 10,
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_messages() -> Vec<Message> {
        vec![
            Message::user("Read the file src/main.rs"),
            Message::assistant_blocks(vec![
                ContentBlock::Text {
                    text: "Here's the file:".into(),

                    provider_metadata: mimir_types::ProviderMetadata::default(),
                },
                ContentBlock::ToolCall {
                    raw_arguments: None,
                    invocation: None,
                    id: "t1".into(),
                    name: "Read".into(),
                    arguments: serde_json::json!({"file_path": "src/main.rs"}),
                    provider_data: serde_json::Value::Null,

                    provider_metadata: mimir_types::ProviderMetadata::default(),
                },
            ]),
            Message::tool_result(
                "t1",
                "Read",
                "fn main() { println!(\"hello\"); }".repeat(100),
                false,
            ),
            Message::assistant("The main function prints hello."),
        ]
    }

    #[test]
    fn test_analyze_context() {
        let mut messages = sample_messages();
        messages.push(Message::user_blocks(vec![ContentBlock::Image {
            source: mimir_types::ImageSource::base64("image/png", "AA==", None),
        }]));
        let analysis = analyze_context(
            Some("You are a helpful assistant."),
            Some(r#"[{"name":"Read","description":"Read files"}]"#),
            &messages,
        );

        assert_eq!(
            [
                analysis.system_prompt_tokens,
                analysis.tool_definitions_tokens,
                analysis.conversation_history_tokens,
                analysis.tool_results_tokens,
                analysis.attachments_tokens,
                analysis.total_tokens,
            ],
            [7, 11, 26, 800, 8_192, 9_036]
        );
    }

    #[test]
    fn fallback_text_estimate_matches_chars_per_token() {
        let messages = vec![Message::tool_result(
            "dense",
            "shell",
            "a".repeat(10_000),
            false,
        )];
        let analysis = analyze_context(None, None, &messages);
        assert_eq!(analysis.tool_results_tokens, 2_500);
    }

    #[test]
    fn provider_anchor_reconciles_full_request_and_message_only_projection() {
        let mut messages = vec![Message::user("prior task"), Message::assistant("answer")];
        let anchored_messages = analyze_context(None, None, &messages).total_tokens;
        let local_prompt_tokens = anchored_messages.saturating_add(40_000);
        let Message::Assistant(assistant) = &mut messages[1] else {
            unreachable!("fixture contains an assistant message");
        };
        assistant.request_token_anchor = Some(Box::new(RequestTokenAnchor {
            provider_id: Some("provider-a".to_string()),
            model_id: Some("model-a".to_string()),
            local_accounting: Some(LOCAL_TOKEN_ACCOUNTING.to_string()),
            confirmed_prompt_tokens: 116_000,
            local_prompt_tokens,
            local_messages_tokens: anchored_messages,
        }));
        messages.push(Message::user("next task with a locally estimated tail"));

        let current_messages = analyze_context(None, None, &messages).total_tokens;
        let message_delta = current_messages.saturating_sub(anchored_messages);
        let full = reconcile_prompt_tokens(
            &messages,
            local_prompt_tokens.saturating_add(message_delta),
            "provider-a",
            "model-a",
        );
        let projected = reconcile_projected_prompt_tokens(&messages);

        assert_eq!(full.used_prompt_tokens, 116_000 + message_delta);
        assert_eq!(projected.used_prompt_tokens, full.used_prompt_tokens);
        assert_eq!(full.confirmed_prompt_tokens, 116_000);
        assert_eq!(
            full.estimated_tail_tokens,
            i64::try_from(message_delta).expect("value is within the supported range")
        );
        assert!(full.provider_confirmed);
    }

    #[test]
    fn first_provider_anchor_can_correct_a_conservative_estimate_downward() {
        let mut messages = vec![Message::user("task"), Message::assistant("answer")];
        let local_messages_tokens = analyze_context(None, None, &messages).total_tokens;
        let Message::Assistant(assistant) = &mut messages[1] else {
            unreachable!("fixture ends with an assistant message");
        };
        assistant.request_token_anchor = Some(Box::new(RequestTokenAnchor {
            provider_id: Some("provider-a".to_string()),
            model_id: Some("model-a".to_string()),
            local_accounting: Some(LOCAL_TOKEN_ACCOUNTING.to_string()),
            confirmed_prompt_tokens: 6_000,
            local_prompt_tokens: 8_000,
            local_messages_tokens,
        }));

        let usage = reconcile_prompt_tokens(&messages, 8_000, "provider-a", "model-a");

        assert_eq!(usage.used_prompt_tokens, 6_000);
        assert_eq!(usage.confirmed_prompt_tokens, 6_000);
        assert_eq!(usage.estimated_tail_tokens, 0);
        assert!(usage.provider_confirmed);
    }

    #[test]
    fn reconciliation_tracks_frame_tool_image_reasoning_and_compaction_changes() {
        let mut messages = sample_messages();
        let anchored_messages = analyze_context(None, None, &messages).total_tokens;
        let Message::Assistant(anchor_message) = messages.last_mut().expect("assistant anchor")
        else {
            unreachable!("sample ends with an assistant message");
        };
        anchor_message.request_token_anchor = Some(Box::new(RequestTokenAnchor {
            provider_id: Some("provider-a".to_string()),
            model_id: Some("model-a".to_string()),
            local_accounting: Some(LOCAL_TOKEN_ACCOUNTING.to_string()),
            confirmed_prompt_tokens: 90_000,
            local_prompt_tokens: anchored_messages + 5_000,
            local_messages_tokens: anchored_messages,
        }));

        messages.extend([
            Message::assistant_blocks(vec![ContentBlock::Thinking {
                thinking: "private reasoning tail".repeat(100),
                signature: String::new(),
                kind: mimir_types::ThinkingKind::Hidden,
                duration_ms: 0,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            }]),
            Message::tool_result("later-tool", "shell", "tool output tail".repeat(100), false),
            Message::user_blocks(vec![ContentBlock::Image {
                source: mimir_types::ImageSource::base64("image/png", "AA==", None),
            }]),
        ]);
        let current_messages = analyze_context(None, None, &messages).total_tokens;
        let tail = current_messages - anchored_messages;

        let usage =
            reconcile_prompt_tokens(&messages, current_messages + 6_500, "provider-a", "model-a");
        assert_eq!(usage.used_prompt_tokens, 90_000 + tail + 1_500);
        assert_eq!(
            usage.estimated_tail_tokens,
            i64::try_from(tail + 1_500).expect("value is within the supported range")
        );

        let compacted = vec![messages[3].clone()];
        let compacted_tokens = analyze_context(None, None, &compacted).total_tokens;
        let usage = reconcile_projected_prompt_tokens(&compacted);
        assert_eq!(
            usage.used_prompt_tokens,
            90_000 - (anchored_messages - compacted_tokens)
        );
        assert!(usage.estimated_tail_tokens < 0);
    }

    #[test]
    fn missing_provider_usage_uses_the_complete_local_prompt() {
        let usage = reconcile_prompt_tokens(
            &[Message::assistant("history")],
            12_345,
            "provider-a",
            "model-a",
        );

        assert_eq!(usage.used_prompt_tokens, 12_345);
        assert_eq!(usage.confirmed_prompt_tokens, 0);
        assert_eq!(usage.estimated_tail_tokens, 12_345);
        assert!(!usage.provider_confirmed);
    }
    #[test]
    fn mismatched_or_unidentified_anchor_uses_raw_local_estimate() {
        let mut messages = vec![Message::user("task"), Message::assistant("answer")];
        let local_tokens = analyze_context(None, None, &messages).total_tokens;
        let Message::Assistant(assistant) = &mut messages[1] else {
            unreachable!("fixture ends with an assistant message");
        };
        assistant.request_token_anchor = Some(Box::new(RequestTokenAnchor {
            provider_id: Some("provider-a".to_string()),
            model_id: Some("model-a".to_string()),
            local_accounting: Some(LOCAL_TOKEN_ACCOUNTING.to_string()),
            confirmed_prompt_tokens: 10,
            local_prompt_tokens: 100_000,
            local_messages_tokens: 100_000,
        }));

        for (provider_id, model_id) in [("provider-b", "model-a"), ("provider-a", "model-b")] {
            let usage = reconcile_prompt_tokens(&messages, local_tokens, provider_id, model_id);
            assert_eq!(usage.used_prompt_tokens, local_tokens);
            assert!(!usage.provider_confirmed);
        }

        let Message::Assistant(assistant) = &mut messages[1] else {
            unreachable!("fixture ends with an assistant message");
        };
        assistant
            .request_token_anchor
            .as_mut()
            .expect("anchor exists")
            .local_accounting = None;
        let usage = reconcile_prompt_tokens(&messages, local_tokens, "provider-a", "model-a");
        assert_eq!(usage.used_prompt_tokens, local_tokens);
        assert!(!usage.provider_confirmed);
    }
}
