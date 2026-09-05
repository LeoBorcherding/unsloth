//! Context analyzer: token breakdown by category.

use mimir_types::{ContentBlock, Message, MessageContent, RequestTokenAnchor, ToolResultContent};

const CONTEXT_VIZ_BAR_WIDTH: usize = 40;
const CONTEXT_VIZ_BAR_WIDTH_TOKENS: u64 = 40;

// The fallback estimator uses a chars/4 heuristic when provider usage is
// unavailable. Keep Mimir aligned so fallback estimates do not trigger
// compaction far earlier than provider-reported usage would.
const APPROX_CHARS_PER_TOKEN: u64 = 4;

// Provider image tokenization varies substantially. A fixed upper-biased estimate keeps context
// pressure useful without coupling the core analyzer to provider or model naming conventions.
const CONSERVATIVE_IMAGE_TOKENS: u64 = 8_192;

// ─── Context categories ─────────────────────────────────────────────────────

/// Token breakdown categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextCategory {
    SystemPrompt,
    ToolDefinitions,
    ConversationHistory,
    ToolResults,
    Attachments,
    Unknown,
}

impl ContextCategory {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::SystemPrompt => "System Prompt",
            Self::ToolDefinitions => "Tool Definitions",
            Self::ConversationHistory => "Conversation",
            Self::ToolResults => "Tool Results",
            Self::Attachments => "Attachments",
            Self::Unknown => "Other",
        }
    }
}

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
    /// 0.0 (not compressible) to 1.0 (highly compressible).
    pub compressibility: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct PromptTokenUsage {
    pub used_prompt_tokens: u64,
    pub confirmed_prompt_tokens: u64,
    pub estimated_tail_tokens: i64,
    pub provider_confirmed: bool,
}

/// Reconciles a fully assembled local prompt with the latest provider-confirmed request boundary.
#[must_use]
pub fn reconcile_prompt_tokens(messages: &[Message], local_prompt_tokens: u64) -> PromptTokenUsage {
    reconcile_prompt_tokens_from_anchor(messages, local_prompt_tokens, |anchor| {
        anchor.local_prompt_tokens
    })
}

/// Reconciles a persisted message projection when request-level system and tool overhead is absent.
#[must_use]
pub fn reconcile_projected_prompt_tokens(messages: &[Message]) -> PromptTokenUsage {
    let local_messages_tokens = analyze_context(None, None, messages).total_tokens;
    reconcile_prompt_tokens_from_anchor(messages, local_messages_tokens, |anchor| {
        anchor.local_messages_tokens
    })
}

fn reconcile_prompt_tokens_from_anchor(
    messages: &[Message],
    local_tokens: u64,
    anchor_tokens: impl FnOnce(&RequestTokenAnchor) -> u64,
) -> PromptTokenUsage {
    let anchor = messages.iter().rev().find_map(|message| match message {
        Message::Assistant(assistant) => assistant.request_token_anchor.as_ref(),
        Message::User(_) | Message::System(_) | Message::ToolResult(_) => None,
    });
    let Some(anchor) = anchor else {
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

impl ContextAnalysis {
    /// Percentage of context used by a category.
    #[must_use]
    pub fn category_pct(&self, cat: ContextCategory) -> f64 {
        if self.total_tokens == 0 {
            return 0.0;
        }
        let tokens = match cat {
            ContextCategory::SystemPrompt => self.system_prompt_tokens,
            ContextCategory::ToolDefinitions => self.tool_definitions_tokens,
            ContextCategory::ConversationHistory => self.conversation_history_tokens,
            ContextCategory::ToolResults => self.tool_results_tokens,
            ContextCategory::Attachments => self.attachments_tokens,
            ContextCategory::Unknown => 0,
        };
        tokens_as_f64(tokens) / tokens_as_f64(self.total_tokens)
    }
}

// ─── Analysis ────────────────────────────────────────────────────────────────

fn estimate_tokens(text: &str) -> u64 {
    let len = u64::try_from(text.len()).unwrap_or(u64::MAX);
    len.div_ceil(APPROX_CHARS_PER_TOKEN)
}

fn tokens_as_f64(tokens: u64) -> f64 {
    u32::try_from(tokens).map_or(f64::from(u32::MAX), f64::from)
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

    // Compressibility: tool results are ~90% compressible, conversation is ~50%
    let compressibility = if total > 0 {
        (tokens_as_f64(tool_result_tokens) * 0.9 + tokens_as_f64(conversation_tokens) * 0.5)
            / tokens_as_f64(total)
    } else {
        0.0
    };

    ContextAnalysis {
        system_prompt_tokens,
        tool_definitions_tokens,
        conversation_history_tokens: conversation_tokens,
        tool_results_tokens: tool_result_tokens,
        attachments_tokens: attachment_tokens,
        total_tokens: total,
        compressibility,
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

/// Format a human-readable context visualization.
#[must_use]
pub fn format_ctx_viz(analysis: &ContextAnalysis, context_limit: u64) -> String {
    let usage_pct = if context_limit > 0 {
        (tokens_as_f64(analysis.total_tokens) / tokens_as_f64(context_limit)) * 100.0
    } else {
        0.0
    };

    let filled_tokens = if context_limit > 0 {
        analysis
            .total_tokens
            .saturating_mul(CONTEXT_VIZ_BAR_WIDTH_TOKENS)
            .checked_div(context_limit)
            .unwrap_or_default()
            .min(CONTEXT_VIZ_BAR_WIDTH_TOKENS)
    } else {
        0
    };
    let filled = usize::try_from(filled_tokens).unwrap_or(CONTEXT_VIZ_BAR_WIDTH);
    let bar: String = format!(
        "[{}{}]",
        "#".repeat(filled),
        ".".repeat(CONTEXT_VIZ_BAR_WIDTH - filled)
    );

    let categories = [
        (ContextCategory::SystemPrompt, analysis.system_prompt_tokens),
        (
            ContextCategory::ToolDefinitions,
            analysis.tool_definitions_tokens,
        ),
        (
            ContextCategory::ConversationHistory,
            analysis.conversation_history_tokens,
        ),
        (ContextCategory::ToolResults, analysis.tool_results_tokens),
    ];

    let mut lines = vec![
        format!(
            "Context: {} {:.1}% of {} tokens",
            bar, usage_pct, context_limit
        ),
        String::new(),
    ];

    for (cat, tokens) in &categories {
        if *tokens > 0 {
            let pct =
                (tokens_as_f64(*tokens) / tokens_as_f64(analysis.total_tokens.max(1))) * 100.0;
            lines.push(format!(
                "  {:<20} {:>8} tokens ({:.1}%)",
                cat.label(),
                tokens,
                pct
            ));
        }
    }

    lines.push(format!(
        "\n  Compressibility: {:.0}%",
        analysis.compressibility * 100.0
    ));
    lines.join("\n")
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
        let messages = sample_messages();
        let analysis = analyze_context(
            Some("You are a helpful assistant."),
            Some(r#"[{"name":"Read","description":"Read files"}]"#),
            &messages,
        );

        assert!(analysis.system_prompt_tokens > 0);
        assert!(analysis.tool_definitions_tokens > 0);
        assert!(analysis.conversation_history_tokens > 0);
        assert!(analysis.tool_results_tokens > 0);
        assert!(analysis.total_tokens > 0);
        assert!(analysis.compressibility > 0.0);
        assert!(analysis.compressibility <= 1.0);
    }

    #[test]
    fn test_category_pct() {
        let analysis = ContextAnalysis {
            system_prompt_tokens: 100,
            tool_definitions_tokens: 200,
            conversation_history_tokens: 300,
            tool_results_tokens: 400,
            attachments_tokens: 0,
            total_tokens: 1000,
            compressibility: 0.5,
        };

        assert!((analysis.category_pct(ContextCategory::SystemPrompt) - 0.1).abs() < 0.01);
        assert!((analysis.category_pct(ContextCategory::ToolResults) - 0.4).abs() < 0.01);
    }

    #[test]
    fn test_format_ctx_viz() {
        let analysis = ContextAnalysis {
            system_prompt_tokens: 5000,
            tool_definitions_tokens: 3000,
            conversation_history_tokens: 20000,
            tool_results_tokens: 10000,
            attachments_tokens: 0,
            total_tokens: 38000,
            compressibility: 0.5,
        };
        let viz = format_ctx_viz(&analysis, 200_000);
        assert!(viz.contains("Context:"));
        assert!(viz.contains("System Prompt"));
        assert!(viz.contains("Compressibility"));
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
        assistant.request_token_anchor = Some(RequestTokenAnchor {
            confirmed_prompt_tokens: 116_000,
            local_prompt_tokens,
            local_messages_tokens: anchored_messages,
        });
        messages.push(Message::user("next task with a locally estimated tail"));

        let current_messages = analyze_context(None, None, &messages).total_tokens;
        let message_delta = current_messages.saturating_sub(anchored_messages);
        let full =
            reconcile_prompt_tokens(&messages, local_prompt_tokens.saturating_add(message_delta));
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
        assistant.request_token_anchor = Some(RequestTokenAnchor {
            confirmed_prompt_tokens: 6_000,
            local_prompt_tokens: 8_000,
            local_messages_tokens,
        });

        let usage = reconcile_prompt_tokens(&messages, 8_000);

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
        anchor_message.request_token_anchor = Some(RequestTokenAnchor {
            confirmed_prompt_tokens: 90_000,
            local_prompt_tokens: anchored_messages + 5_000,
            local_messages_tokens: anchored_messages,
        });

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

        let usage = reconcile_prompt_tokens(&messages, current_messages + 6_500);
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
        let usage = reconcile_prompt_tokens(&[Message::assistant("history")], 12_345);

        assert_eq!(usage.used_prompt_tokens, 12_345);
        assert_eq!(usage.confirmed_prompt_tokens, 0);
        assert_eq!(usage.estimated_tail_tokens, 12_345);
        assert!(!usage.provider_confirmed);
    }

    #[test]
    fn test_empty_analysis() {
        let analysis = analyze_context(None, None, &[]);
        assert_eq!(analysis.total_tokens, 0);
        assert!(analysis.compressibility.abs() < f64::EPSILON);
    }
}
