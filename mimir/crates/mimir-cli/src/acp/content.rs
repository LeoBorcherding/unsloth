use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::Duration,
};

use super::{error::invalid_params, tools};
use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        ContentBlock, ContentChunk, SessionId, SessionNotification, SessionUpdate, TextContent,
    },
};
use cersei_agent::{FinishedTool, RunInput, RunReference, RunReferenceKind};
use cersei_memory::{
    PlanLifecycleStatus, SessionCompactionTrigger, SessionDisplayItem, SessionPlanLifecycle,
    SessionProjectionSnapshot,
};
use cersei_tools::{ToolOutputProfile, ToolPresentation};

use cersei_types::{
    ContentBlock as PersistedContentBlock, Message, MessageContent,
    PromptCommandSubagentCompletion, ToolResultContent, ToolResultMessage,
};

use crate::observability::redact_text;

const MAX_BLOCKS: usize = 256;
const MAX_PROMPT_BYTES: usize = 1024 * 1024;
const MAX_REPLAY_TEXT_BYTES: usize = 64 * 1024;
pub(crate) fn prompt_input(
    cwd: &Path,
    blocks: &[ContentBlock],
) -> agent_client_protocol::Result<RunInput> {
    if blocks.is_empty() || blocks.len() > MAX_BLOCKS {
        return Err(invalid_params(
            "prompt must contain a bounded number of content blocks",
        ));
    }
    let mut output = String::new();
    let mut references = Vec::new();
    for block in blocks {
        if !output.is_empty() {
            output.push_str("\n\n");
        }
        match block {
            ContentBlock::Text(text) => output.push_str(&text.text),
            ContentBlock::ResourceLink(link) => {
                if let Some(path) = resource_path(cwd, &link.uri)? {
                    let kind = if path.is_dir() {
                        RunReferenceKind::Directory
                    } else {
                        RunReferenceKind::File
                    };
                    references.push(RunReference::new(link.name.clone(), path, kind));
                }
                output.push_str("Referenced resource: ");
                output.push_str(&link.name);
                output.push_str(" (");
                output.push_str(&link.uri);
                output.push(')');
                if let Some(title) = &link.title {
                    output.push_str(" — ");
                    output.push_str(title);
                }
                if let Some(mime) = &link.mime_type {
                    output.push_str(" [");
                    output.push_str(mime);
                    output.push(']');
                }
            }
            _ => return Err(invalid_params("unsupported prompt content type")),
        }
        if output.len() > MAX_PROMPT_BYTES {
            return Err(invalid_params("prompt exceeds the maximum size"));
        }
    }
    if output.trim().is_empty() {
        return Err(invalid_params("prompt must not be empty"));
    }
    Ok(RunInput::new(output).with_references(references))
}

fn resource_path(cwd: &Path, uri: &str) -> agent_client_protocol::Result<Option<PathBuf>> {
    if uri.len() > MAX_PROMPT_BYTES {
        return Err(invalid_params("resource URI is too large"));
    }
    let url = url::Url::parse(uri).map_err(|_| invalid_params("invalid resource URI"))?;
    if url.scheme() != "file" {
        return Ok(None);
    }
    let path = url
        .to_file_path()
        .map_err(|()| invalid_params("invalid file resource URI"))?
        .canonicalize()
        .map_err(|_| invalid_params("file resource must exist"))?;
    let root = cwd
        .canonicalize()
        .map_err(|_| invalid_params("session cwd no longer exists"))?;
    if !path.starts_with(root) {
        return Err(invalid_params("file resource is outside the session cwd"));
    }
    Ok(Some(path))
}

/// Replays display-safe messages in active-branch projection order.
pub(crate) fn replay_visible(
    connection: &ConnectionTo<Client>,
    session_id: &SessionId,
    cwd: &Path,
    projection: &SessionProjectionSnapshot,
) -> agent_client_protocol::Result<()> {
    for update in replay_updates(cwd, projection) {
        connection.send_notification(SessionNotification::new(session_id.clone(), update))?;
    }
    Ok(())
}

/// Purely translates durable active-branch display items into stable ACP v1 updates.
pub(crate) fn replay_updates(
    cwd: &Path,
    projection: &SessionProjectionSnapshot,
) -> Vec<SessionUpdate> {
    translate_display_items(cwd, &projection.display_items)
}

fn translate_display_items(cwd: &Path, items: &[SessionDisplayItem]) -> Vec<SessionUpdate> {
    let mut translator = ReplayTranslator::new(cwd);
    let mut updates = Vec::new();
    for item in items {
        translator.translate_item(item, &mut updates);
    }
    updates
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplayToolStatus {
    InProgress,
    Completed,
    Failed,
}

#[derive(Debug, Clone)]
struct ReplayTool {
    status: ReplayToolStatus,
    name: String,
    input: serde_json::Value,
}

struct ReplayTranslator<'a> {
    cwd: &'a Path,
    tools: HashMap<String, ReplayTool>,
}

impl<'a> ReplayTranslator<'a> {
    fn new(cwd: &'a Path) -> Self {
        Self {
            cwd,
            tools: HashMap::new(),
        }
    }
}

impl ReplayTranslator<'_> {
    fn translate_item(&mut self, item: &SessionDisplayItem, updates: &mut Vec<SessionUpdate>) {
        match item {
            SessionDisplayItem::Message(message) => self.translate_message(message, updates),
            SessionDisplayItem::SubagentCompletions(completions) => {
                for completion in completions {
                    push_agent_text(updates, subagent_completion_text(completion));
                }
            }
            SessionDisplayItem::PlanLifecycle(lifecycle) => {
                push_agent_text(updates, plan_lifecycle_text(lifecycle));
            }
            SessionDisplayItem::Compaction(compaction) => {
                if compaction.trigger == SessionCompactionTrigger::Manual {
                    push_agent_text(updates, "Manual history checkpoint applied.");
                }
            }
            SessionDisplayItem::BranchSummary(_) => {}
        }
    }

    fn translate_message(&mut self, message: &Message, updates: &mut Vec<SessionUpdate>) {
        match message {
            Message::User(message) => {
                self.translate_content(&message.content, true, updates);
            }
            Message::Assistant(message) => {
                self.translate_content(&message.content, false, updates);
            }
            Message::ToolResult(result) => self.translate_tool_result(result, updates),
            Message::System(_) => {}
        }
    }

    fn translate_content(
        &mut self,
        content: &MessageContent,
        user: bool,
        updates: &mut Vec<SessionUpdate>,
    ) {
        match content {
            MessageContent::Text(text) => push_message_text(updates, user, text),
            MessageContent::Blocks(blocks) => {
                for block in blocks {
                    match block {
                        PersistedContentBlock::Text { text, .. }
                        | PersistedContentBlock::DisplayText { text } => {
                            push_message_text(updates, user, text);
                        }
                        PersistedContentBlock::ToolCall {
                            id,
                            name,
                            arguments,
                            ..
                        } if !user => self.translate_tool_start(id, name, arguments, updates),
                        PersistedContentBlock::Image { .. } => push_message_text(
                            updates,
                            user,
                            if user {
                                "A saved user image is unavailable for ACP replay."
                            } else {
                                "A saved assistant image is unavailable for ACP replay."
                            },
                        ),
                        PersistedContentBlock::ModelContext { .. }
                        | PersistedContentBlock::ToolCall { .. }
                        | PersistedContentBlock::Thinking { .. }
                        | PersistedContentBlock::RedactedThinking { .. } => {}
                    }
                }
            }
        }
    }

    fn translate_tool_start(
        &mut self,
        id: &str,
        name: &str,
        arguments: &serde_json::Value,
        updates: &mut Vec<SessionUpdate>,
    ) {
        if self.tools.contains_key(id) {
            push_agent_text(
                updates,
                format!(
                    "A repeated saved tool call for `{}` could not be replayed structurally.",
                    display_tool_name(name)
                ),
            );
        } else {
            let presentation = tools::inferred_presentation(name);
            self.tools.insert(
                id.to_string(),
                ReplayTool {
                    status: ReplayToolStatus::InProgress,
                    name: name.to_string(),
                    input: arguments.clone(),
                },
            );
            updates.push(SessionUpdate::ToolCall(tools::started_tool(
                self.cwd,
                name,
                id,
                arguments,
                &presentation,
            )));
        }

        if name == cersei_tools::tool_names::UPDATE_STATUS
            && let Some(plan) = super::plans::status_snapshot(arguments)
        {
            updates.push(SessionUpdate::Plan(plan));
        }
    }

    fn translate_tool_result(
        &mut self,
        result: &ToolResultMessage,
        updates: &mut Vec<SessionUpdate>,
    ) {
        let terminal = if result.is_error {
            ReplayToolStatus::Failed
        } else {
            ReplayToolStatus::Completed
        };
        if self.tools.get(&result.tool_call_id).is_some_and(|tool| {
            matches!(
                tool.status,
                ReplayToolStatus::Completed | ReplayToolStatus::Failed
            ) && tool.status != terminal
        }) {
            push_agent_text(
                updates,
                format!(
                    "A conflicting saved result for tool `{}` could not be replayed structurally.",
                    display_tool_name(&result.tool_name)
                ),
            );
            return;
        }

        let saved = self.tools.get(&result.tool_call_id).cloned();
        let name = saved
            .as_ref()
            .map_or(result.tool_name.as_str(), |tool| tool.name.as_str());
        let input = saved
            .as_ref()
            .map_or(serde_json::Value::Null, |tool| tool.input.clone());
        self.tools.insert(
            result.tool_call_id.clone(),
            ReplayTool {
                status: terminal,
                name: name.to_string(),
                input: input.clone(),
            },
        );
        let presentation = ToolPresentation::from_details(&result.details)
            .unwrap_or_else(|| tools::inferred_presentation(name));
        let output_profile = ToolOutputProfile::from_details(&result.details).unwrap_or_default();
        let finished = FinishedTool {
            name: name.to_string(),
            id: result.tool_call_id.clone(),
            input,
            result: visible_tool_result_text(result),
            model_result: String::new(),
            is_error: result.is_error,
            details: result.details.clone(),
            output_profile,
            presentation,
            duration: Duration::ZERO,
        };
        updates.push(SessionUpdate::ToolCallUpdate(tools::finished_tool(
            self.cwd, &finished,
        )));

        if !result.is_error
            && let Some(proposal) = cersei_tools::submit::proposal_from_details(&result.details)
        {
            updates.push(SessionUpdate::Plan(super::plans::proposal_snapshot(
                &proposal,
            )));
            updates.extend(
                super::plans::proposal_message_chunks(&proposal)
                    .into_iter()
                    .map(|text| SessionUpdate::AgentMessageChunk(text_chunk(text))),
            );
        }
    }
}

fn visible_tool_result_text(result: &ToolResultMessage) -> String {
    let text = result.display_content_text();
    if !text.is_empty() {
        return redact_text(&text);
    }
    match &result.content {
        ToolResultContent::Blocks(blocks) if !blocks.is_empty() => {
            "Tool returned saved non-text content that is unavailable for ACP replay.".to_string()
        }
        ToolResultContent::Text(_) | ToolResultContent::Blocks(_) => String::new(),
    }
}

fn plan_lifecycle_text(lifecycle: &SessionPlanLifecycle) -> String {
    let state = match lifecycle.status {
        PlanLifecycleStatus::Drafting => "is being drafted",
        PlanLifecycleStatus::ReviewPending => "is ready for review",
        PlanLifecycleStatus::SavedStopped => "was saved and stopped",
        PlanLifecycleStatus::Accepted => "was accepted",
        PlanLifecycleStatus::Implementing => "is being implemented",
        PlanLifecycleStatus::Completed => "was completed",
        PlanLifecycleStatus::Abandoned => "was abandoned",
    };
    let name = lifecycle.artifact.display_name.trim();
    if name.is_empty() {
        format!("The saved plan {state}.")
    } else {
        format!("Plan “{name}” {state}.")
    }
}

fn subagent_completion_text(completion: &PromptCommandSubagentCompletion) -> String {
    crate::subagents::notice::completion_text(completion)
}

fn display_tool_name(name: &str) -> &str {
    let name = name.trim();
    if name.is_empty() { "Tool" } else { name }
}

fn push_message_text(updates: &mut Vec<SessionUpdate>, user: bool, text: &str) {
    if text.is_empty() {
        return;
    }
    let chunk = text_chunk(bounded_replay_text(&redact_text(text)));
    updates.push(if user {
        SessionUpdate::UserMessageChunk(chunk)
    } else {
        SessionUpdate::AgentMessageChunk(chunk)
    });
}

fn push_agent_text(updates: &mut Vec<SessionUpdate>, text: impl AsRef<str>) {
    let text = text.as_ref();
    if !text.is_empty() {
        updates.push(SessionUpdate::AgentMessageChunk(text_chunk(
            bounded_replay_text(&redact_text(text)),
        )));
    }
}

fn bounded_replay_text(value: &str) -> String {
    bounded_bytes(value, MAX_REPLAY_TEXT_BYTES)
}

fn bounded_bytes(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_string();
    }
    const MARKER: &str = "\n…[replay truncated]";
    let end = max_bytes.saturating_sub(MARKER.len());
    format!(
        "{}{}",
        cersei_types::text::prefix_bytes_on_char_boundary(value, end),
        MARKER
    )
}

pub(crate) fn send_agent_text(
    connection: &ConnectionTo<Client>,
    session_id: &SessionId,
    text: impl Into<String>,
) -> agent_client_protocol::Result<()> {
    connection.send_notification(SessionNotification::new(
        session_id.clone(),
        SessionUpdate::AgentMessageChunk(text_chunk(text)),
    ))
}

fn text_chunk(text: impl Into<String>) -> ContentChunk {
    ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::schema::v1::{ResourceLink, ToolCallStatus};
    use cersei_memory::{SessionCompactionDisplay, SessionDisplayItem};
    use cersei_types::{
        OpenAiResponsesPhase, PlanArtifactIdentity, PromptCommandSubagentCompletion,
        ProviderMetadata, SubagentRunStatus, ThinkingKind, ToolResultContent,
    };

    #[test]
    fn baseline_prompt_supports_text_and_scoped_resource_links() {
        let temp = tempfile::tempdir().expect("tempdir");
        let file = temp.path().join("context.txt");
        std::fs::write(&file, "context").expect("fixture");
        let blocks = vec![
            ContentBlock::from("hello"),
            ContentBlock::ResourceLink(ResourceLink::new(
                "context",
                url::Url::from_file_path(&file)
                    .expect("file URL")
                    .to_string(),
            )),
        ];
        let input = prompt_input(temp.path(), &blocks).expect("baseline content");
        assert!(input.visible_text().contains("hello"));
        assert!(
            input
                .visible_text()
                .contains("Referenced resource: context")
        );
        assert_eq!(input.references().len(), 1);
        assert_eq!(input.references()[0].path(), file);
    }

    #[test]
    fn replay_translation_preserves_mixed_display_item_order() {
        let proposal = serde_json::json!({
            "tool": cersei_tools::tool_names::SUBMIT,
            "plan": {
                "name": "ship-feature",
                "tabs": [{"title": "Requirements", "body": "Keep the API stable."}],
                "delivery_steps": [{"title": "Verify", "body": "Run focused tests."}]
            },
            "private": "details-secret"
        });
        let completion = PromptCommandSubagentCompletion::new(
            "private-agent-id",
            "explore",
            "Trace callers",
            SubagentRunStatus::Completed,
            "Found the call graph.",
        );
        let items = vec![
            SessionDisplayItem::Message(Message::user("Please ship it.")),
            SessionDisplayItem::Message(Message::assistant_blocks(vec![
                PersistedContentBlock::Text {
                    text: "I will prepare the plan.".to_string(),
                    provider_metadata: ProviderMetadata::default(),
                },
                PersistedContentBlock::ToolCall {
                    id: "submit-1".to_string(),
                    name: cersei_tools::tool_names::SUBMIT.to_string(),
                    arguments: serde_json::json!({"api_key": "input-secret"}),
                    provider_data: serde_json::json!({"opaque": "provider-secret"}),
                    provider_metadata: ProviderMetadata::default(),
                },
                PersistedContentBlock::DisplayText {
                    text: "Waiting for review.".to_string(),
                },
            ])),
            SessionDisplayItem::Message(Message::tool_result_with_details(
                "submit-1",
                cersei_tools::tool_names::SUBMIT,
                ToolResultContent::Text("Plan submitted.".to_string()),
                false,
                proposal,
            )),
            SessionDisplayItem::PlanLifecycle(SessionPlanLifecycle {
                artifact: PlanArtifactIdentity::new("plan-1", "ship-feature", "Ship feature"),
                status: PlanLifecycleStatus::ReviewPending,
                source_tool_id: Some("submit-1".to_string()),
            }),
            SessionDisplayItem::SubagentCompletions(vec![completion]),
        ];

        let updates = translate_display_items(Path::new("/repo"), &items);

        assert_eq!(updates.len(), 9);
        assert!(matches!(
            &updates[0],
            SessionUpdate::UserMessageChunk(chunk) if chunk_text(chunk) == "Please ship it."
        ));
        assert!(matches!(
            &updates[1],
            SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "I will prepare the plan."
        ));
        let SessionUpdate::ToolCall(started) = &updates[2] else {
            panic!("expected tool start");
        };
        assert_eq!(started.tool_call_id.to_string(), "submit-1");
        assert_eq!(started.status, ToolCallStatus::InProgress);
        assert_eq!(
            started.raw_input,
            Some(serde_json::json!({"api_key": "[redacted]"}))
        );
        assert!(matches!(
            &updates[3],
            SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "Waiting for review."
        ));
        assert!(matches!(
            &updates[4],
            SessionUpdate::ToolCallUpdate(update)
                if update.tool_call_id.to_string() == "submit-1"
                    && update.fields.status == Some(ToolCallStatus::Completed)
        ));
        assert!(matches!(&updates[5], SessionUpdate::Plan(plan) if plan.entries.len() == 2));
        assert!(matches!(
            &updates[6],
            SessionUpdate::AgentMessageChunk(chunk)
                if chunk_text(chunk).contains("# ship-feature")
        ));
        assert!(matches!(
            &updates[7],
            SessionUpdate::AgentMessageChunk(chunk)
                if chunk_text(chunk) == "Plan “Ship feature” is ready for review."
        ));
        assert!(matches!(
            &updates[8],
            SessionUpdate::AgentMessageChunk(chunk)
                if chunk_text(chunk).contains("Explore completed · attempt 1: Trace callers")
        ));
    }

    #[test]
    fn replayed_mcp_operation_keeps_its_semantic_title() {
        let items = vec![
            SessionDisplayItem::Message(Message::assistant_blocks(vec![
                PersistedContentBlock::ToolCall {
                    id: "mcp-1".to_string(),
                    name: "mcp".to_string(),
                    arguments: serde_json::json!({"server": "docs", "action": "list_tools"}),
                    provider_data: serde_json::Value::Null,
                    provider_metadata: ProviderMetadata::default(),
                },
            ])),
            SessionDisplayItem::Message(Message::tool_result_with_details(
                "mcp-1",
                "mcp",
                ToolResultContent::Text("listed".to_string()),
                false,
                serde_json::Value::Null,
            )),
        ];

        let updates = translate_display_items(Path::new("/repo"), &items);
        assert!(matches!(
            &updates[0],
            SessionUpdate::ToolCall(tool) if tool.title == "MCP docs: list_tools"
        ));
        assert!(matches!(
            &updates[1],
            SessionUpdate::ToolCallUpdate(update)
                if update.fields.title.as_deref() == Some("MCP docs: list_tools")
        ));
    }

    #[test]
    fn replay_suppresses_hidden_data_and_bounds_visible_content() {
        let metadata = ProviderMetadata::openai_responses(
            "provider-metadata-secret",
            Some(OpenAiResponsesPhase::FinalAnswer),
        );
        let oversized = "x".repeat(MAX_REPLAY_TEXT_BYTES + 100);
        let items = vec![
            SessionDisplayItem::Message(Message::system("system-compaction-secret")),
            SessionDisplayItem::Message(Message::assistant_blocks(vec![
                PersistedContentBlock::Text {
                    text: oversized.clone(),
                    provider_metadata: metadata.clone(),
                },
                PersistedContentBlock::ModelContext {
                    text: "model-context-secret".to_string(),
                },
                PersistedContentBlock::Thinking {
                    thinking: "hidden-reasoning-secret".to_string(),
                    signature: "thinking-signature-secret".to_string(),
                    kind: ThinkingKind::Hidden,
                    duration_ms: 0,
                    provider_metadata: metadata.clone(),
                },
                PersistedContentBlock::RedactedThinking {
                    data: "redacted-thinking-secret".to_string(),
                },
                PersistedContentBlock::ToolCall {
                    id: "read-1".to_string(),
                    name: "read_file".to_string(),
                    arguments: serde_json::json!({"token": "tool-input-secret"}),
                    provider_data: serde_json::json!({"id": "tool-provider-secret"}),
                    provider_metadata: metadata.clone(),
                },
            ])),
            SessionDisplayItem::Message(Message::tool_result_with_details(
                "read-1",
                "read_file",
                ToolResultContent::Blocks(vec![
                    PersistedContentBlock::Text {
                        text: r#"{"password":"result-text-secret"}"#.to_string(),
                        provider_metadata: metadata,
                    },
                    PersistedContentBlock::ModelContext {
                        text: "result-model-secret".to_string(),
                    },
                ]),
                false,
                serde_json::json!({"credential": "result-details-secret"}),
            )),
            SessionDisplayItem::Compaction(SessionCompactionDisplay {
                trigger: SessionCompactionTrigger::Automatic,
                checkpoint_id: "automatic-secret-id".to_string(),
            }),
            SessionDisplayItem::BranchSummary("visible branch facts".to_string()),
            SessionDisplayItem::Compaction(SessionCompactionDisplay {
                trigger: SessionCompactionTrigger::Manual,
                checkpoint_id: "manual-secret-id".to_string(),
            }),
        ];

        let updates = translate_display_items(Path::new("/repo"), &items);
        let serialized = serde_json::to_string(&updates).expect("updates should serialize");

        assert!(!serialized.contains("secret"));
        assert!(serialized.contains("[redacted]"));
        assert!(!serialized.contains("visible branch facts"));
        assert!(serialized.contains("Manual history checkpoint applied"));
        let SessionUpdate::AgentMessageChunk(first) = &updates[0] else {
            panic!("expected bounded assistant text");
        };
        let text = chunk_text(first);
        assert!(text.ends_with("…[replay truncated]"));
        assert!(text.len() <= MAX_REPLAY_TEXT_BYTES);
        let SessionUpdate::ToolCall(started) = &updates[1] else {
            panic!("expected sanitized tool start");
        };
        assert!(started.raw_input.is_some());
        assert!(
            !serde_json::to_string(&started.raw_input)
                .unwrap()
                .contains("secret")
        );
    }

    fn chunk_text(chunk: &ContentChunk) -> &str {
        let ContentBlock::Text(text) = &chunk.content else {
            panic!("expected text chunk");
        };
        &text.text
    }
}
