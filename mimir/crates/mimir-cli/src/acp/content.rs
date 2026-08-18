use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::Duration,
};

use base64::Engine as _;

use super::{error::invalid_params, tools};
use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        ContentBlock, ContentChunk, EmbeddedResourceResource, SessionId, SessionNotification,
        SessionUpdate, TextContent,
    },
};
use cersei_agent::{FinishedTool, RunImage, RunInput, RunReference, RunReferenceKind};
use cersei_memory::{
    PlanLifecycleStatus, SessionCompactionTrigger, SessionDisplayItem, SessionPlanLifecycle,
    SessionProjectionSnapshot,
};
use cersei_tools::{ToolOutputProfile, ToolPresentation};

use cersei_types::{
    ContentBlock as PersistedContentBlock, ImageSource, Message, MessageContent, ToolResultContent,
    ToolResultMessage,
};

use crate::observability::redact_text;

const MAX_BLOCKS: usize = 256;
const MAX_PROMPT_BYTES: usize = 1024 * 1024;
const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_IMAGE_BYTES_TOTAL: usize = 32 * 1024 * 1024;
const MAX_REPLAY_TEXT_BYTES: usize = 64 * 1024;
pub(crate) fn prompt_input(
    cwd: &Path,
    blocks: &[ContentBlock],
    images_supported: bool,
) -> agent_client_protocol::Result<RunInput> {
    if blocks.is_empty() || blocks.len() > MAX_BLOCKS {
        return Err(invalid_params(
            "prompt must contain a bounded number of content blocks",
        ));
    }
    let mut output = String::new();
    let mut references = Vec::new();
    let mut images = Vec::new();
    let mut image_bytes = 0usize;
    for block in blocks {
        if !output.is_empty() {
            output.push_str("\n\n");
        }
        match block {
            ContentBlock::Text(text) => output.push_str(&text.text),
            ContentBlock::Image(image) => push_image(
                &mut output,
                &mut images,
                &mut image_bytes,
                images_supported,
                &image.data,
                &image.mime_type,
            )?,
            ContentBlock::Resource(resource) => match &resource.resource {
                EmbeddedResourceResource::TextResourceContents(resource) => {
                    validate_resource_uri(&resource.uri)?;
                    output.push_str("Embedded resource: ");
                    output.push_str(&resource.uri);
                    if let Some(mime) = &resource.mime_type {
                        output.push_str(" [");
                        output.push_str(mime);
                        output.push(']');
                    }
                    output.push_str("\n\n");
                    output.push_str(&resource.text);
                }
                EmbeddedResourceResource::BlobResourceContents(resource) => {
                    validate_resource_uri(&resource.uri)?;
                    let mime = resource.mime_type.as_deref().ok_or_else(|| {
                        invalid_params("embedded binary resource must declare an image MIME type")
                    })?;
                    push_image(
                        &mut output,
                        &mut images,
                        &mut image_bytes,
                        images_supported,
                        &resource.blob,
                        mime,
                    )?;
                }
                _ => return Err(invalid_params("unsupported embedded resource type")),
            },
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
            ContentBlock::Audio(_) => {
                return Err(invalid_params("audio prompt content is unsupported"));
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
    Ok(RunInput::new(output)
        .with_references(references)
        .with_images(images))
}

fn push_image(
    output: &mut String,
    images: &mut Vec<RunImage>,
    total_bytes: &mut usize,
    images_supported: bool,
    data: &str,
    mime: &str,
) -> agent_client_protocol::Result<()> {
    if !images_supported {
        return Err(invalid_params(
            "the selected model does not support image input",
        ));
    }
    if !matches!(mime, "image/png" | "image/jpeg" | "image/webp") {
        return Err(invalid_params("unsupported image MIME type"));
    }
    if data.len()
        > MAX_IMAGE_BYTES
            .saturating_mul(4)
            .div_ceil(3)
            .saturating_add(4)
    {
        return Err(invalid_params("image exceeds the maximum size"));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|_| invalid_params("image data is not valid base64"))?;
    if decoded.is_empty() || decoded.len() > MAX_IMAGE_BYTES {
        return Err(invalid_params("image exceeds the maximum size"));
    }

    let expected = match mime {
        "image/png" => image::ImageFormat::Png,
        "image/jpeg" => image::ImageFormat::Jpeg,
        "image/webp" => image::ImageFormat::WebP,
        _ => unreachable!("MIME checked above"),
    };
    if image::guess_format(&decoded).ok() != Some(expected)
        || image::load_from_memory_with_format(&decoded, expected).is_err()
    {
        return Err(invalid_params(
            "image data does not match its MIME type or cannot be decoded",
        ));
    }
    *total_bytes = total_bytes.saturating_add(decoded.len());
    if *total_bytes > MAX_IMAGE_BYTES_TOTAL {
        return Err(invalid_params(
            "prompt images exceed the aggregate size limit",
        ));
    }
    let placeholder = format!("[Image {}]", images.len() + 1);
    output.push_str(&placeholder);
    images.push(RunImage::new(
        placeholder,
        ImageSource::base64(mime, data, None),
    ));
    Ok(())
}

fn validate_resource_uri(uri: &str) -> agent_client_protocol::Result<()> {
    if uri.len() > MAX_PROMPT_BYTES || url::Url::parse(uri).is_err() {
        return Err(invalid_params("invalid embedded resource URI"));
    }
    Ok(())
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

#[derive(Debug, Clone)]
struct ReplayTool {
    name: String,
    input: serde_json::Value,
}

struct ReplayTranslator {
    tools: HashMap<String, ReplayTool>,
    activity: super::events::EventTranslator,
}

impl ReplayTranslator {
    fn new(cwd: &Path) -> Self {
        Self {
            tools: HashMap::new(),
            activity: super::events::EventTranslator::new(cwd, 0),
        }
    }
}

impl ReplayTranslator {
    fn translate_item(&mut self, item: &SessionDisplayItem, updates: &mut Vec<SessionUpdate>) {
        match item {
            SessionDisplayItem::Message(message) => self.translate_message(message, updates),
            SessionDisplayItem::SubagentCompletions(completions) => {
                for completion in completions {
                    updates.extend(self.activity.subagent_completion(completion));
                }
            }
            SessionDisplayItem::PlanLifecycle(lifecycle) => {
                if lifecycle.status != PlanLifecycleStatus::ReviewPending
                    || lifecycle.source_tool_id.is_none()
                {
                    push_agent_text(updates, plan_lifecycle_text(lifecycle));
                }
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
            return;
        }
        let presentation = tools::inferred_presentation(name);
        self.tools.insert(
            id.to_string(),
            ReplayTool {
                name: name.to_string(),
                input: arguments.clone(),
            },
        );
        updates.extend(
            self.activity
                .tool_started(name, id, arguments, &presentation),
        );
    }

    fn translate_tool_result(
        &mut self,
        result: &ToolResultMessage,
        updates: &mut Vec<SessionUpdate>,
    ) {
        let Some(saved) = self.tools.remove(&result.tool_call_id) else {
            return;
        };
        let presentation = ToolPresentation::from_details(&result.details)
            .unwrap_or_else(|| tools::inferred_presentation(&saved.name));
        let output_profile = ToolOutputProfile::from_details(&result.details).unwrap_or_default();
        let finished = FinishedTool {
            name: saved.name,
            id: result.tool_call_id.clone(),
            input: saved.input,
            result: visible_tool_result_text(result),
            model_result: String::new(),
            is_error: result.is_error,
            details: result.details.clone(),
            output_profile,
            presentation,
            duration: Duration::ZERO,
        };
        updates.extend(self.activity.tool_finished(&finished));

        if !result.is_error
            && let Some(proposal) = cersei_tools::submit::proposal_from_details(&result.details)
        {
            let snapshot = super::plans::proposal_snapshot(&proposal);
            updates.push(SessionUpdate::Plan(snapshot));
            push_agent_text(updates, super::plans::proposal_acknowledgment(&proposal));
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
    use agent_client_protocol::schema::v1::{
        BlobResourceContents, EmbeddedResource, ImageContent, ResourceLink, TextResourceContents,
    };
    use cersei_memory::{SessionCompactionDisplay, SessionDisplayItem};
    use cersei_types::{
        OpenAiResponsesPhase, PlanArtifactIdentity, PromptCommandSubagentCompletion,
        ProviderMetadata, SubagentRunStatus, ThinkingKind, ToolResultContent,
    };

    fn test_png_base64() -> String {
        let image = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([0, 0, 0, 255]),
        ));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image
            .write_to(&mut bytes, image::ImageFormat::Png)
            .expect("test PNG should encode");
        base64::engine::general_purpose::STANDARD.encode(bytes.into_inner())
    }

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
        let input = prompt_input(temp.path(), &blocks, true).expect("baseline content");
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
    fn rich_prompt_maps_images_and_embedded_resources_without_fallback_text() {
        let temp = tempfile::tempdir().expect("tempdir");
        let blocks = vec![
            ContentBlock::from("inspect these"),
            ContentBlock::Image(ImageContent::new(test_png_base64(), "image/png")),
            ContentBlock::Resource(EmbeddedResource::new(
                EmbeddedResourceResource::TextResourceContents(
                    TextResourceContents::new("embedded sentinel", "file:///virtual/context.txt")
                        .mime_type("text/plain"),
                ),
            )),
            ContentBlock::Resource(EmbeddedResource::new(
                EmbeddedResourceResource::BlobResourceContents(
                    BlobResourceContents::new(test_png_base64(), "file:///virtual/image.png")
                        .mime_type("image/png"),
                ),
            )),
        ];

        let input = prompt_input(temp.path(), &blocks, true).expect("rich prompt");
        assert_eq!(input.images().len(), 2);
        assert!(input.visible_text().contains("[Image 1]"));
        assert!(input.visible_text().contains("embedded sentinel"));
        assert!(input.visible_text().contains("file:///virtual/context.txt"));
    }

    #[test]
    fn rich_prompt_rejects_malformed_images_and_text_only_models() {
        let temp = tempfile::tempdir().expect("tempdir");
        let malformed = ContentBlock::Image(ImageContent::new(
            base64::engine::general_purpose::STANDARD.encode(b"png"),
            "image/png",
        ));
        assert!(prompt_input(temp.path(), &[malformed], true).is_err());

        let valid = ContentBlock::Image(ImageContent::new(test_png_base64(), "image/png"));
        assert!(prompt_input(temp.path(), &[valid], false).is_err());
    }

    #[test]
    fn rich_prompt_rejects_bad_base64_audio_and_non_image_blobs() {
        let temp = tempfile::tempdir().expect("tempdir");
        assert!(
            prompt_input(
                temp.path(),
                &[ContentBlock::Image(ImageContent::new(
                    "not-base64",
                    "image/png",
                ))],
                true,
            )
            .is_err()
        );
        let audio: ContentBlock = serde_json::from_value(serde_json::json!({
            "type": "audio", "data": "YQ==", "mimeType": "audio/wav"
        }))
        .expect("audio block");
        assert!(prompt_input(temp.path(), &[audio], true).is_err());
        let binary = ContentBlock::Resource(EmbeddedResource::new(
            EmbeddedResourceResource::BlobResourceContents(
                BlobResourceContents::new("YQ==", "file:///virtual/data.bin")
                    .mime_type("application/octet-stream"),
            ),
        ));
        assert!(prompt_input(temp.path(), &[binary], true).is_err());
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

                notice_kind: cersei_memory::PlanNoticeKind::Submitted,
                status: PlanLifecycleStatus::ReviewPending,
                source_tool_id: Some("submit-1".to_string()),
            }),
            SessionDisplayItem::SubagentCompletions(vec![completion]),
        ];

        let updates = translate_display_items(Path::new("/repo"), &items);

        assert_eq!(updates.len(), 5);
        assert!(matches!(
            &updates[0],
            SessionUpdate::UserMessageChunk(chunk) if chunk_text(chunk) == "Please ship it."
        ));
        assert!(matches!(
            &updates[1],
            SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "I will prepare the plan."
        ));
        assert!(matches!(
            &updates[2],
            SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "Waiting for review."
        ));
        assert!(matches!(&updates[3], SessionUpdate::Plan(plan) if plan.entries.len() == 2));
        assert!(matches!(
            &updates[4],
            SessionUpdate::AgentMessageChunk(chunk)
                if chunk_text(chunk) == "Plan “ship-feature” is ready (1 step)."
        ));
        assert!(updates.iter().all(|update| !matches!(
            update,
            SessionUpdate::ToolCall(_) | SessionUpdate::ToolCallUpdate(_)
        )));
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
    fn replayed_mcp_rich_card_matches_live_terminal_content() {
        let details = serde_json::json!({
            "mcp_server": "fixture",
            "mcp_tool": "rich",
            "mcp_display_content": [
                {"type": "text", "text": "ACP_REPLAY_SENTINEL"},
                {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"}
            ]
        });
        let input = serde_json::json!({
            "action": "call_tool",
            "server": "fixture",
            "tool": "rich"
        });
        let live = tools::finished_tool(
            Path::new("/repo"),
            &FinishedTool {
                name: "mcp".to_string(),
                id: "mcp-rich".to_string(),
                input: input.clone(),
                result: "ACP_REPLAY_SENTINEL\n\n[image: image/png]".to_string(),
                model_result: String::new(),
                is_error: false,
                details: details.clone(),
                output_profile: ToolOutputProfile::default(),
                presentation: tools::inferred_presentation("mcp"),
                duration: Duration::ZERO,
            },
        );
        let items = vec![
            SessionDisplayItem::Message(Message::assistant_blocks(vec![
                PersistedContentBlock::ToolCall {
                    id: "mcp-rich".to_string(),
                    name: "mcp".to_string(),
                    arguments: input,
                    provider_data: serde_json::Value::Null,
                    provider_metadata: ProviderMetadata::default(),
                },
            ])),
            SessionDisplayItem::Message(Message::tool_result_with_details(
                "mcp-rich",
                "mcp",
                ToolResultContent::Text("ACP_REPLAY_SENTINEL\n\n[image: image/png]".to_string()),
                false,
                details,
            )),
        ];

        let updates = translate_display_items(Path::new("/repo"), &items);
        let SessionUpdate::ToolCallUpdate(replayed) = &updates[1] else {
            panic!("expected replayed terminal MCP update");
        };
        assert_eq!(replayed.fields.content, live.fields.content);
        assert_eq!(replayed.fields.status, live.fields.status);
        assert_eq!(replayed.fields.raw_output, live.fields.raw_output);
        let encoded = serde_json::to_string(replayed).expect("replay should serialize");
        assert_eq!(encoded.matches("ACP_REPLAY_SENTINEL").count(), 1);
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
