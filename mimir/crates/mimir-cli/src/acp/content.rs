use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::Duration,
};

use base64::Engine as _;

use super::error::invalid_params;
use agent_client_protocol::schema::v1::{
    ContentBlock, ContentChunk, EmbeddedResourceResource, SessionUpdate, TextContent,
};
use mimir_agent::{FinishedTool, RunImage, RunInput, RunReference, RunReferenceKind};
use mimir_memory::{
    PlanLifecycleStatus, SessionCompactionTrigger, SessionDisplayItem, SessionPlanLifecycle,
    SessionProjectionSnapshot,
};
use mimir_tools::{ToolOutputProfile, ToolPresentation};

use mimir_types::{
    ContentBlock as PersistedContentBlock, ImageSource, Message, MessageContent, ToolResultContent,
    ToolResultMessage,
};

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

/// The attachment's public transcript cursor and its single activity reducer.
/// Journal entry IDs, not text equality, identify committed messages.
pub(crate) struct Transcript {
    seen: std::collections::HashSet<String>,
    tools: HashMap<String, SavedTool>,
    pub(crate) activity: super::events::EventTranslator,
    lifecycle: Option<SessionPlanLifecycle>,
}

struct SavedTool {
    name: String,
    input: serde_json::Value,
    presentation: ToolPresentation,
}

impl Transcript {
    pub(crate) fn new(cwd: &Path, context_window: u64) -> Self {
        Self {
            seen: std::collections::HashSet::new(),
            tools: HashMap::new(),
            activity: super::events::EventTranslator::new(cwd, context_window),
            lifecycle: None,
        }
    }

    pub(crate) fn reconcile(
        &mut self,
        projection: &SessionProjectionSnapshot,
        replay: bool,
    ) -> Vec<SessionUpdate> {
        self.reconcile_entries(&projection.display_items, replay)
    }

    /// A queued event can only publish the durable prefix committed at its
    /// emission, never a later result or answer found in the latest journal.
    pub(crate) fn reconcile_through(
        &mut self,
        projection: &SessionProjectionSnapshot,
        entry_id: &str,
    ) -> Vec<SessionUpdate> {
        let Some(end) = projection
            .display_items
            .iter()
            .position(|entry| entry.entry_id == entry_id)
        else {
            return Vec::new();
        };
        self.reconcile_entries(&projection.display_items[..=end], false)
    }

    fn reconcile_entries(
        &mut self,
        entries: &[mimir_memory::SessionDisplayEntry],
        replay: bool,
    ) -> Vec<SessionUpdate> {
        let mut updates = Vec::new();
        for entry in entries {
            if self.seen.insert(entry.entry_id.clone()) {
                self.translate_item(&entry.entry_id, &entry.item, replay, &mut updates);
            }
        }
        updates
    }

    /// Recover in journal order, attaching live handles after their own admission
    /// and before their result. Replay deliberately never receives these handles.
    pub(super) fn recover(
        &mut self,
        projection: &SessionProjectionSnapshot,
        bindings: &[super::terminal::TerminalBinding],
    ) -> Vec<SessionUpdate> {
        let mut updates = Vec::new();
        for binding in bindings {
            updates.extend(
                self.activity
                    .bind_terminal(&binding.invocation_id, &binding.terminal_id),
            );
        }
        for entry in &projection.display_items {
            if self.seen.insert(entry.entry_id.clone()) {
                self.translate_item(&entry.entry_id, &entry.item, false, &mut updates);
                for binding in bindings {
                    updates.extend(
                        self.activity
                            .bind_terminal(&binding.invocation_id, &binding.terminal_id),
                    );
                }
            }
        }
        updates
    }

    pub(crate) fn plan_lifecycle(
        &mut self,
        lifecycle: &SessionPlanLifecycle,
        message_id: Option<&str>,
    ) -> Vec<SessionUpdate> {
        if self.lifecycle.as_ref() == Some(lifecycle) {
            return Vec::new();
        }
        self.lifecycle = Some(lifecycle.clone());
        let mut updates = self.activity.plan_lifecycle(lifecycle.status);
        if lifecycle.status != PlanLifecycleStatus::ReviewPending
            || lifecycle.source_tool_id.is_none()
        {
            if let Some(message_id) = message_id {
                push_message_text(
                    &mut updates,
                    message_id,
                    false,
                    &plan_lifecycle_text(lifecycle),
                );
            } else {
                push_agent_text(&mut updates, plan_lifecycle_text(lifecycle));
            }
        }
        updates
    }

    fn translate_item(
        &mut self,
        entry_id: &str,
        item: &SessionDisplayItem,
        replay: bool,
        updates: &mut Vec<SessionUpdate>,
    ) {
        match item {
            SessionDisplayItem::Message(message) => match message {
                Message::User(message) if replay => {
                    self.translate_content(entry_id, &message.content, true, updates)
                }
                Message::Assistant(message)
                    if message.stop_reason == Some(mimir_types::StopReason::Error) =>
                {
                    // Error-stop entries contain host-authored provider diagnostics,
                    // not public model replies. Keep those diagnostics off live/replay wire.
                    push_message_text(
                        updates,
                        entry_id,
                        false,
                        "The provider request failed; check provider availability and logs on the host running Mimir, then retry.",
                    );
                }

                Message::Assistant(message) => {
                    self.translate_content(entry_id, &message.content, false, updates)
                }
                Message::ToolResult(result) => self.translate_tool_result(result, updates),
                Message::User(_) | Message::System(_) => {}
            },
            SessionDisplayItem::SubagentCompletions(completions) => {
                for completion in completions {
                    updates.extend(self.activity.subagent_completion(completion));
                }
            }
            SessionDisplayItem::PlanLifecycle(lifecycle) => {
                updates.extend(self.plan_lifecycle(lifecycle, Some(entry_id)));
            }
            SessionDisplayItem::Compaction(compaction) if replay => {
                let text = if compaction.trigger == SessionCompactionTrigger::Manual {
                    "Manual history checkpoint applied."
                } else {
                    "History checkpoint applied."
                };
                push_message_text(updates, entry_id, false, text);
            }
            SessionDisplayItem::PluginSnapshot(snapshot) => {
                push_message_text(updates, entry_id, false, &snapshot.fallback);
            }
            SessionDisplayItem::Compaction(_) | SessionDisplayItem::BranchSummary(_) => {}
        }
    }

    fn translate_content(
        &mut self,
        message_id: &str,
        content: &MessageContent,
        user: bool,
        updates: &mut Vec<SessionUpdate>,
    ) {
        match content {
            MessageContent::Text(text) => push_message_text(updates, message_id, user, text),
            MessageContent::Blocks(blocks) => {
                for block in blocks {
                    match block {
                        PersistedContentBlock::Text { text, .. }
                        | PersistedContentBlock::DisplayText { text } => {
                            push_message_text(updates, message_id, user, text)
                        }
                        PersistedContentBlock::ToolCall {
                            id,
                            name,
                            arguments,
                            invocation: Some(invocation),
                            ..
                        } if !user => {
                            self.tools
                                .entry(invocation.id.clone())
                                .or_insert_with(|| SavedTool {
                                    name: name.clone(),
                                    input: arguments.clone(),
                                    presentation: invocation.start.clone(),
                                });
                            updates.extend(self.activity.translate(
                                &mimir_agent::SessionEvent::Tool(mimir_agent::ToolEvent::Started {
                                    name: name.clone(),
                                    id: id.clone(),
                                    invocation_id: invocation.id.clone(),
                                    input: arguments.clone(),
                                    presentation: invocation.start.clone(),
                                }),
                            ));
                        }
                        PersistedContentBlock::Image { .. } => push_message_text(
                            updates,
                            message_id,
                            user,
                            "A saved image is unavailable for ACP replay.",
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

    fn translate_tool_result(
        &mut self,
        result: &ToolResultMessage,
        updates: &mut Vec<SessionUpdate>,
    ) {
        let Some(invocation_id) = &result.invocation_id else {
            return;
        };
        let Some(saved) = self.tools.remove(invocation_id) else {
            return;
        };
        let output_profile = ToolOutputProfile::from_details(&result.details).unwrap_or_default();
        let finished = FinishedTool {
            name: saved.name,
            id: result.tool_call_id.clone(),
            invocation_id: invocation_id.clone(),
            input: saved.input,
            result: visible_tool_result_text(result),
            model_result: String::new(),
            is_error: result.is_error,
            details: result.details.clone(),
            output_profile,
            presentation: result.presentation.clone().unwrap_or(saved.presentation),
            display_content: result.display_content.clone(),
            duration: Duration::ZERO,
        };
        updates.extend(self.activity.tool_finished(&finished));
        if !result.is_error
            && let Some(proposal) = mimir_tools::submit::proposal_from_details(&result.details)
        {
            updates.extend(
                self.activity
                    .plan_update(super::plans::proposal_snapshot(&proposal)),
            );
        }
    }
}

#[cfg(test)]
fn translate_display_items(cwd: &Path, items: &[SessionDisplayItem]) -> Vec<SessionUpdate> {
    let mut transcript = Transcript::new(cwd, 0);
    let mut updates = Vec::new();
    for (index, item) in items.iter().enumerate() {
        transcript.translate_item(&format!("entry-{index}"), item, true, &mut updates);
    }
    updates
}

fn visible_tool_result_text(result: &ToolResultMessage) -> String {
    let text = result.display_content_text();
    if !text.is_empty() {
        return text;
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

fn push_message_text(updates: &mut Vec<SessionUpdate>, message_id: &str, user: bool, text: &str) {
    let mut remaining = text;
    // Bound individual wire frames without discarding public history.
    while !remaining.is_empty() {
        let chunk =
            mimir_types::text::prefix_bytes_on_char_boundary(remaining, MAX_REPLAY_TEXT_BYTES);
        remaining = &remaining[chunk.len()..];
        let chunk = text_chunk(chunk).message_id(message_id);
        updates.push(if user {
            SessionUpdate::UserMessageChunk(chunk)
        } else {
            SessionUpdate::AgentMessageChunk(chunk)
        });
    }
}

fn push_agent_text(updates: &mut Vec<SessionUpdate>, text: impl AsRef<str>) {
    push_message_text(
        updates,
        &transient_message_id(),
        false,
        &format!("{}\n\n", text.as_ref()),
    );
}

/// Notices are event-local, never identities from the durable transcript.
pub(super) fn transient_message_id() -> String {
    format!("notice:{}", mimir_memory::new_session_id())
}

fn text_chunk(text: impl Into<String>) -> ContentChunk {
    ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acp::tools;
    use agent_client_protocol::schema::v1::{
        BlobResourceContents, EmbeddedResource, ImageContent, ResourceLink, TextResourceContents,
    };
    use mimir_memory::{SessionCompactionDisplay, SessionDisplayItem};
    use mimir_types::{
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
            "tool": mimir_tools::tool_names::SUBMIT,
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
                    raw_arguments: None,
                    id: "submit-1".to_string(),
                    name: mimir_tools::tool_names::SUBMIT.to_string(),
                    arguments: serde_json::json!({"api_key": "input-secret"}),
                    provider_data: serde_json::json!({"opaque": "provider-secret"}),
                    provider_metadata: ProviderMetadata::default(),
                    invocation: Some(mimir_types::ToolInvocation {
                        id: "submit-1".into(),
                        start: ToolPresentation::new(
                            mimir_tools::ToolDisplayKind::Plan,
                            "Submit implementation plan",
                        ),
                    }),
                },
                PersistedContentBlock::DisplayText {
                    text: "Waiting for review.".to_string(),
                },
            ])),
            SessionDisplayItem::Message(saved_result(
                Message::tool_result_with_details(
                    "submit-1",
                    mimir_tools::tool_names::SUBMIT,
                    ToolResultContent::Text("Plan submitted.".to_string()),
                    false,
                    proposal,
                ),
                ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::Plan,
                    "Submit implementation plan",
                ),
                Vec::new(),
            )),
            SessionDisplayItem::PlanLifecycle(SessionPlanLifecycle {
                artifact: PlanArtifactIdentity::new("plan-1", "ship-feature", "Ship feature"),

                notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                status: PlanLifecycleStatus::ReviewPending,
                source_tool_id: Some("submit-1".to_string()),
            }),
            SessionDisplayItem::SubagentCompletions(vec![completion]),
        ];

        let updates = translate_display_items(Path::new("/repo"), &items);

        assert_eq!(updates.len(), 6);
        assert!(matches!(
            &updates[0],
            SessionUpdate::UserMessageChunk(chunk) if chunk_text(chunk) == "Please ship it."
        ));
        assert!(matches!(
            &updates[1],
            SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "I will prepare the plan."
        ));
        assert!(matches!(
            &updates[3],
            SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "Waiting for review."
        ));
        assert!(matches!(&updates[5], SessionUpdate::Plan(plan) if plan.entries.len() == 1));
        assert!(matches!(&updates[2], SessionUpdate::ToolCall(_)));
        assert!(matches!(&updates[4], SessionUpdate::ToolCallUpdate(_)));
        assert_eq!(
            updates
                .iter()
                .filter(|update| matches!(update, SessionUpdate::AgentMessageChunk(_)))
                .count(),
            2
        );
    }

    #[test]
    fn replayed_mcp_operation_keeps_its_semantic_title() {
        let items = vec![
            SessionDisplayItem::Message(Message::assistant_blocks(vec![
                PersistedContentBlock::ToolCall {
                    raw_arguments: None,
                    id: "mcp-1".to_string(),
                    name: "mcp".to_string(),
                    arguments: serde_json::json!({"server": "docs", "action": "list_tools"}),
                    provider_data: serde_json::Value::Null,
                    provider_metadata: ProviderMetadata::default(),
                    invocation: Some(mimir_types::ToolInvocation {
                        id: "mcp-1".into(),
                        start: ToolPresentation::new(
                            mimir_tools::ToolDisplayKind::Mcp,
                            "MCP docs: list_tools",
                        ),
                    }),
                },
            ])),
            SessionDisplayItem::Message(saved_result(
                Message::tool_result_with_details(
                    "mcp-1",
                    "mcp",
                    ToolResultContent::Text("listed".to_string()),
                    false,
                    serde_json::Value::Null,
                ),
                ToolPresentation::new(mimir_tools::ToolDisplayKind::Mcp, "MCP docs: list_tools"),
                Vec::new(),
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
    fn public_credential_examples_survive_messages_and_tool_completion_live_and_replay() {
        let text =
            "Example only: token=example\nAuthorization: Bearer example\npassword=not-a-credential";
        let messages = projection(vec![Message::user(text), Message::assistant(text)]);
        let replay = Transcript::new(Path::new("/repo"), 0).reconcile(&messages, true);
        assert_eq!(replay.len(), 2);
        for update in replay {
            let chunk = match update {
                SessionUpdate::UserMessageChunk(chunk)
                | SessionUpdate::AgentMessageChunk(chunk) => chunk,
                _ => panic!("public message"),
            };
            assert_eq!(chunk_text(&chunk), text);
        }
        for (name, kind, title) in [
            ("shell", mimir_tools::ToolDisplayKind::Shell, "Run command"),
            (
                "intermediate_answer",
                mimir_tools::ToolDisplayKind::Answer,
                "Answer",
            ),
        ] {
            let presentation = ToolPresentation::new(kind, title);
            let output = format!("{text}\n{}", "public output\n".repeat(30));
            let history = projection(vec![
                recovery_start("host", name, serde_json::json!({}), presentation.clone()),
                saved_result(
                    Message::tool_result_with_details(
                        "host",
                        name,
                        ToolResultContent::Text(output.clone()),
                        false,
                        serde_json::json!({mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY: "PRIVATE_MODEL_RECOVERY"}),
                    ),
                    presentation,
                    vec![mimir_types::DisplayContent::text(&output)],
                ),
            ]);
            let live = Transcript::new(Path::new("/repo"), 0).reconcile(&history, false);
            let replay = Transcript::new(Path::new("/repo"), 0).reconcile(&history, true);
            assert_eq!(live, replay);
            assert_eq!(
                replay.len(),
                2,
                "only the real tool card, no extra chat answer or plan replacement"
            );
            let SessionUpdate::ToolCallUpdate(completed) = &replay[1] else {
                panic!("completion")
            };
            let content = completed.fields.content.as_ref().unwrap();
            assert_eq!(content.len(), 1);
            let agent_client_protocol::schema::v1::ToolCallContent::Content(block) = &content[0]
            else {
                panic!("standard content")
            };
            let ContentBlock::Text(answer) = &block.content else {
                panic!("readable answer")
            };
            assert_eq!(answer.text, output);
            assert!(
                !serde_json::to_string(&replay)
                    .unwrap()
                    .contains("PRIVATE_MODEL_RECOVERY")
            );
        }
    }

    #[test]
    fn replayed_mcp_rich_card_matches_live_terminal_content() {
        let details = serde_json::json!({"mcp_server":"fixture", "mcp_tool":"rich"});
        let display_content = vec![
            mimir_types::DisplayContent::Text {
                text: "ACP_REPLAY_SENTINEL".into(),
            },
            mimir_types::DisplayContent::Image {
                source: ImageSource::base64("image/png", test_png_base64(), None),
            },
        ];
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
                invocation_id: "mcp-rich".into(),
                display_content: display_content.clone(),
                input: input.clone(),
                result: "ACP_REPLAY_SENTINEL\n\n[image: image/png]".to_string(),
                model_result: String::new(),
                is_error: false,
                details: details.clone(),
                output_profile: ToolOutputProfile::default(),
                presentation: ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::Mcp,
                    "Call rich fixture",
                ),
                duration: Duration::ZERO,
            },
            None,
        );
        let items = vec![
            SessionDisplayItem::Message(Message::assistant_blocks(vec![
                PersistedContentBlock::ToolCall {
                    raw_arguments: None,
                    id: "mcp-rich".to_string(),
                    name: "mcp".to_string(),
                    arguments: input,
                    provider_data: serde_json::Value::Null,
                    provider_metadata: ProviderMetadata::default(),
                    invocation: Some(mimir_types::ToolInvocation {
                        id: "mcp-rich".into(),
                        start: ToolPresentation::new(
                            mimir_tools::ToolDisplayKind::Mcp,
                            "Call rich fixture",
                        ),
                    }),
                },
            ])),
            SessionDisplayItem::Message(saved_result(
                Message::tool_result_with_details(
                    "mcp-rich",
                    "mcp",
                    ToolResultContent::Text(
                        "ACP_REPLAY_SENTINEL\n\n[image: image/png]".to_string(),
                    ),
                    false,
                    details,
                ),
                ToolPresentation::new(mimir_tools::ToolDisplayKind::Mcp, "Call rich fixture"),
                display_content,
            )),
        ];

        let updates = translate_display_items(Path::new("/repo"), &items);
        let SessionUpdate::ToolCallUpdate(replayed) = &updates[1] else {
            panic!("expected replayed terminal MCP update");
        };
        assert_eq!(replayed.fields.content, live.fields.content);
        assert_eq!(replayed.fields.status, live.fields.status);
        assert_eq!(replayed.fields.raw_output, live.fields.raw_output);
        let visible = serde_json::to_string(&replayed.fields.content).expect("content serializes");
        assert_eq!(visible.matches("ACP_REPLAY_SENTINEL").count(), 1);
        let raw =
            serde_json::to_string(&replayed.fields.raw_output).expect("raw result serializes");
        assert_eq!(raw.matches("ACP_REPLAY_SENTINEL").count(), 1);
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
                    raw_arguments: None,
                    id: "read-1".to_string(),
                    name: "read_file".to_string(),
                    arguments: serde_json::json!({"token": "tool-input-secret"}),
                    provider_data: serde_json::json!({"id": "tool-provider-secret"}),
                    provider_metadata: metadata.clone(),
                    invocation: Some(mimir_types::ToolInvocation {
                        id: "read-1".into(),
                        start: ToolPresentation::new(
                            mimir_tools::ToolDisplayKind::FileRead,
                            "Read private fixture",
                        ),
                    }),
                },
            ])),
            SessionDisplayItem::Message(saved_result(
                Message::tool_result_with_details(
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
                ),
                ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::FileRead,
                    "Read private fixture",
                ),
                Vec::new(),
            )),
            SessionDisplayItem::Compaction(SessionCompactionDisplay {
                trigger: SessionCompactionTrigger::Automatic,
                checkpoint_id: "automatic-secret-id".to_string(),

                messages: Vec::new(),

                measurement: None,
            }),
            SessionDisplayItem::BranchSummary("visible branch facts".to_string()),
            SessionDisplayItem::Compaction(SessionCompactionDisplay {
                trigger: SessionCompactionTrigger::Manual,
                checkpoint_id: "manual-secret-id".to_string(),

                messages: Vec::new(),

                measurement: None,
            }),
        ];

        let updates = translate_display_items(Path::new("/repo"), &items);
        let serialized = serde_json::to_string(&updates).expect("updates should serialize");

        for private in [
            "provider-metadata-secret",
            "system-compaction-secret",
            "model-context-secret",
            "hidden-reasoning-secret",
            "thinking-signature-secret",
            "redacted-thinking-secret",
            "tool-provider-secret",
            "result-model-secret",
            "automatic-secret-id",
            "manual-secret-id",
        ] {
            assert!(!serialized.contains(private), "{private}");
        }
        assert!(serialized.contains("tool-input-secret"));
        assert!(serialized.contains("result-details-secret"));
        assert!(!serialized.contains("visible branch facts"));
        assert!(serialized.contains("Manual history checkpoint applied"));
        let SessionUpdate::AgentMessageChunk(first) = &updates[0] else {
            panic!("expected bounded assistant text");
        };
        let text = chunk_text(first);
        assert_eq!(text.len(), MAX_REPLAY_TEXT_BYTES);
        let visible = updates
            .iter()
            .filter_map(|update| match update {
                SessionUpdate::AgentMessageChunk(chunk) => Some(chunk_text(chunk)),
                _ => None,
            })
            .collect::<String>();
        assert!(
            visible.starts_with(&oversized),
            "replay must not discard the tail of a public message"
        );
        let started = updates
            .iter()
            .find_map(|update| match update {
                SessionUpdate::ToolCall(tool) => Some(tool),
                _ => None,
            })
            .expect("sanitized tool start");
        assert!(started.raw_input.is_some());
        assert!(
            serde_json::to_string(&started.raw_input)
                .unwrap()
                .contains("tool-input-secret")
        );
    }

    fn projection(messages: Vec<Message>) -> SessionProjectionSnapshot {
        let entries = messages
            .into_iter()
            .enumerate()
            .map(|(index, message)| {
                mimir_memory::SessionEntry::new_message(
                    format!("entry-{index}"),
                    index.checked_sub(1).map(|parent| format!("entry-{parent}")),
                    String::new(),
                    message,
                )
            })
            .collect();
        let transcript = mimir_memory::SessionTranscript {
            entries,
            ..Default::default()
        };
        SessionProjectionSnapshot::from_transcript(
            "session",
            0,
            &transcript,
            &mimir_memory::SessionLeafTarget::Default,
        )
        .unwrap()
    }

    #[test]
    fn multipart_message_ids_are_durable_and_not_transient_notice_ids() {
        let long = "é".repeat(MAX_REPLAY_TEXT_BYTES);
        let history = projection(vec![
            Message::user("prompt"),
            Message::assistant_blocks(vec![
                PersistedContentBlock::Text {
                    text: long.clone(),
                    provider_metadata: ProviderMetadata::default(),
                },
                PersistedContentBlock::DisplayText {
                    text: "tail".into(),
                },
            ]),
            Message::assistant("tail"),
        ]);
        let live = Transcript::new(Path::new("/repo"), 0).reconcile(&history, false);
        let replay = Transcript::new(Path::new("/repo"), 0).reconcile(&history, true);
        assert_eq!(&replay[1..], live.as_slice());
        let ids = live
            .iter()
            .map(|update| {
                let SessionUpdate::AgentMessageChunk(chunk) = update else {
                    panic!("message")
                };
                chunk.message_id.as_ref().unwrap().to_string()
            })
            .collect::<Vec<_>>();
        assert_eq!(ids, ["entry-1", "entry-1", "entry-1", "entry-2"]);
        let SessionUpdate::UserMessageChunk(user) = &replay[0] else {
            panic!("user")
        };
        assert_eq!(user.message_id.as_ref().unwrap().to_string(), "entry-0");
        let mut notices = Vec::new();
        push_agent_text(&mut notices, &long);
        push_agent_text(&mut notices, "tail");
        let notice_ids = notices
            .iter()
            .map(|update| {
                let SessionUpdate::AgentMessageChunk(chunk) = update else {
                    panic!("notice")
                };
                chunk.message_id.as_ref().unwrap().to_string()
            })
            .collect::<Vec<_>>();
        assert_eq!(notice_ids[0], notice_ids[1]);
        assert_eq!(notice_ids[1], notice_ids[2]);
        assert_ne!(notice_ids[2], notice_ids[3]);
        assert!(
            notice_ids
                .iter()
                .all(|id| id.starts_with("notice:") && !ids.contains(id))
        );
    }

    #[test]
    fn reconciliation_uses_journal_identity_not_equal_answer_text() {
        let mut transcript = Transcript::new(Path::new("/repo"), 100);
        let first = projection(vec![
            Message::user("first"),
            Message::assistant("same answer"),
        ]);
        let initial = transcript.reconcile(&first, true);
        assert_eq!(initial.len(), 2);
        assert!(transcript.reconcile(&first, false).is_empty());
        let next = projection(vec![
            Message::user("first"),
            Message::assistant("same answer"),
            Message::user("second"),
            Message::assistant("same answer"),
        ]);
        let live = transcript.reconcile(&next, false);
        assert_eq!(
            live.len(),
            1,
            "same text in a new committed message is a new answer; user prompt must not echo"
        );
        assert!(
            matches!(&live[0], SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "same answer")
        );
        assert!(transcript.reconcile(&next, false).is_empty());
        let SessionUpdate::AgentMessageChunk(first) = &initial[1] else {
            panic!("first answer")
        };
        let SessionUpdate::AgentMessageChunk(second) = &live[0] else {
            panic!("second answer")
        };
        assert_eq!(first.message_id.as_ref().unwrap().to_string(), "entry-1");
        assert_eq!(second.message_id.as_ref().unwrap().to_string(), "entry-3");
    }

    #[test]
    fn replay_seeds_the_same_reducer_used_for_live_invocations() {
        let start =
            ToolPresentation::new(mimir_tools::ToolDisplayKind::Web, "Plugin-owned research");
        let history = projection(vec![Message::assistant_blocks(vec![
            PersistedContentBlock::ToolCall {
                raw_arguments: None,
                id: "reused-provider-id".into(),
                name: "read_file".into(),
                arguments: serde_json::json!({}),
                provider_data: serde_json::Value::Null,
                provider_metadata: ProviderMetadata::default(),
                invocation: Some(mimir_types::ToolInvocation {
                    id: "durable-first".into(),
                    start: start.clone(),
                }),
            },
        ])]);
        let mut transcript = Transcript::new(Path::new("/repo"), 100);
        let replay = transcript.reconcile(&history, true);
        assert!(
            matches!(&replay[0], SessionUpdate::ToolCall(tool) if tool.tool_call_id.to_string() == "durable-first" && tool.title == "Plugin-owned research")
        );
        let live = transcript
            .activity
            .translate(&mimir_agent::SessionEvent::Tool(
                mimir_agent::ToolEvent::Started {
                    id: "reused-provider-id".into(),
                    invocation_id: "durable-second".into(),
                    name: "read_file".into(),
                    input: serde_json::json!({}),
                    presentation: start,
                },
            ));
        assert!(
            matches!(&live[0], SessionUpdate::ToolCall(tool) if tool.tool_call_id.to_string() == "durable-second")
        );
        assert!(transcript.reconcile(&history, false).is_empty());
    }

    #[test]
    fn a_committed_boundary_does_not_publish_a_future_answer() {
        let history = projection(vec![
            Message::assistant("first"),
            Message::assistant("second"),
        ]);
        let mut transcript = Transcript::new(Path::new("/repo"), 100);
        let first = transcript.reconcile_through(&history, "entry-0");
        assert_eq!(first.len(), 1);
        assert!(
            matches!(&first[0], SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "first")
        );
        assert!(transcript.reconcile_through(&history, "entry-0").is_empty());
        let second = transcript.reconcile_through(&history, "entry-1");
        assert_eq!(second.len(), 1);
        assert!(
            matches!(&second[0], SessionUpdate::AgentMessageChunk(chunk) if chunk_text(chunk) == "second")
        );
        assert!(transcript.reconcile(&history, false).is_empty());
    }

    #[test]
    fn recovered_admission_keeps_progress_and_terminal_correlation() {
        let presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Shell, "Run checks");
        let start = mimir_types::ToolInvocationStart {
            tool_call_id: "provider".into(),
            tool_name: "shell".into(),
            input: serde_json::json!({}),
            invocation: mimir_types::ToolInvocation {
                id: "host".into(),
                start: presentation.clone(),
            },
        }
        .message();
        let mut result = saved_result(
            Message::tool_result("host", "shell", "saved output", false),
            presentation,
            vec![],
        );
        let Message::ToolResult(saved) = &mut result else {
            unreachable!()
        };
        saved.tool_call_id = "provider".into();
        let pending = projection(vec![start.clone()]);
        let history = projection(vec![start, result]);
        let mut transcript = Transcript::new(Path::new("/repo"), 100);
        let starts = transcript.recover(&pending, &[]);
        assert_eq!(starts.len(), 1);
        let progress = transcript
            .activity
            .translate(&mimir_agent::SessionEvent::Tool(
                mimir_agent::ToolEvent::Progress {
                    id: "provider".into(),
                    text: "Running tests".into(),
                },
            ));
        assert_eq!(
            progress.len(),
            1,
            "evicting Started must not freeze a recovered card"
        );
        let recovered = transcript.recover(
            &history,
            &[super::super::terminal::TerminalBinding {
                invocation_id: "host".into(),
                terminal_id: "terminal".into(),
            }],
        );
        assert_eq!(recovered.len(), 2);
        let finished = &recovered[1..];
        assert_eq!(finished.len(), 1);
        let SessionUpdate::ToolCallUpdate(update) = &finished[0] else {
            panic!("final update")
        };
        assert_eq!(
            update.fields.status,
            Some(agent_client_protocol::schema::v1::ToolCallStatus::Completed)
        );
        assert!(matches!(
            &update.fields.content.as_ref().unwrap()[0],
            agent_client_protocol::schema::v1::ToolCallContent::Terminal(_)
        ));
        assert!(transcript.reconcile(&history, false).is_empty());
    }

    #[test]
    fn recovery_associates_launch_result_before_control_admission() {
        let presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Agent, "Explore");
        let mut running = mimir_types::SubagentRunPresentation::new(
            "child",
            "explore",
            "Trace callers",
            SubagentRunStatus::Running,
        );
        running.background = true;
        let mut completed = running.clone();
        completed.status = SubagentRunStatus::Completed;
        let history = projection(vec![
            recovery_start(
                "launch",
                "agent",
                serde_json::json!({"operation":{"kind":"launch","agent":"explore"},"run_in_background":true}),
                presentation.clone(),
            ),
            saved_result(
                Message::tool_result("launch", "agent", "started", false),
                presentation.clone().with_subagent(running),
                vec![],
            ),
            recovery_start(
                "control",
                "get_subagent_result",
                serde_json::json!({"agent_id":"child","wait":true}),
                presentation.clone(),
            ),
            saved_result(
                Message::tool_result("control", "get_subagent_result", "done", false),
                presentation.with_subagent(completed),
                vec![],
            ),
        ]);
        let mut transcript = Transcript::new(Path::new("/repo"), 100);
        let updates = transcript.recover(&history, &[]);
        assert_eq!(
            updates.len(),
            3,
            "one launch create, running update, completion"
        );
        assert!(
            matches!(&updates[0], SessionUpdate::ToolCall(tool) if tool.tool_call_id.to_string() == "launch")
        );
        assert!(
            matches!(&updates[1], SessionUpdate::ToolCallUpdate(update) if update.tool_call_id.to_string() == "launch")
        );
        assert!(
            matches!(&updates[2], SessionUpdate::ToolCallUpdate(update) if update.tool_call_id.to_string() == "launch" && update.fields.status == Some(agent_client_protocol::schema::v1::ToolCallStatus::Completed))
        );
        assert!(transcript.recover(&history, &[]).is_empty());
    }

    #[test]
    fn recovery_terminal_uses_host_identity_when_provider_id_is_reused() {
        let presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Shell, "Run checks");
        let history = projection(vec![
            recovery_start("old", "shell", serde_json::json!({}), presentation.clone()),
            saved_result(
                Message::tool_result("old", "shell", "old output", false),
                presentation.clone(),
                vec![],
            ),
            recovery_start("new", "shell", serde_json::json!({}), presentation.clone()),
            saved_result(
                Message::tool_result("new", "shell", "new output", false),
                presentation,
                vec![],
            ),
        ]);
        let bindings = [super::super::terminal::TerminalBinding {
            invocation_id: "new".into(),
            terminal_id: "current-terminal".into(),
        }];
        let mut transcript = Transcript::new(Path::new("/repo"), 100);
        let updates = transcript.recover(&history, &bindings);
        assert_eq!(updates.len(), 5);
        assert!(
            matches!(&updates[0], SessionUpdate::ToolCall(tool) if tool.tool_call_id.to_string() == "old")
        );
        assert!(
            matches!(&updates[2], SessionUpdate::ToolCall(tool) if tool.tool_call_id.to_string() == "new")
        );
        for (index, update) in updates.iter().enumerate() {
            if let SessionUpdate::ToolCallUpdate(update) = update {
                let has_terminal = update.fields.content.as_ref().is_some_and(|content| {
                    content.iter().any(|item| {
                        matches!(
                            item,
                            agent_client_protocol::schema::v1::ToolCallContent::Terminal(_)
                        )
                    })
                });
                assert_eq!(has_terminal, index == 3 || index == 4);
                if has_terminal {
                    assert_eq!(update.tool_call_id.to_string(), "new");
                }
            }
        }
        assert!(transcript.recover(&history, &bindings).is_empty());
        let replay = Transcript::new(Path::new("/repo"), 100).reconcile(&history, true);
        assert!(
            !serde_json::to_string(&replay)
                .unwrap()
                .contains("current-terminal")
        );
    }

    fn recovery_start(
        id: &str,
        name: &str,
        input: serde_json::Value,
        presentation: ToolPresentation,
    ) -> Message {
        mimir_types::ToolInvocationStart {
            tool_call_id: "reused-provider".into(),
            tool_name: name.into(),
            input,
            invocation: mimir_types::ToolInvocation {
                id: id.into(),
                start: presentation,
            },
        }
        .message()
    }

    fn saved_result(
        mut message: Message,
        presentation: ToolPresentation,
        display_content: Vec<mimir_types::DisplayContent>,
    ) -> Message {
        let Message::ToolResult(result) = &mut message else {
            panic!("tool result fixture");
        };
        result.invocation_id = Some(result.tool_call_id.clone());
        result.presentation = Some(presentation);
        result.display_content = display_content;
        message
    }

    fn chunk_text(chunk: &ContentChunk) -> &str {
        let ContentBlock::Text(text) = &chunk.content else {
            panic!("expected text chunk");
        };
        &text.text
    }
}
