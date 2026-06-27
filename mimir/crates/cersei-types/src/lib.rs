//! cersei-types: provider-agnostic message, error, and stream types.
//!
//! The transcript message model uses role-specific enum variants so tool
//! results cannot be constructed without their required linkage fields.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use std::time::Duration;

pub mod mode;
pub mod text;

#[doc(inline)]
pub use mode::{
    BuildSubmode, ModeFamily, ModeSelection, ModeSelectionOrigin, SessionMode, TurnMode,
};

// ─── Plan proposals ─────────────────────────────────────────────────────────

/// A structured implementation plan proposed by an agent.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanProposal {
    pub name: String,
    pub tabs: Vec<PlanTab>,
    pub delivery_steps: Vec<PlanDeliveryStage>,
}

/// A user-facing tab in a submitted plan proposal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanTab {
    pub title: String,
    pub body: String,
}

/// A meaningful implementation stage in a submitted plan proposal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanDeliveryStage {
    pub title: String,
    pub body: String,
}

impl PlanProposal {
    /// Return a plan with display-oriented entry prefixes removed from titles.
    #[must_use]
    pub fn normalized(mut self) -> Self {
        self.name = self.name.trim().to_string();
        for tab in &mut self.tabs {
            tab.title = normalize_plan_entry_title(&tab.title);
            tab.body = tab.body.trim().to_string();
        }
        for stage in &mut self.delivery_steps {
            stage.title = normalize_plan_entry_title(&stage.title);
            stage.body = stage.body.trim().to_string();
        }
        self
    }

    /// Whether this proposal is complete enough to present for review.
    #[must_use]
    pub fn is_reviewable(&self) -> bool {
        has_alphanumeric_content(&self.name)
            && !self.tabs.is_empty()
            && !self.delivery_steps.is_empty()
            && self.tabs.iter().all(|tab| {
                has_alphanumeric_content(&tab.title) && has_alphanumeric_content(&tab.body)
            })
            && self.delivery_steps.iter().all(|stage| {
                has_alphanumeric_content(&stage.title) && has_alphanumeric_content(&stage.body)
            })
    }
}

fn normalize_plan_entry_title(title: &str) -> String {
    let mut title = title.trim();
    while let Some(stripped) = strip_plan_entry_prefix(title) {
        title = stripped;
    }
    title.trim().to_string()
}

fn strip_plan_entry_prefix(input: &str) -> Option<&str> {
    let input = input.trim_start();
    strip_marker_prefix(input)
        .or_else(|| strip_checkbox_prefix(input))
        .or_else(|| strip_parenthesized_label_prefix(input))
        .or_else(|| strip_ordered_label_prefix(input))
}

fn strip_marker_prefix(input: &str) -> Option<&str> {
    let marker = input.chars().next()?;
    if !matches!(marker, '-' | '*' | '+') {
        return None;
    }

    let rest = &input[marker.len_utf8()..];
    rest.chars()
        .next()
        .filter(char::is_ascii_whitespace)
        .map(|_| rest.trim_start())
}

fn strip_checkbox_prefix(input: &str) -> Option<&str> {
    let bytes = input.as_bytes();
    if bytes.len() < 3
        || bytes[0] != b'['
        || bytes[2] != b']'
        || !matches!(bytes[1], b' ' | b'x' | b'X')
    {
        return None;
    }
    Some(input[3..].trim_start())
}

fn strip_parenthesized_label_prefix(input: &str) -> Option<&str> {
    let rest = input.strip_prefix('(')?;
    let close = rest.find(')')?;
    let label = &rest[..close];
    if !is_entry_label(label) {
        return None;
    }

    let after_label = &rest[close + 1..];
    after_label
        .chars()
        .next()
        .filter(char::is_ascii_whitespace)
        .map(|_| after_label.trim_start())
}

fn strip_ordered_label_prefix(input: &str) -> Option<&str> {
    for (index, ch) in input.char_indices() {
        if ch == '.' || ch == ')' {
            let label = &input[..index];
            let after_label = &input[index + ch.len_utf8()..];
            return (is_entry_label(label)
                && after_label
                    .chars()
                    .next()
                    .is_some_and(|next| next.is_ascii_whitespace()))
            .then(|| after_label.trim_start());
        }
        if !ch.is_ascii_alphanumeric() {
            return None;
        }
    }
    None
}

fn is_entry_label(label: &str) -> bool {
    !label.is_empty()
        && (label.chars().all(|ch| ch.is_ascii_digit())
            || (label.len() == 1 && label.chars().all(|ch| ch.is_ascii_alphabetic())))
}

fn has_alphanumeric_content(value: &str) -> bool {
    value.chars().any(char::is_alphanumeric)
}

// ─── Roles ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "camelCase")]
pub enum Role {
    User,
    Assistant,
    System,
    ToolResult,
}

// ─── Content blocks ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum ContentBlock {
    Text {
        text: String,
    },
    ModelContext {
        text: String,
    },
    Image {
        source: ImageSource,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
        provider_data: Value,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    Document {
        source: DocumentSource,
        title: Option<String>,
        context: Option<String>,
        citations: Option<CitationsConfig>,
    },
    /// Lossless escape hatch for provider-specific block types.
    Unknown {
        block_type: String,
        data: Map<String, Value>,
    },
}

impl Serialize for ContentBlock {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = Map::new();
        match self {
            Self::Text { text } => {
                map.insert("type".into(), Value::String("text".into()));
                map.insert("text".into(), Value::String(text.clone()));
            }
            Self::ModelContext { text } => {
                map.insert("type".into(), Value::String("modelContext".into()));
                map.insert("text".into(), Value::String(text.clone()));
            }
            Self::Image { source } => {
                map.insert("type".into(), Value::String("image".into()));
                map.insert(
                    "source".into(),
                    serde_json::to_value(source).map_err(serde::ser::Error::custom)?,
                );
            }
            Self::ToolCall {
                id,
                name,
                arguments,
                provider_data,
            } => {
                map.insert("type".into(), Value::String("toolCall".into()));
                map.insert("id".into(), Value::String(id.clone()));
                map.insert("name".into(), Value::String(name.clone()));
                map.insert("arguments".into(), arguments.clone());
                if !provider_data.is_null() {
                    map.insert("providerData".into(), provider_data.clone());
                }
            }
            Self::Thinking {
                thinking,
                signature,
            } => {
                map.insert("type".into(), Value::String("thinking".into()));
                map.insert("thinking".into(), Value::String(thinking.clone()));
                if !signature.is_empty() {
                    map.insert("signature".into(), Value::String(signature.clone()));
                }
            }
            Self::RedactedThinking { data } => {
                map.insert("type".into(), Value::String("redactedThinking".into()));
                map.insert("data".into(), Value::String(data.clone()));
            }
            Self::Document {
                source,
                title,
                context,
                citations,
            } => {
                map.insert("type".into(), Value::String("document".into()));
                map.insert(
                    "source".into(),
                    serde_json::to_value(source).map_err(serde::ser::Error::custom)?,
                );
                if let Some(title) = title {
                    map.insert("title".into(), Value::String(title.clone()));
                }
                if let Some(context) = context {
                    map.insert("context".into(), Value::String(context.clone()));
                }
                if let Some(citations) = citations {
                    map.insert(
                        "citations".into(),
                        serde_json::to_value(citations).map_err(serde::ser::Error::custom)?,
                    );
                }
            }
            Self::Unknown { block_type, data } => {
                map.clone_from(data);
                map.insert("type".into(), Value::String(block_type.clone()));
            }
        }
        Value::Object(map).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut map = Map::<String, Value>::deserialize(deserializer)?;
        let block_type = map
            .remove("type")
            .and_then(|value| value.as_str().map(ToString::to_string))
            .unwrap_or_default();

        match block_type.as_str() {
            "text" => Ok(Self::Text {
                text: take_string(&mut map, "text")?,
            }),
            "modelContext" => Ok(Self::ModelContext {
                text: take_string(&mut map, "text")?,
            }),
            "image" => Ok(Self::Image {
                source: take_value(&mut map, "source")?,
            }),
            "toolCall" => Ok(Self::ToolCall {
                id: take_string(&mut map, "id")?,
                name: take_string(&mut map, "name")?,
                arguments: map.remove("arguments").unwrap_or(Value::Null),
                provider_data: map.remove("providerData").unwrap_or(Value::Null),
            }),
            "thinking" => Ok(Self::Thinking {
                thinking: take_string(&mut map, "thinking")?,
                signature: map
                    .remove("signature")
                    .and_then(|value| value.as_str().map(ToString::to_string))
                    .unwrap_or_default(),
            }),
            "redactedThinking" => Ok(Self::RedactedThinking {
                data: take_string(&mut map, "data")?,
            }),
            "document" => Ok(Self::Document {
                source: take_value(&mut map, "source")?,
                title: optional_string(&mut map, "title"),
                context: optional_string(&mut map, "context"),
                citations: map
                    .remove("citations")
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(serde::de::Error::custom)?,
            }),
            other => Ok(Self::Unknown {
                block_type: other.to_string(),
                data: map,
            }),
        }
    }
}

fn take_string<E>(map: &mut Map<String, Value>, key: &str) -> std::result::Result<String, E>
where
    E: serde::de::Error,
{
    map.remove(key)
        .and_then(|value| value.as_str().map(ToString::to_string))
        .ok_or_else(|| E::custom(format!("missing field `{key}`")))
}

fn optional_string(map: &mut Map<String, Value>, key: &str) -> Option<String> {
    map.remove(key)
        .and_then(|value| value.as_str().map(ToString::to_string))
}

fn take_value<T, E>(map: &mut Map<String, Value>, key: &str) -> std::result::Result<T, E>
where
    T: for<'de> Deserialize<'de>,
    E: serde::de::Error,
{
    map.remove(key)
        .map(serde_json::from_value)
        .transpose()
        .map_err(E::custom)?
        .ok_or_else(|| E::custom(format!("missing field `{key}`")))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ToolResultContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

/// Details key for guidance that is sent to models only.
pub const TOOL_RESULT_MODEL_GUIDANCE_KEY: &str = "model_guidance";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageSource {
    #[serde(rename = "type")]
    pub source_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DocumentSource {
    #[serde(rename = "type")]
    pub source_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CitationsConfig {
    pub enabled: bool,
}

// ─── Messages ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "role", rename_all = "camelCase")]
pub enum Message {
    User(UserMessage),
    Assistant(AssistantMessage),
    System(SystemMessage),
    ToolResult(ToolResultMessage),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserMessage {
    pub content: MessageContent,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssistantMessage {
    pub content: MessageContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(rename = "stopReason", skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    #[serde(
        default,
        rename = "providerData",
        skip_serializing_if = "Value::is_null"
    )]
    pub provider_data: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SystemMessage {
    pub content: MessageContent,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolResultMessage {
    #[serde(rename = "toolCallId")]
    pub tool_call_id: String,
    #[serde(rename = "toolName")]
    pub tool_name: String,
    pub content: ToolResultContent,
    #[serde(rename = "isError")]
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub details: Value,
}

impl ToolResultMessage {
    /// Collects the visible text content of this tool result.
    #[must_use]
    pub fn display_content_text(&self) -> String {
        tool_result_content_text(&self.content)
    }

    /// Collects text content plus model-only guidance.
    #[must_use]
    pub fn model_content_text(&self) -> String {
        append_model_guidance(self.display_content_text(), &self.details)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MessageMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    /// Provider-specific metadata (cache tokens, provider message IDs, etc.).
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub provider_data: Value,
}

impl Message {
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::User(UserMessage {
            content: MessageContent::Text(content.into()),
        })
    }

    #[must_use]
    pub fn user_blocks(blocks: Vec<ContentBlock>) -> Self {
        Self::User(UserMessage {
            content: MessageContent::Blocks(blocks),
        })
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::Assistant(AssistantMessage {
            content: MessageContent::Text(content.into()),
            model: None,
            usage: None,
            stop_reason: None,
            provider_data: Value::Null,
        })
    }

    #[must_use]
    pub fn assistant_blocks(blocks: Vec<ContentBlock>) -> Self {
        Self::Assistant(AssistantMessage {
            content: MessageContent::Blocks(blocks),
            model: None,
            usage: None,
            stop_reason: None,
            provider_data: Value::Null,
        })
    }

    #[must_use]
    pub fn assistant_with_metadata(content: MessageContent, metadata: MessageMetadata) -> Self {
        Self::Assistant(AssistantMessage {
            content,
            model: metadata.model,
            usage: metadata.usage,
            stop_reason: metadata.stop_reason,
            provider_data: metadata.provider_data,
        })
    }

    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::System(SystemMessage {
            content: MessageContent::Text(content.into()),
        })
    }

    #[must_use]
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
        is_error: bool,
    ) -> Self {
        Self::ToolResult(ToolResultMessage {
            tool_call_id: tool_call_id.into(),
            tool_name: tool_name.into(),
            content: ToolResultContent::Text(content.into()),
            is_error,
            details: Value::Null,
        })
    }

    #[must_use]
    pub fn tool_result_with_details(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: ToolResultContent,
        is_error: bool,
        details: Value,
    ) -> Self {
        Self::ToolResult(ToolResultMessage {
            tool_call_id: tool_call_id.into(),
            tool_name: tool_name.into(),
            content,
            is_error,
            details,
        })
    }

    #[must_use]
    pub const fn role(&self) -> Role {
        match self {
            Self::User(_) => Role::User,
            Self::Assistant(_) => Role::Assistant,
            Self::System(_) => Role::System,
            Self::ToolResult(_) => Role::ToolResult,
        }
    }

    #[must_use]
    pub const fn content(&self) -> Option<&MessageContent> {
        match self {
            Self::User(message) => Some(&message.content),
            Self::Assistant(message) => Some(&message.content),
            Self::System(message) => Some(&message.content),
            Self::ToolResult(_) => None,
        }
    }

    pub fn content_mut(&mut self) -> Option<&mut MessageContent> {
        match self {
            Self::User(message) => Some(&mut message.content),
            Self::Assistant(message) => Some(&mut message.content),
            Self::System(message) => Some(&mut message.content),
            Self::ToolResult(_) => None,
        }
    }

    #[must_use]
    pub fn metadata(&self) -> Option<MessageMetadata> {
        match self {
            Self::Assistant(message) => Some(MessageMetadata {
                model: message.model.clone(),
                usage: message.usage.clone(),
                stop_reason: message.stop_reason.clone(),
                provider_data: message.provider_data.clone(),
            }),
            _ => None,
        }
    }

    /// Extract the first text content from this message.
    #[must_use]
    pub fn get_text(&self) -> Option<&str> {
        match self {
            Self::ToolResult(message) => match &message.content {
                ToolResultContent::Text(text) => Some(text.as_str()),
                ToolResultContent::Blocks(blocks) => blocks.iter().find_map(text_block),
            },
            _ => match self.content()? {
                MessageContent::Text(text) => Some(text.as_str()),
                MessageContent::Blocks(blocks) => blocks.iter().find_map(text_block),
            },
        }
    }

    /// Collect visible transcript text into one concatenated string.
    #[must_use]
    pub fn display_text(&self) -> String {
        match self {
            Self::ToolResult(message) => message.display_content_text(),
            _ => match self.content() {
                Some(MessageContent::Text(text)) => text.clone(),
                Some(MessageContent::Blocks(blocks)) => blocks
                    .iter()
                    .filter_map(display_text_block)
                    .collect::<Vec<_>>()
                    .join(""),
                None => String::new(),
            },
        }
    }

    /// Collect text sent to the model into one concatenated string.
    #[must_use]
    pub fn model_text(&self) -> String {
        match self {
            Self::ToolResult(message) => message.model_content_text(),
            _ => match self.content() {
                Some(MessageContent::Text(text)) => text.clone(),
                Some(MessageContent::Blocks(blocks)) => blocks
                    .iter()
                    .filter_map(model_text_block)
                    .collect::<Vec<_>>()
                    .join(""),
                None => String::new(),
            },
        }
    }

    #[must_use]
    pub fn get_tool_call_blocks(&self) -> Vec<&ContentBlock> {
        match self.content() {
            Some(MessageContent::Blocks(blocks)) => blocks
                .iter()
                .filter(|block| matches!(block, ContentBlock::ToolCall { .. }))
                .collect(),
            _ => Vec::new(),
        }
    }

    #[must_use]
    pub fn has_tool_call(&self) -> bool {
        !self.get_tool_call_blocks().is_empty()
    }

    #[must_use]
    pub fn content_blocks(&self) -> Vec<ContentBlock> {
        match self.content() {
            Some(MessageContent::Text(text)) => vec![ContentBlock::Text { text: text.clone() }],
            Some(MessageContent::Blocks(blocks)) => blocks.clone(),
            None => Vec::new(),
        }
    }

    #[must_use]
    pub const fn as_tool_result(&self) -> Option<&ToolResultMessage> {
        match self {
            Self::ToolResult(message) => Some(message),
            _ => None,
        }
    }
}

fn text_block(block: &ContentBlock) -> Option<&str> {
    display_text_block(block)
}

fn display_text_block(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::Text { text } => Some(text.as_str()),
        _ => None,
    }
}

fn model_text_block(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::Text { text } | ContentBlock::ModelContext { text } => Some(text.as_str()),
        _ => None,
    }
}

fn tool_result_content_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(text_block)
            .collect::<Vec<_>>()
            .join(""),
    }
}

fn append_model_guidance(mut content: String, details: &Value) -> String {
    let Some(guidance) = details
        .get(TOOL_RESULT_MODEL_GUIDANCE_KEY)
        .and_then(Value::as_str)
        .filter(|guidance| !guidance.trim().is_empty())
    else {
        return content;
    };

    if !content.trim().is_empty() {
        content.push_str("\n\n");
    }
    content.push_str(guidance);
    content
}

// ─── Usage / Cost ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Provider-specific usage data (e.g. cache creation input tokens).
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub provider_usage: Value,
}

impl Usage {
    #[must_use]
    pub fn total(&self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens + self.output_tokens
        }
    }

    #[must_use]
    pub fn cache_read_tokens(&self) -> u64 {
        provider_usage_u64(&self.provider_usage, "cache_read_tokens")
    }

    #[must_use]
    pub fn cache_write_tokens(&self) -> u64 {
        provider_usage_u64(&self.provider_usage, "cache_write_tokens")
    }

    #[must_use]
    pub fn cache_prompt_tokens(&self) -> u64 {
        let prompt_tokens = provider_usage_u64(&self.provider_usage, "cache_prompt_tokens");
        if prompt_tokens > 0 {
            prompt_tokens
        } else {
            self.input_tokens
                .saturating_add(self.cache_read_tokens())
                .saturating_add(self.cache_write_tokens())
        }
    }

    #[must_use]
    pub fn cache_hit_rate_percent_rounded(&self) -> Option<u64> {
        let read_tokens = self.cache_read_tokens();
        let prompt_tokens = self.cache_prompt_tokens();
        if read_tokens == 0 || prompt_tokens == 0 {
            return None;
        }
        Some(
            read_tokens
                .saturating_mul(100)
                .saturating_add(prompt_tokens / 2)
                / prompt_tokens,
        )
    }

    #[must_use]
    pub fn cache_activity_tokens(&self) -> u64 {
        self.cache_read_tokens()
            .saturating_add(self.cache_write_tokens())
    }

    pub fn merge(&mut self, other: &Usage) {
        let cache_read_tokens = self
            .cache_read_tokens()
            .saturating_add(other.cache_read_tokens());
        let cache_write_tokens = self
            .cache_write_tokens()
            .saturating_add(other.cache_write_tokens());
        let cache_prompt_tokens = normalized_cache_prompt_tokens(self)
            .saturating_add(normalized_cache_prompt_tokens(other));
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        self.total_tokens = self.input_tokens + self.output_tokens;
        if let (Some(a), Some(b)) = (self.cost_usd, other.cost_usd) {
            self.cost_usd = Some(a + b);
        } else if other.cost_usd.is_some() {
            self.cost_usd = other.cost_usd;
        }
        self.provider_usage = merged_provider_usage(
            &self.provider_usage,
            &other.provider_usage,
            cache_read_tokens,
            cache_write_tokens,
            cache_prompt_tokens,
        );
    }
}

fn provider_usage_u64(value: &Value, key: &str) -> u64 {
    value.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn normalized_cache_prompt_tokens(usage: &Usage) -> u64 {
    let prompt_tokens = provider_usage_u64(&usage.provider_usage, "cache_prompt_tokens");
    if prompt_tokens > 0 {
        return prompt_tokens;
    }
    if usage.cache_activity_tokens() == 0 {
        return 0;
    }
    usage
        .input_tokens
        .saturating_add(usage.cache_read_tokens())
        .saturating_add(usage.cache_write_tokens())
}

fn merged_provider_usage(
    current: &Value,
    incoming: &Value,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
    cache_prompt_tokens: u64,
) -> Value {
    if current.is_null()
        && incoming.is_null()
        && cache_read_tokens == 0
        && cache_write_tokens == 0
        && cache_prompt_tokens == 0
    {
        return Value::Null;
    }

    let mut map = current.as_object().cloned().unwrap_or_default();
    if !incoming.is_null() {
        map.insert("last_provider_usage".to_string(), incoming.clone());
    }
    if cache_read_tokens > 0 {
        map.insert(
            "cache_read_tokens".to_string(),
            Value::Number(cache_read_tokens.into()),
        );
    }
    if cache_write_tokens > 0 {
        map.insert(
            "cache_write_tokens".to_string(),
            Value::Number(cache_write_tokens.into()),
        );
    }
    if cache_prompt_tokens > 0 {
        map.insert(
            "cache_prompt_tokens".to_string(),
            Value::Number(cache_prompt_tokens.into()),
        );
    }
    Value::Object(map)
}

// ─── Stop reasons ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    ToolUse,
    StopSequence,
    ContentFilter,
}

// ─── Tool definition (sent to providers) ─────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

// ─── Stream events ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    MessageStart {
        id: String,
        model: String,
    },
    ContentBlockStart {
        index: usize,
        block_type: String,
        /// For tool call blocks: the tool call ID.
        id: Option<String>,
        /// For tool call blocks: the tool name.
        name: Option<String>,
        /// Provider-specific metadata for this content block.
        provider_data: Value,
    },
    TextDelta {
        index: usize,
        text: String,
    },
    InputJsonDelta {
        index: usize,
        partial_json: String,
    },
    ThinkingDelta {
        index: usize,
        thinking: String,
    },
    ThinkingSignatureDelta {
        index: usize,
        signature: String,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        stop_reason: Option<StopReason>,
        usage: Option<Usage>,
    },
    MessageStop,
    Error {
        message: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },
    Ping,
}

// ─── Errors ──────────────────────────────────────────────────────────────────

/// Token counts by request category.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextTokenBreakdown {
    pub total_tokens: u64,
    pub system_prompt_tokens: u64,
    pub tool_definitions_tokens: u64,
    pub conversation_history_tokens: u64,
    pub tool_results_tokens: u64,
    pub attachments_tokens: u64,
}

impl std::fmt::Display for ContextTokenBreakdown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "system={}, tools={}, conversation={}, tool_results={}, attachments={}",
            self.system_prompt_tokens,
            self.tool_definitions_tokens,
            self.conversation_history_tokens,
            self.tool_results_tokens,
            self.attachments_tokens
        )
    }
}

/// Identifies whether compaction solved request pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextCompactionStatus {
    Succeeded,
    Ineffective,
    Failed,
}

impl ContextCompactionStatus {
    /// Returns the stable serialized status name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Succeeded => "succeeded",
            Self::Ineffective => "ineffective",
            Self::Failed => "failed",
        }
    }
}

/// Explains why context compaction did not fully solve pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextCompactionReason {
    StaticOverheadExceedsContextWindow,
    NothingNew,
    ActiveTurnOnly,
    NoSafeCompletedHistory,
    NoTokenSavings,
    SummaryModelFailed,
}

impl ContextCompactionReason {
    /// Returns the stable serialized reason name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StaticOverheadExceedsContextWindow => "static_overhead_exceeds_context_window",
            Self::NothingNew => "nothing_new",
            Self::ActiveTurnOnly => "active_turn_only",
            Self::NoSafeCompletedHistory => "no_safe_completed_history",
            Self::NoTokenSavings => "no_token_savings",
            Self::SummaryModelFailed => "summary_model_failed",
        }
    }
}

/// Identifies how context was compacted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextCompactionStrategy {
    LlmSummary,
}

impl ContextCompactionStrategy {
    /// Returns the stable serialized strategy name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LlmSummary => "llm_summary",
        }
    }
}

#[derive(thiserror::Error, Debug)]
pub enum CerseiError {
    #[error("Provider error: {0}")]
    Provider(String),

    #[error("Provider error {status}: {message}")]
    ProviderStatus { status: u16, message: String },

    #[error("Provider stream error: {message}")]
    ProviderStream {
        message: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    #[error("Authentication error: {0}")]
    Auth(String),

    #[error("Tool error: {0}")]
    Tool(String),

    #[error("Permission denied: {0}")]
    Permission(String),

    #[error("Rate limit exceeded")]
    RateLimit { retry_after: Option<Duration> },

    #[error("Context overflow: {used}/{limit} tokens ({breakdown})")]
    ContextOverflow {
        used: u64,
        limit: u64,
        breakdown: ContextTokenBreakdown,
    },

    #[error("Cancelled")]
    Cancelled,

    #[error("Agent is already running")]
    AlreadyRunning,

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("MCP error: {0}")]
    Mcp(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("{0}")]
    Other(#[from] anyhow::Error),
}

/// Provider HTTP statuses that are safe to retry.
///
/// Includes 520 because some gateways use it for transient upstream failures.
pub const RETRYABLE_PROVIDER_STATUSES: [u16; 7] = [429, 500, 502, 503, 504, 520, 529];

/// Returns whether a provider HTTP status is transient.
#[must_use]
pub fn is_retryable_provider_status(status: u16) -> bool {
    RETRYABLE_PROVIDER_STATUSES.contains(&status)
}

/// Parses retry delay hints from provider HTTP response headers.
#[must_use]
pub fn retry_after_from_headers(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get("retry-after-ms")
        .and_then(|value| value.to_str().ok())
        .and_then(retry_after_millis)
        .or_else(|| {
            headers
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .and_then(retry_after_seconds_or_date)
        })
}

fn retry_after_millis(value: &str) -> Option<Duration> {
    let millis = value.trim().parse::<f64>().ok()?;
    millis.is_finite().then(|| {
        let seconds = millis.max(0.0) / 1000.0;
        Duration::from_secs_f64(seconds)
    })
}

fn retry_after_seconds_or_date(value: &str) -> Option<Duration> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<f64>()
        && seconds.is_finite()
    {
        return Some(Duration::from_secs_f64(seconds.max(0.0)));
    }

    let date = DateTime::parse_from_rfc2822(value).ok()?;
    date.with_timezone(&Utc)
        .signed_duration_since(Utc::now())
        .to_std()
        .ok()
        .or(Some(Duration::ZERO))
}

fn provider_message_status(message: &str) -> Option<u16> {
    let status = message.strip_prefix("HTTP ")?;
    let status = status.split_once(':').map_or(status, |(status, _)| status);
    status.trim().parse().ok()
}

impl CerseiError {
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(self, CerseiError::RateLimit { .. })
            || match self {
                CerseiError::ProviderStatus { status, .. } => is_retryable_provider_status(*status),
                CerseiError::Provider(message) => {
                    provider_message_status(message).is_some_and(is_retryable_provider_status)
                }
                CerseiError::ProviderStream { retryable, .. } => *retryable,
                _ => false,
            }
    }

    #[must_use]
    pub const fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimit { retry_after } | Self::ProviderStream { retry_after, .. } => {
                *retry_after
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn is_context_limit(&self) -> bool {
        matches!(self, CerseiError::ContextOverflow { .. })
    }
}

pub type Result<T> = std::result::Result<T, CerseiError>;

// ─── Session info ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionInfo {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<std::path::PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<std::path::PathBuf>,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub updated_at: chrono::DateTime<chrono::Utc>,
    pub title: String,
    pub message_count: usize,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryEntry {
    pub content: String,
    pub relevance: f32,
    pub source: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
                name: "Bash".to_string(),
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
    fn tool_result_serializes_with_required_link_fields() {
        let message = Message::tool_result_with_details(
            "call_1",
            "Bash",
            ToolResultContent::Text("file1\nfile2".to_string()),
            false,
            json!({ "exitCode": 0 }),
        );

        let value = serde_json::to_value(message).expect("message should serialize");

        assert_eq!(value["role"], "toolResult");
        assert_eq!(value["toolCallId"], "call_1");
        assert_eq!(value["toolName"], "Bash");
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
        assert_eq!(usage.total_tokens, 150);
        assert_eq!(usage.cache_read_tokens(), 14);
        assert_eq!(usage.cache_write_tokens(), 3);
        assert_eq!(usage.cache_prompt_tokens(), 75);
        assert_eq!(usage.cache_hit_rate_percent_rounded(), Some(19));
        assert!((usage.cost_usd.unwrap_or_default() - 0.12).abs() < f64::EPSILON);
    }

    #[test]
    fn retryable_errors_include_transient_provider_statuses() {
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
                    message: format!("HTTP {status}: provider returned error"),
                    retryable: true,
                    retry_after: None,
                }
                .is_retryable(),
                "explicit retryable stream error should be retryable"
            );
        }

        assert!(CerseiError::RateLimit { retry_after: None }.is_retryable());
    }

    #[test]
    fn retryable_errors_exclude_auth_and_context_failures() {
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
                message: "HTTP 520: provider returned error".to_string(),
                retryable: false,
                retry_after: None,
            }
            .is_retryable()
        );
        assert!(
            !CerseiError::ContextOverflow {
                used: 200_000,
                limit: 128_000,
                breakdown: ContextTokenBreakdown::default()
            }
            .is_retryable()
        );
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
