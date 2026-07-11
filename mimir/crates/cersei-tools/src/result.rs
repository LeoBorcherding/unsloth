use cersei_types::{ContentBlock, TOOL_RESULT_MODEL_GUIDANCE_KEY};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::output::{ShellExecutionMetadata, ToolOutputProfile};
use crate::tool_presentation::ToolPresentation;

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub content: String,

    pub model_content: Option<Vec<ContentBlock>>,
    pub is_error: bool,
    pub metadata: Option<Value>,
    pub output_profile: ToolOutputProfile,

    pub shell_execution: Option<ShellExecutionMetadata>,
    pub presentation: Option<ToolPresentation>,
    pub retry_policy: ToolRetryPolicy,
    pub model_guidance: Option<String>,
}

/// How the agent should treat a failed tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolRetryPolicy {
    /// Runtime failure where retrying with adjusted context may help.
    Retryable,
    /// Tool arguments violated the contract; do not repeat the same call.
    ContractRejected,
    /// Tool is unavailable or hidden in the current mode.
    PolicyDenied,
}

impl ToolRetryPolicy {
    /// Stable label for traces and tool result details.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Retryable => "retryable",
            Self::ContractRejected => "contract_rejected",
            Self::PolicyDenied => "policy_denied",
        }
    }
}

impl ToolResult {
    pub fn success(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,

            model_content: None,
            metadata: None,
            output_profile: ToolOutputProfile::Generic,

            shell_execution: None,
            presentation: None,
            retry_policy: ToolRetryPolicy::Retryable,
            model_guidance: None,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,

            model_content: None,
            metadata: None,
            output_profile: ToolOutputProfile::Generic,

            shell_execution: None,
            presentation: None,
            retry_policy: ToolRetryPolicy::Retryable,
            model_guidance: None,
        }
    }

    #[must_use]
    pub fn with_metadata(mut self, meta: Value) -> Self {
        self.metadata = Some(meta);
        self
    }

    /// Stores raw shell metadata and its typed execution projection.
    #[must_use]
    pub fn with_shell_metadata(mut self, metadata: Value) -> Self {
        self.shell_execution = ShellExecutionMetadata::from_metadata(&metadata);
        self.metadata = Some(metadata);
        self
    }
    /// Stores structured content sent to the model for this result.
    #[must_use]
    pub fn with_model_content(mut self, blocks: Vec<ContentBlock>) -> Self {
        self.model_content = Some(blocks);
        self
    }

    /// Returns structured model-visible content, when present.
    #[must_use]
    pub fn model_content(&self) -> Option<&[ContentBlock]> {
        self.model_content.as_deref()
    }

    #[must_use]
    pub fn with_output_profile(mut self, profile: ToolOutputProfile) -> Self {
        self.output_profile = profile;
        self
    }

    /// Stores presentation metadata for transcript rendering.
    #[must_use]
    pub fn with_presentation(mut self, presentation: ToolPresentation) -> Self {
        self.presentation = Some(presentation);
        self
    }

    /// Returns presentation metadata, defaulting to the tool catalog presentation.
    #[must_use]
    pub fn presentation_or(&self, default: ToolPresentation) -> ToolPresentation {
        match self.presentation.clone() {
            Some(presentation) => presentation.merge_defaults(default),
            None => default,
        }
    }

    /// Ensures this result carries presentation metadata.
    #[must_use]
    pub fn with_default_presentation(mut self, default: ToolPresentation) -> Self {
        self.presentation = Some(self.presentation_or(default));
        self
    }

    #[must_use]
    pub fn with_retry_policy(mut self, retry_policy: ToolRetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Stores model-only guidance for retry and recovery behavior.
    #[must_use]
    pub fn with_model_guidance(mut self, guidance: impl Into<String>) -> Self {
        let guidance = guidance.into();
        if !guidance.trim().is_empty() {
            self.model_guidance = Some(guidance);
        }
        self
    }

    #[must_use]
    pub fn details(&self) -> Value {
        let mut details = self.metadata.clone().unwrap_or(Value::Null);
        self.output_profile.write_to_details(&mut details);

        if let Some(shell_execution) = &self.shell_execution {
            shell_execution.write_to_details(&mut details);
        }
        if let Some(presentation) = &self.presentation {
            presentation.write_to_details(&mut details);
        }
        if self.is_error && self.retry_policy != ToolRetryPolicy::Retryable {
            if !details.is_object() {
                details = serde_json::json!({});
            }
            if let Some(map) = details.as_object_mut() {
                map.insert(
                    "retry_policy".to_string(),
                    Value::String(self.retry_policy.as_str().to_string()),
                );
            }
        }
        if let Some(guidance) = self
            .model_guidance
            .as_deref()
            .filter(|guidance| !guidance.trim().is_empty())
        {
            if !details.is_object() {
                details = serde_json::json!({});
            }
            if let Some(map) = details.as_object_mut() {
                map.insert(
                    TOOL_RESULT_MODEL_GUIDANCE_KEY.to_string(),
                    Value::String(guidance.to_string()),
                );
            }
        }
        details
    }
}
