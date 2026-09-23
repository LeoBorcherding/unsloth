//! Typed tools. The input type is the tool: its JSON schema comes from
//! `schemars`, and `export!(MyPlugin, tools: [Greet, ...])` publishes every
//! tool when the plugin activates and routes calls to [`Tool::run`].
//!
//! ```ignore
//! #[derive(serde::Deserialize, schemars::JsonSchema)]
//! struct Greet { name: String }
//!
//! impl Tool for Greet {
//!     type Plugin = Hello;
//!     const NAME: &'static str = "greet";
//!     const DESCRIPTION: &'static str = "Greet someone by name.";
//!     async fn run(self, _: &Hello, _: &CallContext) -> Result<String, String> {
//!         Ok(format!("Hello, {}!", self.name))
//!     }
//! }
//! ```
//!
//! For rich results (display content, presentation overrides, structured
//! metadata), publish through `raw::tool_catalog` and implement
//! [`ToolExecution`](crate::ToolExecution); list `tool_execution` in `export!`
//! next to `tools: [...]` to have both.
#![allow(async_fn_in_trait)]

use crate::{
    CallContext, Plugin, json,
    raw::{agent_handlers, agent_types, presentation, tool_catalog},
};

pub use tool_catalog::{PermissionLevel, UseScope};

pub trait Tool: serde::de::DeserializeOwned + schemars::JsonSchema + 'static {
    type Plugin: Plugin;
    /// Model-facing tool name.
    const NAME: &'static str;
    /// What the tool does and when to use it, shown to the model.
    const DESCRIPTION: &'static str;
    const PERMISSION: PermissionLevel = PermissionLevel::ReadOnly;
    const USE_SCOPE: UseScope = UseScope::AllModes;

    /// The model-facing result text. `Err` reports a failed call the model may retry.
    async fn run(self, plugin: &Self::Plugin, context: &CallContext) -> Result<String, String>;
}

/// The catalog contribution of `T`, answered by the `tools` export.
#[doc(hidden)]
#[must_use]
pub fn __contribution<T: Tool>() -> tool_catalog::Contribution {
    let mut schema =
        serde_json::to_value(schemars::schema_for!(T)).expect("tool input schema serializes");
    if let Some(schema) = schema.as_object_mut() {
        schema.remove("$schema");
    }
    tool_catalog::Contribution {
        callback: agent_handlers::AgentInterceptor::new(T::NAME),
        descriptor: tool_catalog::Descriptor {
            name: T::NAME.into(),
            summary: T::DESCRIPTION.into(),
            usage: T::DESCRIPTION.into(),
            input_schema: json::encode(schema),
            examples: Vec::new(),
            recovery: "Correct the input to match the schema and retry.".into(),
            permission_level: T::PERMISSION,
            use_scope: T::USE_SCOPE,
            presentation: agent_types::ToolPresentation {
                title: T::NAME.into(),
                display_kind: presentation::ToolDisplayKind::Generic,
                summary: None,
                locations: Vec::new(),
                result_state: presentation::ToolResultState::Normal,
                preview: presentation::ToolPreviewPolicy::Full,
                subagent: None,
            },
        },
        expected_generation: None,
        pin_predecessor: false,
    }
}

/// Decode the call input and run `T`.
#[doc(hidden)]
pub async fn __run<T: Tool>(
    plugin: &T::Plugin,
    call: &CallContext,
    input: agent_types::JsonValue,
) -> agent_types::ToolResult {
    let outcome = match json::decode(input)
        .and_then(|value| serde_json::from_value::<T>(value).map_err(|error| error.to_string()))
    {
        Ok(input) => input.run(plugin, call).await,
        Err(error) => Err(format!("invalid {} input: {error}", T::NAME)),
    };
    let (content, is_error) = match outcome {
        Ok(content) => (content, false),
        Err(error) => (error, true),
    };
    agent_types::ToolResult {
        content,
        model_content: None,
        is_error,
        metadata: None,
        output_profile: json::encode(serde_json::json!({"profile": "generic"})),
        presentation: None,
        display_content: Vec::new(),
        retry_policy: agent_types::ToolRetryPolicy::Retryable,
        model_guidance: None,
    }
}
