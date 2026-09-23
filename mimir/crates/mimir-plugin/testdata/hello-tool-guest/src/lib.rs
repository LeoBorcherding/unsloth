#![allow(
    clippy::unused_async_trait_impl,
    reason = "the example does no async work"
)]

use mimir_plugin_sdk::{CallContext, Plugin, Tool, ToolExecution, raw::agent_types};

struct Hello;

impl Plugin for Hello {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Hello)
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Greet {
    name: String,
}

impl Tool for Greet {
    type Plugin = Hello;
    const NAME: &'static str = "greet";
    const DESCRIPTION: &'static str = "Greet someone by name.";

    async fn run(self, _: &Hello, _: &CallContext) -> Result<String, String> {
        Ok(format!("Hello, {}!", self.name))
    }
}

/// Tools published through the raw catalog would be answered here.
impl ToolExecution for Hello {
    async fn intercept_tool_execution(
        &self,
        _: &CallContext,
        handler: &str,
        _: agent_types::ToolExecution,
    ) -> Result<agent_types::ToolResult, String> {
        Err(format!("hello has no raw tool {handler}"))
    }
}

mimir_plugin_sdk::export!(Hello, tools: [Greet], tool_execution);
