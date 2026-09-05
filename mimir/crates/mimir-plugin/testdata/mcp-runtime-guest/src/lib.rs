#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    world: "mcp-runtime-test",
});

use mimir::plugin_runtime::{agent_types as ai, mcp_runtime};

struct McpRuntimeGuest;

fn empty_object() -> ai::JsonValue {
    ai::JsonValue {
        root: 0,
        nodes: vec![ai::JsonNode::Object(Vec::new())],
    }
}

fn exercise(operation: mcp_runtime::Operation) -> Result<(), String> {
    let _ = operation.pull(64)?;
    operation.cancel();
    drop(operation);
    Ok(())
}

impl Guest for McpRuntimeGuest {
    fn run() -> Result<String, String> {
        let server = mcp_runtime::servers()
            .into_iter()
            .next()
            .ok_or_else(|| "empty-catalog".to_string())?;
        let name = server.name;
        exercise(mcp_runtime::list_tools(&name, None)?)?;
        exercise(mcp_runtime::call_tool(
            &name,
            "fixture-tool",
            &empty_object(),
        )?)?;
        exercise(mcp_runtime::list_resources(&name, None)?)?;
        exercise(mcp_runtime::list_resource_templates(&name, None)?)?;
        exercise(mcp_runtime::read_resource(&name, "fixture://resource")?)?;
        exercise(mcp_runtime::subscribe_resource(
            &name,
            "fixture://resource",
        )?)?;
        exercise(mcp_runtime::unsubscribe_resource(
            &name,
            "fixture://resource",
        )?)?;
        exercise(mcp_runtime::list_prompts(&name, None)?)?;
        exercise(mcp_runtime::get_prompt(
            &name,
            "fixture-prompt",
            &empty_object(),
        )?)?;
        exercise(mcp_runtime::direct_call(
            &name,
            "fixture/direct",
            &empty_object(),
        )?)?;
        Ok(format!(
            "mcp-runtime:{name}:{}",
            server.capabilities.is_some()
        ))
    }
}

export!(McpRuntimeGuest);
