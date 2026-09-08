#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            include mimir:plugin-runtime/component@6.0.0;
            export mimir:plugin-runtime/turn-input-handler@6.0.0;
            export mimir:plugin-runtime/tool-execution-handler@6.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use mimir::plugin_runtime::tool_invocation;
use std::cell::RefCell;

use mimir::plugin_runtime::agent_types as ai;
use mimir::plugin_runtime::{
    agent_interception, agent_types, callback_handlers, plugin_runtime as runtime, tool_catalog,
};

struct ToolCatalogGuest;

thread_local! {
    static ESCAPED_SNAPSHOT: RefCell<Option<tool_invocation::Snapshot>> = const { RefCell::new(None) };
}

fn exported_generic_profile() -> ai::JsonValue {
    ai::JsonValue {
        root: 0,
        nodes: vec![
            ai::JsonNode::Object(vec![ai::JsonField {
                key: "profile".into(),
                value: 1,
            }]),
            ai::JsonNode::StringValue("generic".into()),
        ],
    }
}

fn tool_result(content: impl Into<String>, is_error: bool) -> ai::ToolResult {
    ai::ToolResult {
        content: content.into(),
        model_content: None,
        is_error,
        metadata: None,
        output_profile: exported_generic_profile(),
        presentation: None,
        display_content: vec![],
        retry_policy: ai::ToolRetryPolicy::Retryable,
        model_guidance: None,
    }
}

fn object(
    fields: Vec<(&str, u32)>,
    mut nodes: Vec<agent_types::JsonNode>,
) -> agent_types::JsonValue {
    nodes.insert(
        0,
        agent_types::JsonNode::Object(
            fields
                .into_iter()
                .map(|(key, value)| agent_types::JsonField {
                    key: key.into(),
                    value,
                })
                .collect(),
        ),
    );
    agent_types::JsonValue { root: 0, nodes }
}

fn descriptor(name: &str) -> tool_catalog::Descriptor {
    let schema = object(
        vec![("type", 1), ("properties", 2), ("additionalProperties", 5)],
        vec![
            agent_types::JsonNode::StringValue("object".into()),
            agent_types::JsonNode::Object(vec![agent_types::JsonField {
                key: "value".into(),
                value: 3,
            }]),
            agent_types::JsonNode::Object(vec![agent_types::JsonField {
                key: "type".into(),
                value: 4,
            }]),
            agent_types::JsonNode::StringValue("string".into()),
            agent_types::JsonNode::Boolean(false),
        ],
    );
    let presentation = agent_types::ToolPresentation {
        title: format!("Guest {name}"),
        display_kind: agent_types::ToolDisplayKind::Generic,
        summary: None,
        locations: vec![],
        result_state: agent_types::ToolResultState::Normal,
        preview: agent_types::ToolPreviewPolicy::Full,
        subagent: None,
    };
    tool_catalog::Descriptor {
        name: name.into(),
        summary: format!("{name} summary"),
        usage: format!("Use {name}."),
        input_schema: schema,
        examples: vec![r#"{"value":"example"}"#.into()],
        recovery: "Retry with a string value.".into(),
        permission_level: tool_catalog::PermissionLevel::ReadOnly,
        use_scope: tool_catalog::UseScope::AllModes,
        presentation,
    }
}

impl exports::mimir::plugin_runtime::lifecycle::Guest for ToolCatalogGuest {
    async fn activate(_context: &mimir::plugin_runtime::plugin_runtime::CallContext) {
        let configuration = runtime::configuration();
        for (role, name) in [("sender", "WebSaveSource"), ("receiver", "SourceSave")] {
            if configuration == format!(r#"{{"role":"{role}"}}"#) {
                tool_catalog::add(
                    callback_handlers::AgentInterceptor::new(role),
                    &descriptor(name),
                )
                .unwrap();
                return;
            }
        }
        if let Some(echo) = tool_catalog::inspect("GuestEcho") {
            tool_catalog::takeover(
                echo.generation,
                callback_handlers::AgentInterceptor::new("echo"),
                &descriptor("GuestEcho"),
                true,
            )
            .unwrap();
        } else {
            tool_catalog::add(
                callback_handlers::AgentInterceptor::new("echo"),
                &descriptor("GuestEcho"),
            )
            .unwrap();
        }
        assert!(
            configuration != "trap-after-register",
            "requested activation trap"
        );
        tool_catalog::add(
            callback_handlers::AgentInterceptor::new("temporary"),
            &descriptor("GuestTemporary"),
        )
        .unwrap();
        tool_catalog::add(
            callback_handlers::AgentInterceptor::new("nested"),
            &descriptor("GuestNested"),
        )
        .unwrap();
        tool_catalog::add(
            callback_handlers::AgentInterceptor::new("blocking"),
            &descriptor("GuestBlocking"),
        )
        .unwrap();
        tool_catalog::add(
            callback_handlers::AgentInterceptor::new("self-withdraw"),
            &descriptor("GuestSelfWithdraw"),
        )
        .unwrap();

        tool_catalog::add(
            callback_handlers::AgentInterceptor::new("retain-snapshot"),
            &descriptor("GuestRetainSnapshot"),
        )
        .unwrap();
        tool_catalog::add(
            callback_handlers::AgentInterceptor::new("use-retained-snapshot"),
            &descriptor("GuestUseRetainedSnapshot"),
        )
        .unwrap();
        if configuration == "late-interceptor" {
            agent_interception::register(
                callback_handlers::AgentInterceptor::new("late-register"),
                agent_interception::Point::TurnInput,
                agent_interception::Placement::Normal,
            )
            .unwrap();
        }
        if configuration == "trap-after-all-register" {
            agent_interception::register(
                callback_handlers::AgentInterceptor::new("recovery-probe"),
                agent_interception::Point::TurnInput,
                agent_interception::Placement::Normal,
            )
            .unwrap();
            panic!("requested activation trap after all registrations");
        }
    }
}

impl exports::mimir::plugin_runtime::turn_input_handler::Guest for ToolCatalogGuest {
    async fn intercept_turn_input(
        handler: &callback_handlers::AgentInterceptor,
        _context: &mimir::plugin_runtime::plugin_runtime::CallContext,
        input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
        let handler_id = handler.id();
        if handler_id == "late-register" {
            tool_catalog::add(
                callback_handlers::AgentInterceptor::new("late"),
                &descriptor("GuestLate"),
            )?;
        }
        Ok(ai::TurnInputOutcome::Continue(input))
    }
}

impl exports::mimir::plugin_runtime::tool_execution_handler::Guest for ToolCatalogGuest {
    async fn intercept_tool_execution(
        handler: &callback_handlers::AgentInterceptor,
        context: &mimir::plugin_runtime::plugin_runtime::CallContext,
        input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        let handler_id = handler.id();
        let has_value =
            |expected: &str| {
                input.input.nodes.iter().any(
                    |node| matches!(node, ai::JsonNode::StringValue(value) if value == expected),
                )
            };
        if handler_id == "sender" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            if has_value("pause") {
                snapshot
                    .invoke("HostPause".into(), object(vec![], vec![]))
                    .await?;
            }
            // Optional membership is an ordinary tool failure, not a callback
            // contract failure. This is the same handling used by the web guest.
            return Ok(snapshot
                .invoke("SourceSave".into(), input.input)
                .await
                .unwrap_or_else(|error| tool_result(error, true)));
        }
        if handler_id == "receiver" && has_value("block") {
            return tool_invocation::acquire(context, None)
                .await?
                .invoke("HostBlock".into(), object(vec![], vec![]))
                .await;
        }

        if handler_id == "echo"
            && let Some(predecessor) = tool_invocation::pinned_predecessor(context)?
        {
            return predecessor.invoke(object(vec![], vec![])).await;
        }
        if handler_id == "retain-snapshot" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            ESCAPED_SNAPSHOT.with(|escaped| *escaped.borrow_mut() = Some(snapshot));
        }
        if handler_id == "use-retained-snapshot" {
            let snapshot = ESCAPED_SNAPSHOT
                .with(|escaped| escaped.borrow_mut().take())
                .ok_or("no retained snapshot")?;
            return snapshot
                .invoke("HostTarget".into(), object(vec![], vec![]))
                .await;
        }
        if handler_id == "self-withdraw" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            snapshot
                .invoke("HostBlock".into(), object(vec![], vec![]))
                .await?;
        }
        if handler_id == "blocking" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            let result = snapshot
                .invoke("HostBlock".into(), object(vec![], vec![]))
                .await?;
            return Ok(result);
        }
        if handler_id == "nested" {
            let snapshot = tool_invocation::acquire(context, None).await?;
            let result = snapshot
                .invoke("HostTarget".into(), object(vec![], vec![]))
                .await?;
            return Ok(result);
        }
        Ok(tool_result(
            if handler_id == "receiver" {
                "guest-source-saved"
            } else {
                "guest-echo"
            },
            false,
        ))
    }
}

export!(ToolCatalogGuest);
