wit_bindgen::generate!({
    path: "../../wit",
    world: "component",
});


use std::cell::RefCell;


use exports::mimir::plugin_runtime::{agent_interceptor as ai, contributions};
use mimir::plugin_runtime::{
    agent_interception, agent_interceptor, callback_handlers, plugin_runtime as runtime,
    tool_catalog,
};

struct ToolCatalogGuest;


thread_local! {
    static ESCAPED_SNAPSHOT: RefCell<Option<tool_catalog::Snapshot>> = const { RefCell::new(None) };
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

fn object(
    fields: Vec<(&str, u32)>,
    mut nodes: Vec<agent_interceptor::JsonNode>,
) -> agent_interceptor::JsonValue {
    nodes.insert(
        0,
        agent_interceptor::JsonNode::Object(
            fields
                .into_iter()
                .map(|(key, value)| agent_interceptor::JsonField {
                    key: key.into(),
                    value,
                })
                .collect(),
        ),
    );
    agent_interceptor::JsonValue { root: 0, nodes }
}

fn descriptor(name: &str) -> tool_catalog::Descriptor {
    let schema = object(
        vec![("type", 1), ("properties", 2), ("additionalProperties", 5)],
        vec![
            agent_interceptor::JsonNode::StringValue("object".into()),
            agent_interceptor::JsonNode::Object(vec![agent_interceptor::JsonField {
                key: "value".into(),
                value: 3,
            }]),
            agent_interceptor::JsonNode::Object(vec![agent_interceptor::JsonField {
                key: "type".into(),
                value: 4,
            }]),
            agent_interceptor::JsonNode::StringValue("string".into()),
            agent_interceptor::JsonNode::Boolean(false),
        ],
    );
    let presentation = object(
        vec![("display_kind", 1)],
        vec![agent_interceptor::JsonNode::StringValue("generic".into())],
    );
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

fn export_invoked_result(result: agent_interceptor::ToolResult) -> ai::ToolResult {
    ai::ToolResult {
        content: result.content,
        model_content: result.model_content.map(|blocks| {
            blocks
                .into_iter()
                .map(|block| match block {
                    agent_interceptor::ContentBlock::Text(block) => {
                        ai::ContentBlock::Text(ai::TextBlock {
                            text: block.text,
                            provider_metadata: ai::ProviderMetadata {
                                openai_responses: None,
                            },
                        })
                    }
                    _ => panic!("fixture expects a text model-content block"),
                })
                .collect()
        }),
        is_error: result.is_error,
        metadata: None,
        output_profile: exported_generic_profile(),
        presentation: None,
        retry_policy: ai::ToolRetryPolicy::Retryable,
        model_guidance: result.model_guidance,
    }
}

impl Guest for ToolCatalogGuest {
    fn activate() {
        let configuration = runtime::configuration();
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
        if configuration == "trap-after-register" {
            panic!("requested activation trap");
        }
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

    fn observe() {}
}

impl ai::Guest for ToolCatalogGuest {
    fn intercept_turn_input(
        handler: &callback_handlers::AgentInterceptor,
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

    fn intercept_model_request(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::ModelRequest,
    ) -> Result<ai::ModelRequestOutcome, String> {
        Ok(ai::ModelRequestOutcome::Continue(input))
    }

    fn intercept_model_response_stream(
        _handler: &callback_handlers::AgentInterceptor,
    ) -> Result<ai::ModelStreamPoll, String> {
        Ok(ai::ModelStreamPoll::End)
    }

    fn intercept_tool_pre_execution(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::ToolPreExecution,
    ) -> Result<ai::ToolPreExecutionOutcome, String> {
        Ok(ai::ToolPreExecutionOutcome::Continue(input))
    }

    fn intercept_tool_execution(
        handler: &callback_handlers::AgentInterceptor,
        _input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        let handler_id = handler.id();

        if handler_id == "echo"
            && let Some(predecessor) = tool_catalog::pinned_predecessor()?
        {
            return predecessor
                .invoke(&object(vec![], vec![]))
                .map(export_invoked_result);
        }
        if handler_id == "retain-snapshot" {
            let snapshot = tool_catalog::snapshot_current()?;
            ESCAPED_SNAPSHOT.with(|escaped| *escaped.borrow_mut() = Some(snapshot));
        }
        if handler_id == "use-retained-snapshot" {
            return ESCAPED_SNAPSHOT.with(|escaped| {
                escaped
                    .borrow()
                    .as_ref()
                    .ok_or_else(|| "no retained snapshot".to_string())?
                    .invoke("HostTarget", &object(vec![], vec![]))
                    .map(export_invoked_result)
            });
        }
        if handler_id == "self-withdraw" {
            let snapshot = tool_catalog::snapshot_current()?;
            snapshot.invoke("HostBlock", &object(vec![], vec![]))?;
        }
        if handler_id == "blocking" {
            let snapshot = tool_catalog::snapshot_current()?;
            let result = snapshot.invoke("HostBlock", &object(vec![], vec![]))?;
            return Ok(export_invoked_result(result));
        }
        if handler_id == "nested" {
            let snapshot = tool_catalog::snapshot_current()?;
            let result = snapshot.invoke("HostTarget", &object(vec![], vec![]))?;
            return Ok(export_invoked_result(result));
        }
        Ok(ai::ToolResult {
            content: "guest-echo".into(),
            model_content: None,
            is_error: false,
            metadata: None,
            output_profile: exported_generic_profile(),
            presentation: None,
            retry_policy: ai::ToolRetryPolicy::Retryable,
            model_guidance: None,
        })
    }

    fn intercept_tool_post_execution(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::ToolPostExecution,
    ) -> Result<ai::ToolPostExecution, String> {
        Ok(input)
    }

    fn intercept_turn_stopping(
        _handler: &callback_handlers::AgentInterceptor,
        _input: ai::TurnStopping,
    ) -> Result<ai::TurnStoppingOutcome, String> {
        Ok(ai::TurnStoppingOutcome::Continue)
    }
}


impl contributions::Guest for ToolCatalogGuest {
    fn get_handlers() -> contributions::Handlers {
        contributions::Handlers {
            lazy_skill: None,
            human_command: None,
        }
    }

    fn execute_command(
        _handler: &callback_handlers::HumanCommand,
        _request: contributions::CommandRequest,
    ) -> Result<contributions::CommandOutcome, String> {
        Err("fixture contributes no Human Command".into())
    }

    fn load_skill(
        _handler: &callback_handlers::LazySkill,
        _request: contributions::PromptRequest,
    ) -> Result<String, String> {
        Err("fixture contributes no lazy skill".into())
    }
}



export!(ToolCatalogGuest);
