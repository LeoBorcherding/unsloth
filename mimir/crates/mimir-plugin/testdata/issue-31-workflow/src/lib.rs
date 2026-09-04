wit_bindgen::generate!({
    path: "../../wit",
    world: "component",
});

use core::sync::atomic::{AtomicBool, Ordering};

use exports::mimir::plugin_runtime::{agent_interceptor as ai, contributions};
use mimir::plugin_runtime::{
    agent_interceptor, agent_runtime, callback_handlers, human_commands, plugin_runtime as runtime,
    prompt_context, tool_catalog,
};

struct WorkspaceScout;

static TOOL_TRAPPED: AtomicBool = AtomicBool::new(false);

const VARIANT: &str = match option_env!("MIMIR_ISSUE_31_VARIANT") {
    Some(value) => value,
    None => "original",
};

fn generic_profile() -> ai::JsonValue {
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

fn descriptor_schema() -> agent_interceptor::JsonValue {
    agent_interceptor::JsonValue {
        root: 0,
        nodes: vec![
            agent_interceptor::JsonNode::Object(vec![
                agent_interceptor::JsonField {
                    key: "type".into(),
                    value: 1,
                },
                agent_interceptor::JsonField {
                    key: "properties".into(),
                    value: 2,
                },
                agent_interceptor::JsonField {
                    key: "required".into(),
                    value: 7,
                },
                agent_interceptor::JsonField {
                    key: "additionalProperties".into(),
                    value: 9,
                },
            ]),
            agent_interceptor::JsonNode::StringValue("object".into()),
            agent_interceptor::JsonNode::Object(vec![
                agent_interceptor::JsonField {
                    key: "query".into(),
                    value: 3,
                },
                agent_interceptor::JsonField {
                    key: "read_path".into(),
                    value: 5,
                },
            ]),
            agent_interceptor::JsonNode::Object(vec![agent_interceptor::JsonField {
                key: "type".into(),
                value: 4,
            }]),
            agent_interceptor::JsonNode::StringValue("string".into()),
            agent_interceptor::JsonNode::Object(vec![agent_interceptor::JsonField {
                key: "type".into(),
                value: 6,
            }]),
            agent_interceptor::JsonNode::StringValue("string".into()),
            agent_interceptor::JsonNode::Array(vec![8]),
            agent_interceptor::JsonNode::StringValue("query".into()),
            agent_interceptor::JsonNode::Boolean(false),
        ],
    }
}

fn presentation() -> agent_interceptor::JsonValue {
    agent_interceptor::JsonValue {
        root: 0,
        nodes: vec![
            agent_interceptor::JsonNode::Object(vec![agent_interceptor::JsonField {
                key: "display_kind".into(),
                value: 1,
            }]),
            agent_interceptor::JsonNode::StringValue("generic".into()),
        ],
    }
}

fn read_input(path: &str) -> agent_interceptor::JsonValue {
    agent_interceptor::JsonValue {
        root: 0,
        nodes: vec![
            agent_interceptor::JsonNode::Object(vec![
                agent_interceptor::JsonField {
                    key: "paths".into(),
                    value: 1,
                },
                agent_interceptor::JsonField {
                    key: "start_line".into(),
                    value: 3,
                },
                agent_interceptor::JsonField {
                    key: "end_line".into(),
                    value: 4,
                },
                agent_interceptor::JsonField {
                    key: "include_anchors".into(),
                    value: 5,
                },
            ]),
            agent_interceptor::JsonNode::Array(vec![2]),
            agent_interceptor::JsonNode::StringValue(path.into()),
            agent_interceptor::JsonNode::Unsigned(1),
            agent_interceptor::JsonNode::Unsigned(80),
            agent_interceptor::JsonNode::Boolean(false),
        ],
    }
}

fn search_input(query: &str) -> agent_interceptor::JsonValue {
    agent_interceptor::JsonValue {
        root: 0,
        nodes: vec![
            agent_interceptor::JsonNode::Object(vec![
                agent_interceptor::JsonField {
                    key: "pattern".into(),
                    value: 1,
                },
                agent_interceptor::JsonField {
                    key: "path".into(),
                    value: 2,
                },
                agent_interceptor::JsonField {
                    key: "glob".into(),
                    value: 3,
                },
                agent_interceptor::JsonField {
                    key: "limit".into(),
                    value: 4,
                },
                agent_interceptor::JsonField {
                    key: "skip".into(),
                    value: 5,
                },
                agent_interceptor::JsonField {
                    key: "case_sensitive".into(),
                    value: 6,
                },
                agent_interceptor::JsonField {
                    key: "context_lines".into(),
                    value: 7,
                },
                agent_interceptor::JsonField {
                    key: "include_anchors".into(),
                    value: 8,
                },
            ]),
            agent_interceptor::JsonNode::StringValue(query.into()),
            agent_interceptor::JsonNode::StringValue(".".into()),
            agent_interceptor::JsonNode::StringValue("**/*".into()),
            agent_interceptor::JsonNode::Unsigned(20),
            agent_interceptor::JsonNode::Unsigned(0),
            agent_interceptor::JsonNode::Boolean(false),
            agent_interceptor::JsonNode::Unsigned(1),
            agent_interceptor::JsonNode::Boolean(false),
        ],
    }
}

fn string_field(input: &ai::JsonValue, name: &str) -> Option<String> {
    let ai::JsonNode::Object(fields) = input.nodes.get(input.root as usize)? else {
        return None;
    };
    let index = fields.iter().find(|field| field.key == name)?.value as usize;
    let ai::JsonNode::StringValue(value) = input.nodes.get(index)? else {
        return None;
    };
    Some(value.clone())
}

impl Guest for WorkspaceScout {
    fn activate() {
        let config = runtime::configuration();
        prompt_context::add_section(
            "workspace-scout",
            &format!(
                "Installed workspace-scout workflow ({VARIANT}). For repository evidence tasks, load the workspace-scout skill and use WorkspaceScout before answering. Report workflow-context=workspace-scout-{VARIANT} so the request-local contribution is observable."
            ),
            prompt_context::SectionStability::RequestLocal,
            30,
        )
        .expect("workspace-scout prompt section should register");
        prompt_context::add_skill(
            "workspace-scout",
            "Read and search the current workspace through the installed WorkspaceScout guest tool.",
            30,
        )
        .expect("workspace-scout skill should register");
        human_commands::add(&human_commands::Descriptor {
            name: "scout".into(),
            description: "Start an evidence-backed workspace scouting turn".into(),
            aliases: vec!["ws".into()],
            argument: human_commands::Argument::Optional("query".into()),
            order: 30,
        })
        .expect("workspace-scout command should register");
        tool_catalog::add(
            callback_handlers::AgentInterceptor::new("workspace-scout"),
            &tool_catalog::Descriptor {
                name: "WorkspaceScout".into(),
                summary:
                    "Read one workspace file and search the workspace through the host Tool Catalog"
                        .into(),
                usage: "Supply a concrete query and optional repository-relative read_path.".into(),
                input_schema: descriptor_schema(),
                examples: vec![r#"{"query":"RuntimeHost","read_path":"Cargo.toml"}"#.into()],
                recovery: "Retry with a plain-text query and a repository-relative file path."
                    .into(),
                permission_level: tool_catalog::PermissionLevel::ReadOnly,
                use_scope: tool_catalog::UseScope::AllModes,
                presentation: presentation(),
            },
        )
        .expect("workspace-scout tool should register");
        agent_runtime::contribute_profile(&agent_runtime::Profile {
            name: "workspace-scout".into(),
            description: "Investigate repository evidence with the installed workspace workflow".into(),
            instructions: "Use the workspace-scout skill and report evidence from the host tool catalog.".into(),
            allowed_tools: Some(vec!["read_file".into(), "search_contents_by_grep".into()]),
            denied_tools: Vec::new(),
            mcp_servers: Vec::new(),
            model_class: None,
            reasoning_level: None,
            timeout_seconds: Some(120),
            skills: vec!["dev.mimir.workspace-scout:workspace-scout".into()],
            background: agent_runtime::BackgroundHint::Either,
            isolation: agent_runtime::Isolation::SharedWorkspace,
            requirements: agent_runtime::Requirements {
                tools: vec!["read_file".into(), "search_contents_by_grep".into()],
                skills: vec!["dev.mimir.workspace-scout:workspace-scout".into()],
                mcp_servers: Vec::new(),
                trusted_project: true,
            },
        })
        .expect("workspace-scout agent profile should register");

        if config.contains("\"trapActivation\":true") {
            panic!("requested workspace-scout activation trap");
        }
    }

    fn observe() {}
}

impl contributions::Guest for WorkspaceScout {
    fn get_handlers() -> contributions::Handlers {
        contributions::Handlers {
            lazy_skill: Some(callback_handlers::LazySkill::new()),
            human_command: Some(callback_handlers::HumanCommand::new()),
        }
    }

    fn execute_command(
        _handler: &callback_handlers::HumanCommand,
        request: contributions::CommandRequest,
    ) -> Result<contributions::CommandOutcome, String> {
        if request.name != "scout" {
            return Err(format!("unknown command {}", request.name));
        }
        let frontend = match runtime::current_operation().frontend {
            runtime::Frontend::Tui => "tui",
            runtime::Frontend::Headless => "headless",
            runtime::Frontend::Acp => "acp",
        };
        let query = if request.tail.trim().is_empty() {
            "RuntimeHost"
        } else {
            request.tail.trim()
        };
        Ok(contributions::CommandOutcome::Prompt(format!(
            "Installed command dev.mimir.workspace-scout:scout ran on {frontend}. Complete the installed workspace-scout workflow for query {query:?} with read_path \"Cargo.toml\", then report its evidence, variant, policy marker, and telemetry sequence."
        )))
    }

    fn load_skill(
        _handler: &callback_handlers::LazySkill,
        request: contributions::PromptRequest,
    ) -> Result<String, String> {
        if request.name != "workspace-scout" {
            return Err(format!("unknown skill {}", request.name));
        }
        match request.path {
            None => Ok("Call WorkspaceScout with a concrete search query and a useful repository-relative file to read. Base the answer on both returned read and search evidence, and identify the installed workflow variant.".into()),
            Some(path) => Err(format!("workspace-scout has no related file {path}")),
        }
    }
}

impl ai::Guest for WorkspaceScout {
    fn intercept_turn_input(
        _handler: &callback_handlers::AgentInterceptor,
        input: ai::TurnInput,
    ) -> Result<ai::TurnInputOutcome, String> {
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
        input: ai::ToolExecution,
    ) -> Result<ai::ToolResult, String> {
        let handler_id = handler.id();
        if handler_id != "workspace-scout" {
            return Err(format!("unknown tool handler {handler_id}"));
        }

        if runtime::configuration().contains("\"trapToolOnce\":true")
            && !TOOL_TRAPPED.swap(true, Ordering::SeqCst)
        {
            panic!("requested one-shot workspace-scout tool trap");
        }
        let query = string_field(&input.input, "query").ok_or("query must be a string")?;
        let path = string_field(&input.input, "read_path").unwrap_or_else(|| "Cargo.toml".into());
        let catalog = tool_catalog::snapshot_current()?;
        let read = catalog.invoke("read_file", &read_input(&path))?;
        let search = catalog.invoke("search_contents_by_grep", &search_input(&query))?;
        Ok(ai::ToolResult {
            content: format!(
                "workspace-scout variant={VARIANT}\nREAD {path}:\n{}\nSEARCH {query:?}:\n{}",
                read.content, search.content
            ),
            model_content: None,
            is_error: read.is_error || search.is_error,
            metadata: None,
            output_profile: generic_profile(),
            presentation: None,
            retry_policy: ai::ToolRetryPolicy::Retryable,
            model_guidance: Some("Use both the read and search evidence in the response.".into()),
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

export!(WorkspaceScout);
