#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            include mimir:plugin-runtime/component@6.0.0;
            export mimir:plugin-runtime/tool-execution-handler@6.0.0;
            export mimir:plugin-runtime/human-command-handler@6.0.0;
            export mimir:plugin-runtime/lazy-skill-handler@6.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use core::sync::atomic::{AtomicBool, Ordering};
use mimir::plugin_runtime::tool_invocation;

use exports::mimir::plugin_runtime::human_command_handler;
use exports::mimir::plugin_runtime::lazy_skill_handler;
use mimir::plugin_runtime::agent_types as ai;
use mimir::plugin_runtime::{
    agent_runtime, agent_types, callback_handlers, human_commands, plugin_runtime as runtime,
    prompt_context, tool_catalog,
};

struct WorkspaceScout;
thread_local! { static REGISTRATIONS: std::cell::RefCell<Option<(prompt_context::Section, prompt_context::Skill, human_commands::Registration)>> = const { std::cell::RefCell::new(None) }; }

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

fn descriptor_schema() -> agent_types::JsonValue {
    agent_types::JsonValue {
        root: 0,
        nodes: vec![
            agent_types::JsonNode::Object(vec![
                agent_types::JsonField {
                    key: "type".into(),
                    value: 1,
                },
                agent_types::JsonField {
                    key: "properties".into(),
                    value: 2,
                },
                agent_types::JsonField {
                    key: "required".into(),
                    value: 7,
                },
                agent_types::JsonField {
                    key: "additionalProperties".into(),
                    value: 9,
                },
            ]),
            agent_types::JsonNode::StringValue("object".into()),
            agent_types::JsonNode::Object(vec![
                agent_types::JsonField {
                    key: "query".into(),
                    value: 3,
                },
                agent_types::JsonField {
                    key: "read_path".into(),
                    value: 5,
                },
            ]),
            agent_types::JsonNode::Object(vec![agent_types::JsonField {
                key: "type".into(),
                value: 4,
            }]),
            agent_types::JsonNode::StringValue("string".into()),
            agent_types::JsonNode::Object(vec![agent_types::JsonField {
                key: "type".into(),
                value: 6,
            }]),
            agent_types::JsonNode::StringValue("string".into()),
            agent_types::JsonNode::Array(vec![8]),
            agent_types::JsonNode::StringValue("query".into()),
            agent_types::JsonNode::Boolean(false),
        ],
    }
}

fn presentation() -> agent_types::ToolPresentation {
    agent_types::ToolPresentation {
        title: "Inspect workflow".into(),
        display_kind: agent_types::ToolDisplayKind::FileRead,
        summary: None,
        locations: vec![],
        result_state: agent_types::ToolResultState::Normal,
        preview: agent_types::ToolPreviewPolicy::Full,
        subagent: None,
    }
}

fn read_input(path: &str) -> agent_types::JsonValue {
    agent_types::JsonValue {
        root: 0,
        nodes: vec![
            agent_types::JsonNode::Object(vec![
                agent_types::JsonField {
                    key: "paths".into(),
                    value: 1,
                },
                agent_types::JsonField {
                    key: "start_line".into(),
                    value: 3,
                },
                agent_types::JsonField {
                    key: "end_line".into(),
                    value: 4,
                },
                agent_types::JsonField {
                    key: "include_anchors".into(),
                    value: 5,
                },
            ]),
            agent_types::JsonNode::Array(vec![2]),
            agent_types::JsonNode::StringValue(path.into()),
            agent_types::JsonNode::Unsigned(1),
            agent_types::JsonNode::Unsigned(80),
            agent_types::JsonNode::Boolean(false),
        ],
    }
}

fn search_input(query: &str) -> agent_types::JsonValue {
    agent_types::JsonValue {
        root: 0,
        nodes: vec![
            agent_types::JsonNode::Object(vec![
                agent_types::JsonField {
                    key: "pattern".into(),
                    value: 1,
                },
                agent_types::JsonField {
                    key: "path".into(),
                    value: 2,
                },
                agent_types::JsonField {
                    key: "glob".into(),
                    value: 3,
                },
                agent_types::JsonField {
                    key: "limit".into(),
                    value: 4,
                },
                agent_types::JsonField {
                    key: "skip".into(),
                    value: 5,
                },
                agent_types::JsonField {
                    key: "case_sensitive".into(),
                    value: 6,
                },
                agent_types::JsonField {
                    key: "context_lines".into(),
                    value: 7,
                },
                agent_types::JsonField {
                    key: "include_anchors".into(),
                    value: 8,
                },
            ]),
            agent_types::JsonNode::StringValue(query.into()),
            agent_types::JsonNode::StringValue(".".into()),
            agent_types::JsonNode::StringValue("**/*".into()),
            agent_types::JsonNode::Unsigned(20),
            agent_types::JsonNode::Unsigned(0),
            agent_types::JsonNode::Boolean(false),
            agent_types::JsonNode::Unsigned(1),
            agent_types::JsonNode::Boolean(false),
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

impl exports::mimir::plugin_runtime::lifecycle::Guest for WorkspaceScout {
    async fn activate(_context: &mimir::plugin_runtime::plugin_runtime::CallContext) {
        let config = runtime::configuration();
        let section = prompt_context::add_section(
            "workspace-scout",
            &format!(
                "Installed workspace-scout workflow ({VARIANT}). For repository evidence tasks, load the workspace-scout skill and use WorkspaceScout before answering. Report workflow-context=workspace-scout-{VARIANT} so the request-local contribution is observable."
            ),
            prompt_context::SectionStability::RequestLocal,
            30,
        )
        .expect("workspace-scout prompt section should register");
        let skill = prompt_context::add_skill(
            "workspace-scout",
            "Read and search the current workspace through the installed WorkspaceScout guest tool.",
            30,
        )
        .expect("workspace-scout skill should register");
        let command = human_commands::add(&human_commands::Descriptor {
            name: "scout".into(),
            description: "Start an evidence-backed workspace scouting turn".into(),
            aliases: vec!["ws".into()],
            argument: human_commands::Argument::Optional("query".into()),
            order: 30,
        })
        .expect("workspace-scout command should register");
        REGISTRATIONS
            .with(|registrations| *registrations.borrow_mut() = Some((section, skill, command)));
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
            description: "Investigate repository evidence with the installed workspace workflow"
                .into(),
            instructions:
                "Use the workspace-scout skill and report evidence from the host tool catalog."
                    .into(),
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

        assert!(
            !config.contains("\"trapActivation\":true"),
            "requested workspace-scout activation trap"
        );
    }
}

impl human_command_handler::Guest for WorkspaceScout {
    fn get_handler() -> callback_handlers::HumanCommand {
        callback_handlers::HumanCommand::new()
    }

    async fn execute_command(
        _handler: &callback_handlers::HumanCommand,
        context: &mimir::plugin_runtime::plugin_runtime::CallContext,
        request: human_command_handler::CommandRequest,
    ) -> Result<human_command_handler::CommandOutcome, String> {
        if request.name != "scout" {
            return Err(format!("unknown command {}", request.name));
        }
        let frontend = match context.snapshot().unwrap().frontend {
            runtime::Frontend::Tui => "tui",
            runtime::Frontend::Headless => "headless",
            runtime::Frontend::Acp => "acp",
        };
        let query = if request.tail.trim().is_empty() {
            "RuntimeHost"
        } else {
            request.tail.trim()
        };
        Ok(human_command_handler::CommandOutcome::Submit(
            human_command_handler::CommandSubmission {
                input: mimir::plugin_runtime::session_control::Input {
                    text: format!(
                        "Installed command dev.mimir.workspace-scout:scout ran on {frontend}. Complete the installed workspace-scout workflow for query {query:?} with read_path \"Cargo.toml\", then report its evidence, variant, policy marker, and telemetry sequence."
                    ),
                    images: vec![],
                    skills: vec![],
                },
                delivery: mimir::plugin_runtime::session_control::Delivery::Start,
            },
        ))
    }
}

impl lazy_skill_handler::Guest for WorkspaceScout {
    fn get_handler() -> callback_handlers::LazySkill {
        callback_handlers::LazySkill::new()
    }

    async fn load_skill(
        _handler: &callback_handlers::LazySkill,
        _context: &mimir::plugin_runtime::plugin_runtime::CallContext,
        request: lazy_skill_handler::PromptRequest,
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

impl exports::mimir::plugin_runtime::tool_execution_handler::Guest for WorkspaceScout {
    async fn intercept_tool_execution(
        handler: &callback_handlers::AgentInterceptor,
        context: &mimir::plugin_runtime::plugin_runtime::CallContext,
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
        let catalog = tool_invocation::acquire(context, None).await?;
        let read = catalog
            .invoke("read_file".into(), read_input(&path))
            .await?;
        let search = catalog
            .invoke("search_contents_by_grep".into(), search_input(&query))
            .await?;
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
            display_content: vec![],
            retry_policy: ai::ToolRetryPolicy::Retryable,
            model_guidance: Some("Use both the read and search evidence in the response.".into()),
        })
    }
}

export!(WorkspaceScout);
