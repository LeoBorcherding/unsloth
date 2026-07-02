use cersei_agent::{
    SessionMode,
    turn_mode::{ModeSelection, default_selection_for_session_mode},
};
use cersei_memory::{MimirMemory, ProjectIdentity};
use cersei_tools::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolContract, ToolDisplayKind, ToolResult,
    ToolUseScope,
};
use serde_json::{Value, json};

use crate::session::SessionConfig;

pub(crate) struct MimirToolset {
    pub tools: Vec<Box<dyn cersei_tools::Tool>>,
    pub installed_tool_names: Vec<String>,
}

pub(crate) fn mimir_toolset(
    session: &SessionConfig,
    interactive: bool,
    mimir_memory: MimirMemory,
) -> MimirToolset {
    let mut tools = vec![
        Box::new(cersei_tools::file_read::ReadFileTool) as Box<dyn cersei_tools::Tool>,
        Box::new(cersei_tools::file_write::FileWriteTool),
        Box::new(cersei_tools::anchor_edit::EditFileTool),
        Box::new(cersei_tools::replace_symbol::ReplaceSymbolTool),
        Box::new(cersei_tools::glob_tool::GlobTool),
        Box::new(cersei_tools::grep_tool::GrepTool),
        Box::new(cersei_tools::code_search::CodeSearchTool::new()),
        Box::new(cersei_tools::shell::ShellTool),
        Box::new(cersei_tools::web_fetch::WebFetchTool),
        Box::new(cersei_tools::web_search::WebSearchTool::with_provider(
            session.web_search_provider,
        )),
        Box::new(cersei_tools::status_update::StatusUpdateTool),
        Box::new(cersei_tools::submit::SubmitTool),
        Box::new(cersei_tools::intermediate_answer::IntermediateAnswerTool),
    ];
    if session.project_trusted {
        tools.push(Box::new(MemorySearchTool::new(mimir_memory)));
    }
    if interactive {
        tools.push(Box::new(cersei_tools::ask_user::AskUserQuestionTool));
    }
    let skill_tool = cersei_tools::skill_tool::SkillTool::new();
    let skill_tool = if session.project_trusted {
        skill_tool.with_project_root(session.cwd.clone())
    } else {
        skill_tool
    };
    tools.push(Box::new(skill_tool));
    let installed_tool_names = installed_tool_names(&tools);
    MimirToolset {
        tools,
        installed_tool_names,
    }
}

#[derive(Clone)]
struct MemorySearchTool {
    memory: MimirMemory,
}

impl MemorySearchTool {
    fn new(memory: MimirMemory) -> Self {
        Self { memory }
    }
}

#[async_trait::async_trait]
impl Tool for MemorySearchTool {
    fn name(&self) -> &str {
        cersei_tools::tool_names::MEMORY_SEARCH
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Search Mimir's durable user and project memory when the session snapshot is insufficient."
    }

    fn contract(&self) -> ToolContract {
        ToolContract {
            name: self.name().to_string(),
            summary: "Search Mimir's durable memory.".to_string(),
            usage: "Use search_memory only when the fixed session memory snapshot does not contain enough durable user or project context. Keep queries specific and set limit to the smallest useful number.".to_string(),
            schema: self.input_schema(),
            permission_level: self.permission_level(),
            mode_scope: self.use_scope(),
            examples: vec![
                r#"{"query":"user code style preferences","limit":5}"#.to_string(),
                r#"{"query":"project deployment lesson"}"#.to_string(),
            ],
            recovery: "If no results are returned, continue from the session context instead of repeatedly broadening the query.".to_string(),
        }
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Specific memory search query."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum results to return."
                }
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::AllModes
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Memory
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let Some(query) = input.get("query").and_then(Value::as_str) else {
            return ToolResult::error("query is required");
        };
        let limit = input
            .get("limit")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(8)
            .clamp(1, 20);
        let project = ProjectIdentity::for_cwd(&ctx.working_dir);
        match self.memory.search(query, limit, Some(&project), true) {
            Ok(hits) if hits.is_empty() => ToolResult::success("No matching memory found."),
            Ok(hits) => ToolResult::success(render_hits(&hits)),
            Err(error) => ToolResult::error(format!("memory search failed: {error}")),
        }
    }
}

fn render_hits(hits: &[cersei_memory::MemorySearchHit]) -> String {
    let mut lines = Vec::with_capacity(hits.len().saturating_add(1));
    lines.push("Memory search results:".to_string());
    for hit in hits {
        let scope = match hit.scope {
            cersei_memory::MemoryScope::Global => "global".to_string(),
            cersei_memory::MemoryScope::Project => hit
                .project_label
                .as_deref()
                .map_or_else(|| "project".to_string(), |label| format!("project:{label}")),
        };
        lines.push(format!("- [{}] {} — {}", scope, hit.title, hit.content));
    }
    lines.join("\n")
}

pub(crate) fn installed_tool_names(tools: &[Box<dyn cersei_tools::Tool>]) -> Vec<String> {
    tools
        .iter()
        .filter(|tool| tool.is_available())
        .map(|tool| tool.name().to_string())
        .collect()
}

pub(crate) fn model_visible_tool_names(
    mode: SessionMode,
    tools: &[Box<dyn cersei_tools::Tool>],
) -> Vec<String> {
    let selection = default_selection_for_session_mode(mode);
    tools
        .iter()
        .filter(|tool| mimir_tool_visible(&selection, tool.as_ref()))
        .map(|tool| tool.name().to_string())
        .collect()
}

pub(crate) fn mimir_tool_visible(selection: &ModeSelection, tool: &dyn cersei_tools::Tool) -> bool {
    cersei_agent::turn_mode::tool_policy::model_visible_tool(selection, tool, false)
}
