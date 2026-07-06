use std::fmt::Write as _;

use async_trait::async_trait;
use cersei_memory::{
    DailyLogRequest, MemoryRetrievalHit, MemoryScope, MemoryWriteOutcome, MemoryWriteRequest,
    MimirMemory, ProjectIdentity,
};
use cersei_tools::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolContract, ToolDisplayKind,
    ToolDisplayLabels, ToolPresentation, ToolResult, ToolRetryPolicy,
};
use serde::Deserialize;
use serde_json::Value;

fn explicit_memory_contract<T: Tool + ?Sized>(
    tool: &T,
    summary: impl Into<String>,
    usage: impl Into<String>,
    examples: &[&str],
    recovery: impl Into<String>,
) -> ToolContract {
    ToolContract {
        name: tool.name().to_string(),
        summary: summary.into(),
        usage: usage.into(),
        schema: tool.input_schema(),
        permission_level: tool.permission_level(),
        mode_scope: tool.use_scope(),
        examples: examples
            .iter()
            .map(|example| (*example).to_string())
            .collect(),
        recovery: recovery.into(),
    }
}

const DEFAULT_READ_MAX_CHARS: usize = 12_000;
const MAX_READ_CHARS: usize = 32_000;
const DEFAULT_SEARCH_LIMIT: usize = 10;
const MAX_SEARCH_LIMIT: usize = 50;

#[derive(Clone)]
pub(crate) struct MemoryWriteTool {
    memory: MimirMemory,
    project_trusted: bool,
}

impl MemoryWriteTool {
    pub(crate) const fn new(memory: MimirMemory, project_trusted: bool) -> Self {
        Self {
            memory,
            project_trusted,
        }
    }
}

#[derive(Clone)]
pub(crate) struct MemoryReadTool {
    memory: MimirMemory,
    project_trusted: bool,
}

impl MemoryReadTool {
    pub(crate) const fn new(memory: MimirMemory, project_trusted: bool) -> Self {
        Self {
            memory,
            project_trusted,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum MemoryWriteTarget {
    LongTerm,
    Daily,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum MemoryScopeInput {
    Global,
    Project,
}

impl MemoryScopeInput {
    const fn into_scope(self) -> MemoryScope {
        match self {
            Self::Global => MemoryScope::Global,
            Self::Project => MemoryScope::Project,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryWriteInput {
    target: MemoryWriteTarget,
    content: String,
    key: Option<String>,
    scope: Option<MemoryScopeInput>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum MemoryReadAction {
    Status,
    LongTerm,
    Daily,
    ListDaily,
    Search,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryReadInput {
    action: MemoryReadAction,
    query: Option<String>,
    date: Option<String>,
    limit: Option<usize>,
    max_chars: Option<usize>,
}

#[async_trait]
impl Tool for MemoryWriteTool {
    fn name(&self) -> &str {
        cersei_tools::tool_names::MEMORY_WRITE
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Wrote memory")
                .error("Memory write failed"),
        )
    }

    fn description(&self) -> &'static str {
        "Write Mimir memory to long-term MEMORY.md or today's daily log."
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "target": {
                    "type": "string",
                    "enum": ["long_term", "daily"],
                    "description": "Write durable facts to long_term or an episodic entry to today's daily log."
                },
                "content": {
                    "type": "string",
                    "description": "Curated memory text to store. Do not dump raw transcripts or tool output."
                },
                "key": {
                    "type": "string",
                    "description": "Required for long_term writes; use a stable dotted key such as user.preference.editor. Optional for daily."
                },
                "scope": {
                    "type": "string",
                    "enum": ["project", "global"],
                    "description": "Long-term visibility scope. Defaults to project. Use global only for cross-project user preferences."
                }
            },
            "required": ["target", "content"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Write
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Memory
    }

    fn is_available(&self) -> bool {
        self.project_trusted
    }

    fn contract(&self) -> ToolContract {
        explicit_memory_contract(
            self,
            "Write Mimir memory.",
            "Use memory_write when the user explicitly asks you to remember something or when you need to record a curated daily handoff. target=long_term writes MEMORY.md and requires key; target=daily appends today's daily/YYYY-MM-DD.md. Keep entries concise, factual, and privacy-safe; never store raw transcripts, secrets, or large tool output.",
            &[
                r#"{"target":"long_term","key":"user.preference.editor","scope":"global","content":"User prefers Helix for Rust editing."}"#,
                r#"{"target":"daily","content":"Finished wiring memory_write and memory_read tools for the memory overhaul."}"#,
            ],
            "If a long_term write is rejected, provide a non-empty key, choose scope project or global, and remove secrets or raw transcript text. If the project is untrusted, ask the user to trust the project before using memory.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        if !self.project_trusted {
            return ToolResult::error("Memory tools are unavailable for untrusted projects.")
                .with_retry_policy(ToolRetryPolicy::PolicyDenied);
        }

        let input = match serde_json::from_value::<MemoryWriteInput>(input) {
            Ok(input) => input,
            Err(error) => {
                return ToolResult::error(format!("Invalid memory_write input: {error}"))
                    .with_retry_policy(ToolRetryPolicy::ContractRejected);
            }
        };

        let project = ProjectIdentity::for_cwd(&ctx.working_dir);
        match input.target {
            MemoryWriteTarget::LongTerm => self.write_long_term(input, project, &ctx.session_id),
            MemoryWriteTarget::Daily => self.write_daily(input, project, &ctx.session_id),
        }
    }
}

impl MemoryWriteTool {
    fn write_long_term(
        &self,
        input: MemoryWriteInput,
        project: ProjectIdentity,
        session_id: &str,
    ) -> ToolResult {
        let Some(key) = input
            .key
            .as_deref()
            .map(str::trim)
            .filter(|key| !key.is_empty())
        else {
            return ToolResult::error("memory_write target=long_term requires a non-empty key.")
                .with_retry_policy(ToolRetryPolicy::ContractRejected);
        };
        let scope = input
            .scope
            .unwrap_or(MemoryScopeInput::Project)
            .into_scope();
        let request_project = matches!(scope, MemoryScope::Project).then_some(project);
        let request = MemoryWriteRequest::user(
            key,
            input.content,
            scope,
            request_project,
            Some(session_id.to_string()),
        );

        match self.memory.write_memory(request) {
            Ok(MemoryWriteOutcome::Created { id }) => {
                ToolResult::success(format!("Wrote long-term memory `{key}` with id `{id}`."))
                    .with_metadata(serde_json::json!({
                        "target": "long_term",
                        "id": id,
                        "key": key,
                        "scope": scope.as_str(),
                    }))
            }
            Ok(MemoryWriteOutcome::Rejected { reason }) => {
                ToolResult::error(format!("Memory write rejected: {reason}"))
                    .with_retry_policy(ToolRetryPolicy::ContractRejected)
            }
            Err(error) => ToolResult::error(format!("Memory write failed: {error}")),
        }
    }

    fn write_daily(
        &self,
        input: MemoryWriteInput,
        project: ProjectIdentity,
        session_id: &str,
    ) -> ToolResult {
        let key = input.key.and_then(|key| {
            let key = key.trim().to_string();
            (!key.is_empty()).then_some(key)
        });
        let mut request =
            DailyLogRequest::user(input.content, Some(project), Some(session_id.to_string()));
        if key.is_some() {
            request.key = key;
        }

        match self.memory.append_daily_log(request, self.project_trusted) {
            Ok(count) if count > 0 => ToolResult::success("Appended today's daily memory log.")
                .with_metadata(serde_json::json!({"target": "daily", "entries": count})),
            Ok(_) => ToolResult::error(
                "Daily memory write was skipped because the project is untrusted.",
            )
            .with_retry_policy(ToolRetryPolicy::PolicyDenied),
            Err(error) => ToolResult::error(format!("Daily memory write failed: {error}")),
        }
    }
}

#[async_trait]
impl Tool for MemoryReadTool {
    fn name(&self) -> &str {
        cersei_tools::tool_names::MEMORY_READ
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Read memory")
                .error("Memory read failed")
                .empty("No memory found")
                .no_matches("No memory matches"),
        )
    }

    fn description(&self) -> &'static str {
        "Read Mimir memory status, long-term memory, daily logs, or search results."
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "long_term", "daily", "list_daily", "search"],
                    "description": "Memory read operation to perform."
                },
                "query": {
                    "type": "string",
                    "description": "Required for action=search."
                },
                "date": {
                    "type": "string",
                    "description": "Optional YYYY-MM-DD for action=daily; defaults to today."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": "Search result limit, default 10."
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 200,
                    "maximum": 32000,
                    "description": "Maximum characters returned for long_term or daily reads."
                }
            },
            "required": ["action"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Memory
    }

    fn is_available(&self) -> bool {
        self.project_trusted
    }

    fn contract(&self) -> ToolContract {
        explicit_memory_contract(
            self,
            "Read Mimir memory.",
            "Use memory_read to inspect the authoritative latest memory files when the stable prompt snapshot may be stale, to list daily logs, or to search remembered facts. Reads are project-trust aware and include only global plus matching-project entries.",
            &[
                r#"{"action":"status"}"#,
                r#"{"action":"search","query":"editor preference","limit":5}"#,
                r#"{"action":"daily","date":"2026-07-06","max_chars":8000}"#,
            ],
            "If search has no matches, try fewer or broader keywords. If a date is rejected, use YYYY-MM-DD. If the project is untrusted, ask the user to trust the project before using memory.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        if !self.project_trusted {
            return ToolResult::error("Memory tools are unavailable for untrusted projects.")
                .with_retry_policy(ToolRetryPolicy::PolicyDenied);
        }

        let input = match serde_json::from_value::<MemoryReadInput>(input) {
            Ok(input) => input,
            Err(error) => {
                return ToolResult::error(format!("Invalid memory_read input: {error}"))
                    .with_retry_policy(ToolRetryPolicy::ContractRejected);
            }
        };

        let project = ProjectIdentity::for_cwd(&ctx.working_dir);
        match input.action {
            MemoryReadAction::Status => self.read_status(),
            MemoryReadAction::LongTerm => self.read_long_term(&project, input.max_chars),
            MemoryReadAction::Daily => {
                self.read_daily(&project, input.date.as_deref(), input.max_chars)
            }
            MemoryReadAction::ListDaily => self.list_daily(),
            MemoryReadAction::Search => self.search(&project, input.query.as_deref(), input.limit),
        }
    }
}

impl MemoryReadTool {
    fn read_status(&self) -> ToolResult {
        match self.memory.stats() {
            Ok(stats) => ToolResult::success(format!(
                "Memory status:\n- long_term_blocks: {}\n- daily_blocks: {}",
                stats.long_term_blocks, stats.daily_blocks
            ))
            .with_metadata(serde_json::json!({
                "long_term_blocks": stats.long_term_blocks,
                "daily_blocks": stats.daily_blocks,
            })),
            Err(error) => ToolResult::error(format!("Memory status failed: {error}")),
        }
    }

    fn read_long_term(&self, project: &ProjectIdentity, max_chars: Option<usize>) -> ToolResult {
        match self.memory.read_long_term(Some(project), true) {
            Ok(text) if text.trim().is_empty() => {
                ToolResult::success("No visible long-term memory.")
            }
            Ok(text) => ToolResult::success(limit_text(&text, read_limit(max_chars))),
            Err(error) => ToolResult::error(format!("Long-term memory read failed: {error}")),
        }
    }

    fn read_daily(
        &self,
        project: &ProjectIdentity,
        date: Option<&str>,
        max_chars: Option<usize>,
    ) -> ToolResult {
        match self.memory.read_daily_log(date, Some(project), true) {
            Ok(Some(text)) => ToolResult::success(limit_text(&text, read_limit(max_chars))),
            Ok(None) => ToolResult::success("No visible daily memory log for that date."),
            Err(error) => ToolResult::error(format!("Daily memory read failed: {error}")),
        }
    }

    fn list_daily(&self) -> ToolResult {
        match self.memory.list_daily_logs() {
            Ok(dates) if dates.is_empty() => ToolResult::success("No daily memory logs found."),
            Ok(dates) => {
                ToolResult::success(format!("Daily memory logs:\n- {}", dates.join("\n- ")))
                    .with_metadata(serde_json::json!({"dates": dates}))
            }
            Err(error) => ToolResult::error(format!("Daily memory list failed: {error}")),
        }
    }

    fn search(
        &self,
        project: &ProjectIdentity,
        query: Option<&str>,
        limit: Option<usize>,
    ) -> ToolResult {
        let Some(query) = query.map(str::trim).filter(|query| !query.is_empty()) else {
            return ToolResult::error("memory_read action=search requires a non-empty query.")
                .with_retry_policy(ToolRetryPolicy::ContractRejected);
        };
        let limit = limit
            .unwrap_or(DEFAULT_SEARCH_LIMIT)
            .clamp(1, MAX_SEARCH_LIMIT);
        match self.memory.search(query, limit, Some(project), true) {
            Ok(hits) if hits.is_empty() => ToolResult::success("No memory matches found."),
            Ok(hits) => ToolResult::success(render_hits(&hits)),
            Err(error) => ToolResult::error(format!("Memory search failed: {error}")),
        }
    }
}

fn read_limit(max_chars: Option<usize>) -> usize {
    max_chars
        .unwrap_or(DEFAULT_READ_MAX_CHARS)
        .clamp(200, MAX_READ_CHARS)
}

fn limit_text(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let suffix = "\n\n[Truncated]";
    let keep = max_chars.saturating_sub(suffix.chars().count());
    let mut truncated = text.chars().take(keep).collect::<String>();
    truncated.push_str(suffix);
    truncated
}

fn render_hits(hits: &[MemoryRetrievalHit]) -> String {
    let mut text = format!("Found {} memory match(es):", hits.len());
    for (index, hit) in hits.iter().enumerate() {
        let _ = write!(
            text,
            "\n\n{}. {}\nsource: {}\nscope: {}\norigin: {}\n{}",
            index + 1,
            hit.title,
            hit.source_path,
            hit.scope.as_str(),
            hit.origin.as_str(),
            hit.content.trim()
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cersei_tools::{
        Extensions, ToolContext, ToolRuntimeState, permissions::AllowAll, tasks::TaskStore,
    };
    use serde_json::json;

    use super::*;

    fn tool_context(cwd: &std::path::Path) -> ToolContext {
        ToolContext {
            working_dir: cwd.to_path_buf(),
            session_id: "session-a".to_string(),
            permission_scope_id: "scope-a".to_string(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            permissions: Arc::new(AllowAll),
            task_store: TaskStore::new(),
            tool_runtime: ToolRuntimeState::new(),
            mcp_manager: None,
            extensions: Extensions::default(),
        }
    }

    #[tokio::test]
    async fn memory_write_and_read_cover_long_term_and_daily() {
        let temp = tempfile::tempdir().expect("tempdir");
        let memory = MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        let ctx = tool_context(temp.path());
        let write = MemoryWriteTool::new(memory.clone(), true);
        let read = MemoryReadTool::new(memory, true);

        let long_term = write
            .execute(
                json!({
                    "target": "long_term",
                    "key": "project.decision.memory_tools",
                    "scope": "project",
                    "content": "Use exactly memory_write and memory_read for model memory."
                }),
                &ctx,
            )
            .await;
        assert!(!long_term.is_error, "{}", long_term.content);

        let daily = write
            .execute(
                json!({
                    "target": "daily",
                    "content": "Installed product-owned memory tools."
                }),
                &ctx,
            )
            .await;
        assert!(!daily.is_error, "{}", daily.content);

        let search = read
            .execute(json!({"action": "search", "query": "model memory"}), &ctx)
            .await;
        assert!(!search.is_error, "{}", search.content);
        assert!(search.content.contains("memory_write and memory_read"));

        let today = read.execute(json!({"action": "daily"}), &ctx).await;
        assert!(!today.is_error, "{}", today.content);
        assert!(
            today
                .content
                .contains("Installed product-owned memory tools")
        );
    }

    #[tokio::test]
    async fn memory_tools_reject_untrusted_projects() {
        let temp = tempfile::tempdir().expect("tempdir");
        let memory = MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        let ctx = tool_context(temp.path());
        let write = MemoryWriteTool::new(memory.clone(), false);
        let read = MemoryReadTool::new(memory, false);

        assert!(!write.is_available());
        assert!(!read.is_available());
        assert!(
            write
                .execute(json!({"target": "daily", "content": "hidden"}), &ctx)
                .await
                .is_error
        );
        assert!(
            read.execute(json!({"action": "status"}), &ctx)
                .await
                .is_error
        );
    }
}
