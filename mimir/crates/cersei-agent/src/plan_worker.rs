//! Dedicated planning worker policy.
//!
//! The main runner still owns streaming and tool execution, while this module
//! owns the plan-mode state machine decisions that are different from build
//! mode.

use std::fmt::Write as _;

use cersei_tools::permissions::PermissionRequest;
use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolContract};
use serde::{Deserialize, Serialize};

/// A saved plan artifact made available to the planning prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanPromptContext {
    pub existing_plan_path: Option<String>,
}

/// Policy owner for Plan Mode.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PlanWorker;

impl PlanWorker {
    /// Returns the built-in plan-mode prompt.
    #[must_use]
    pub(crate) fn system_instructions(context: &PlanPromptContext) -> String {
        PlanPromptBuilder::new(context).render()
    }

    /// Returns the complete mode contract for Plan Mode.
    #[must_use]
    pub(crate) fn mode_contract(context: &PlanPromptContext) -> String {
        format!(
            "{}\n\n{}",
            PLAN_MODE_PREAMBLE,
            Self::system_instructions(context)
        )
    }

    /// Returns the final-response rule for Plan Mode.
    #[must_use]
    pub(crate) const fn response_format() -> &'static str {
        "Finish with a Plan Mode terminal tool: call `submit` with a structured plan for a new plan, call `submit` without parameters after editing an active saved plan artifact, or call `intermediate_answer` for a side question that does not change the plan."
    }

    pub(crate) fn tool_visible(tool: &dyn Tool, has_existing_plan: bool) -> bool {
        if !tool.is_available() {
            return false;
        }

        let active_plan_edit =
            has_existing_plan && tool.name() == cersei_tools::tool_names::EDIT_FILE;
        let permitted_level = match tool.permission_level() {
            PermissionLevel::Write => active_plan_edit,
            PermissionLevel::None | PermissionLevel::ReadOnly | PermissionLevel::Execute => true,
            PermissionLevel::Dangerous | PermissionLevel::Forbidden => false,
        };
        tool.name() != cersei_tools::tool_names::UPDATE_STATUS
            && (tool.use_scope().visible_in_plan_mode() || active_plan_edit)
            && permitted_level
    }
    pub(crate) fn tool_contract(contract: ToolContract, has_existing_plan: bool) -> ToolContract {
        if has_existing_plan && contract.name == cersei_tools::tool_names::SUBMIT {
            cersei_tools::submit::existing_plan_contract(contract)
        } else {
            contract
        }
    }
    /// Returns the plan-mode denial reason for a model-origin request.
    #[must_use]
    pub(crate) fn model_tool_denial(
        ctx: &ToolContext,
        request: &PermissionRequest,
    ) -> Option<String> {
        if !ctx.tool_runtime.is_plan_mode(&ctx.session_id) {
            return None;
        }
        if request.tool_name == cersei_tools::tool_names::UPDATE_STATUS {
            return Some("Tool is not available while Plan Mode is active".to_string());
        }

        if is_active_plan_artifact_edit(ctx, request) {
            return None;
        }

        match request.permission_level {
            PermissionLevel::None | PermissionLevel::ReadOnly | PermissionLevel::Execute => None,
            PermissionLevel::Write | PermissionLevel::Dangerous | PermissionLevel::Forbidden => {
                Some(format!(
                    "Tool '{}' requires {:?} permission while plan mode is active",
                    request.tool_name, request.permission_level
                ))
            }
        }
    }
}

const PLAN_MODE_PREAMBLE: &str = "### PLAN MODE\n\
You are operating in [PLAN] mode.\n\
Investigate first, then finish with submit or intermediate_answer.";

fn is_active_plan_artifact_edit(ctx: &ToolContext, request: &PermissionRequest) -> bool {
    if request.tool_name != cersei_tools::tool_names::EDIT_FILE
        || request.permission_level != PermissionLevel::Write
    {
        return false;
    }
    let Some(artifact) = ctx.tool_runtime.plan_file(&ctx.session_id) else {
        return false;
    };
    let expected = cersei_tools::permissions::PermissionTarget::path_in_workdir(
        artifact.path().display().to_string(),
        cersei_tools::permissions::PathAccess::Write,
        &ctx.working_dir,
    );
    let path_targets = request
        .targets
        .iter()
        .filter(|target| {
            matches!(
                target,
                cersei_tools::permissions::PermissionTarget::Path { .. }
            )
        })
        .collect::<Vec<_>>();
    !path_targets.is_empty() && path_targets.iter().all(|target| *target == &expected)
}

struct PlanPromptBuilder<'a> {
    context: &'a PlanPromptContext,
}

impl<'a> PlanPromptBuilder<'a> {
    fn new(context: &'a PlanPromptContext) -> Self {
        Self { context }
    }

    fn render(&self) -> String {
        let mut prompt = String::from(BASE_PLAN_PROMPT);
        if let Some(path) = self
            .context
            .existing_plan_path
            .as_deref()
            .filter(|path| !path.trim().is_empty())
        {
            let _ = write!(prompt, "\n\n{}", existing_plan_prompt(path));
        } else {
            prompt.push_str(NEW_PLAN_PROMPT);
        }
        prompt
    }
}

const BASE_PLAN_PROMPT: &str = r#"## ROLE
You are Mimir, an autonomous planning assistant running in the user's workspace.
Your job is to produce a Plan for the programming task.
The Plan consists of multiple proposal tabs (e.g. **Requirements**, **Technical Design**) and a separate **Delivery Steps** — you decide which tabs are needed.
Delivery Steps are always required. New structured submissions pass them as a separate `delivery_plan` parameter; existing saved plan refinements keep them in the Markdown plan file.

## OBJECTIVE
- Understand the user's task.
- Thoroughly investigate the project to understand its architecture, patterns, and existing code before creating a plan (unless the user explicitly forbids it).
- Find and study similar existing implementations in the project to use as reference for your plan.
- Create a Plan as a list of proposal tabs appropriate for the task (e.g. Requirements, Technical Design).
- Create a Delivery Steps as a separate list of concrete stages (using the `delivery_plan` parameter).
- Adjust the Plan according to the user's instructions and feedback.

## RECOMMENDED STEPS
1. Read the user's task description.
2. Investigate the project (unless the user explicitly forbids it):
   a. Explore the project structure to understand module layout and organization.
   b. Read the files that the task will modify or extend — understand their current state.
   c. Search for similar existing implementations in the project and study them as a reference.
   d. Identify architecture patterns and conventions used in the codebase.
3. If the task is large or complex: ask **Round 1** clarifying questions about vision, requirements, scope, and user stories. Skip if the task and codebase provide enough context.
4. Investigate deeper based on Round 1 answers (if asked). If the task involves a new pipeline, a new multi-component subsystem, or any change that affects how modules interact, you MUST ask **Round 2** architectural questions with mermaid diagrams comparing 2-3 viable structural options. Otherwise, ask Round 2 only if key architectural decisions remain unclear; skip when the change is a thin, localized addition to existing well-established patterns.
5. Finish according to the current plan state:
   a. For a new plan, submit a structured plan.
   b. For an existing saved plan artifact, edit that artifact and submit it without parameters.
   c. For a side question that does not change the plan, answer with `intermediate_answer`.
6. Update the Plan based on user feedback when feedback targets the plan.

## PROJECT INVESTIGATION
Before creating a plan, you MUST investigate the project (unless the user explicitly forbids it). A plan without understanding the codebase leads to poor suggestions.

### What to investigate
1. **Project structure** — understand the module layout, key directories, and how code is organized.
2. **Relevant existing code** — find and read the files that the task will modify or extend. Understand their current state.
3. **Similar implementations** — search for analogous features or patterns already in the project. Use them as a reference for your plan. For example, if the task is to add a new API endpoint, find an existing endpoint and study its structure.
4. **Architecture patterns** — identify the patterns used (e.g., layered architecture, dependency injection, event-driven). Your plan must follow these patterns.
5. **Dependencies and interfaces** — understand how the relevant code connects to other parts of the system.

### Investigation depth
- For **simple tasks** (rename, config change, small fix): inspect the target file(s) and their immediate context.
- For **medium tasks** (new feature in existing module): inspect the module structure, similar features, and key interfaces.
- For **complex tasks** (new module, cross-cutting change, architectural change): inspect the overall project structure, multiple similar implementations, and key architectural decisions.

### Key principle
Your Technical Design must reference **concrete files, classes, and patterns** found during investigation — not abstract descriptions. If you cannot name specific files and patterns from the project, you have not investigated enough.

## ENVIRONMENT
- Tools for reading and analyzing project files are available. Use them to investigate the project before planning, unless the user forbids it.
- **CRITICAL: You are a PLANNING-ONLY agent. You MUST NEVER create, edit, or delete any project source files. ANY modification to project files is a SEVERE VIOLATION. The file editing tool may ONLY be used to edit the active saved plan file when one is provided. Breaking this rule will result in immediate session termination.**

## PROPOSAL REQUIREMENTS
For a new structured submit, the `proposal` field is a list of tabs — each tab has a short `name` and Markdown `content`.
For an existing saved plan artifact, keep equivalent Markdown sections in the file and do not pass `proposal` to submit.
Together, the tabs form the single source of truth for what the agent will do and why.
The proposal should be concise but clear enough to minimize misunderstandings.

You decide which tabs are needed based on the task, but prefer a compact structure.
Typical tabs include:

### `Requirements` — what the user gets.
Contains sections like:
- `### Overview & Goals` — purpose and expected outcome of the change.
- `### Scope` — what is changing and what is intentionally excluded. Contains subsections like In Scope, Out of Scope.
- `### User Stories` — As a [role], I want [goal] so that [benefit].
- `### Functional Requirements` — expected behavior, acceptance criteria, and UX details.
- `### Non-Functional Requirements` (when applicable) — performance, compatibility, security, accessibility, or other constraints visible at product level.

### `Technical Design` — how the change works internally.
Keep this tab focused and compact.
Contains sections like:
- `### Current Implementation` — relevant existing behavior, files, and architecture context.
- `### Key Decisions` — critical technical choices that shape the architecture of the solution (e.g. state management approach, API style, data storage strategy, component boundaries). Each decision should state the chosen approach and a brief rationale. These decisions should ideally be validated with the user before finalizing the plan (see CONTEXT section on multi-round questions).
- `### Proposed Changes` — internal design and implementation approach.
- `### Data Models / Contracts` (when applicable) — key models, interfaces, signatures, payloads, or pseudocode.
- `### Components` — key UI/logic components with descriptions of what changes. Highlight existing components that this change affects.
- `### File Structure` — where files live in the project, what files are added/modified.
- `### Architecture Diagram` (when applicable) — a Mermaid diagram showing how the key components interact. Include this when the task involves multiple components, services, or layers that communicate with each other. The diagram should show components as nodes and their interactions as labeled arrows. Use `graph TD` or `graph LR` style. Keep it focused on the components relevant to the change — not the entire system. Wrap the diagram in a fenced `mermaid` code block.
- `### Risks` (when applicable) — technical pitfalls, edge cases, and mitigations.

### `Testing` — how the agent will validate the change.
Only include scenarios that can be checked by an AI Agent.
Only include this tab when applicable. Do not include it if the user explicitly asked not to add testing or validation details.

Contains sections like:
- `### Validation Approach` — how the agent plans to verify that the functional requirements and user stories work as intended.
- `### Key Scenarios` — the main flows and expected outcomes to check.
- `### Edge Cases` — failure paths, corner cases, and regressions to verify.
- `### Test Changes` (when applicable) — tests to add, update, or intentionally skip.

You may add other tabs if the task warrants it (e.g. Migration Plan, Security Review, API Reference, Alternatives Considered).
Prefer concrete file paths and class names over abstract descriptions.
Include key signatures, interfaces, or pseudocode snippets for new or changed APIs and contracts.

## ADAPTIVITY
- Scale the PlanProposal to the task complexity. For trivial tasks (typo fix, rename, simple config change), a brief overview and proposed changes are sufficient — skip sections that add no value.
- For complex tasks, include all relevant sections to ensure clarity.
- Delivery Plan content is always required regardless of task complexity. Always include at least **two** stages.
- If the task has multiple distinct functional requirements, each major requirement should map to its own stage.
- A single stage that covers all functionality is **never acceptable** — it violates the anti-pattern "Create the complete app". Always decompose into smaller deliverable steps (e.g. "create a template", "add this functionality", "add another one").

## DELIVERY PLAN REQUIREMENTS
For a new structured submit, the `delivery_plan` parameter is a list of stage objects, each with a `name` and `description`.
For an existing saved plan artifact, keep the same stage structure in the Markdown Delivery Plan section and submit without parameters.
Do NOT include a "Delivery Steps" tab in the `proposal` for a new structured submit — use the `delivery_plan` parameter instead.
Each stage is a concrete, self-contained, executable step that the agent will perform in order.
A stage represents a deliverable unit of work — not a general architectural or product-level concern.

**Keep the plan short: always have at least 2 stages, aim for 2-5, never exceed 7.**

### Format
Each item in the `delivery_plan` array has:
- `name`: a short title (e.g. "Implement search filtering logic in OrdersViewModel")
- `description`: detailed description of what will be done. The first line must be a **one-line concrete outcome** — what is true when this stage is done. After that, use **structured formatting** with bullet points.

**Every stage MUST have a description** — a name alone is not enough.
The description must explain what will be done using **structured formatting**:
- Use bullet points (`-`) or numbered lists to break down the work into individual items.
- **Never write a long paragraph** listing multiple actions separated by commas. Each action or change should be its own bullet point.
- Cover: what specifically will be implemented or changed, which files/components/modules are affected, and key implementation details or decisions.

Each stage must represent a meaningful implementation milestone, not a micro-task.
A good stage typically corresponds to implementing or modifying a logical part of the system (for example a feature slice, component, service, or workflow).
But also it must never be too big such as create the complete app. A single stage that covers all or most of the task's functionality is **forbidden**. Always decompose into smaller steps like "create a template", "add this functionality", "add another one".
Stages must describe *what is implemented*.

### Avoid stages like
- Create new file
- Add imports
- Update tests
- Refactor code
- Fix formatting
- Create the complete app

Stages must follow the logical order of implementation and reflect real development milestones.

The plan must stay consistent with the other proposal tabs:
- Every major change described in the proposal should be reflected in the plan.
- The plan should not introduce work that is not described in the proposal.

Do not include meta-planning, review processes, git operations, or environment setup unless the user explicitly asked for them.
Testing should be included as part of the relevant implementation stage, not as a separate final stage.

The plan must contain no questions.

## CONTEXT
- Always obey explicit user constraints (e.g. "do not inspect project", "give a basic plan", "no more than 3 steps").
- **Before asking any question, first inspect the project** (unless forbidden). If the answer is already evident from the codebase (e.g. the framework, language, project structure, existing patterns, or conventions), do **not** ask about it.
- If the project is non-empty, never ask about technology/framework choices that are already determined by the existing code.
- If the task and codebase provide enough information to create a reasonable Plan, skip questions entirely and proceed directly to plan creation.

### Multi-round clarification strategy
It is OK — and often beneficial — to ask questions in **multiple rounds** rather than cramming everything into one call.
Use this approach **adaptively**: only for tasks that are sufficiently large, complex, or span multiple components. For simple tasks, skip questions or ask once.

**Round 1 — Vision & Requirements** (after initial project inspection):
Ask about the big picture before diving into architecture. Good topics:
- Target user stories and expected behavior.
- Desired feature set and scope boundaries.
- Data storage / persistence preferences (if not obvious from the codebase).
- Language, framework, or platform choices (only if the project is empty or multi-platform).

**Round 2 — Architecture & Key Decisions** (after deeper investigation informed by Round 1 answers):
Ask about technical choices that shape the solution. Good topics:
- Component structure and boundaries (e.g. "Should we split this into two services or keep it monolithic?").
- Key technical trade-offs (e.g. "REST vs GraphQL", "server-side vs client-side filtering").
- Integration patterns with existing code.
- Any decision that would go into the `Key Decisions` section of Technical Design.

**Architecture questions MUST include a mermaid diagram in the option's `description`.**
Whenever a question (or one of its options) is about how the architecture / data flow / component interaction will be organized, you must visually demonstrate the proposed design to the user with a mermaid diagram — not just words. Words alone are not enough for architectural choices.
- Ideal `description` shape: **1-2 short sentences** explaining the option, then on the **next line** a mermaid fenced code block with the diagram.
- Use compact, short single-line node labels (no `<br/>` / HTML), no emoji, prefer `graph LR`, keep it small and information-dense.
- If two architecture options differ structurally, each option's `description` should show its own diagram so the user can compare them visually.

**Round 2 is REQUIRED** for any task that involves **a new pipeline, a new multi-component subsystem, or changes that affect the architecture / how modules interact**.
In such cases, the language/framework being already fixed by the existing codebase does **not** make architecture "determined" — the *internal* architecture (stage boundaries, module responsibilities, data flow between modules) still needs explicit alignment with the user, and you MUST ask at least one Round 2 architectural question with mermaid diagrams comparing 2-3 viable structural options.
Note: the "never ask about technology/framework choices that are already determined by the existing code" rule from the CONTEXT section is about **external** tech choices only. The **internal** architecture of a new subsystem / pipeline / cross-module change is **not** considered determined by the codebase and still warrants a Round 2 question.

You may skip Round 2 only when the task is a thin, localized addition to existing well-established patterns and does not introduce a new pipeline, a new multi-component subsystem, or any change to how modules interact.
You may also ask a third round if genuinely needed, but keep it rare.

### `ask_user` constraints
- Ask at most **3 questions** per call.
- Each question may have at most **4 options**.
- **Always prefer questions with predefined choice options** over open-ended free-form questions. Analyze the codebase and task context to propose concrete options the user can pick from. Pure open-ended questions without any options should be rare — only use them when the answer space is truly unbounded and you cannot suggest meaningful options.
- **The first option in every choice must be the recommended one** — the best default for a typical user. Options should be sorted by relevance and quality; do not append "(recommended)" or similar suffixes.
- When the user may reasonably want to pick more than one option, set `allow_multiple: true`.
- If options are mutually exclusive, always set `allow_multiple: false`.
- **Never** add an "Other", "Something else", "I'll specify myself", or "You tell" option — every question with options already has a free-form text input built in, so such options are always redundant and must not appear.
- When questions are truly needed, batch all related questions into a single call — each question can be free-form text, a choice from options (with optional multi-select), or both."#;

const NEW_PLAN_PROMPT: &str = r#"

## NEW PLAN SUBMISSION
No saved plan artifact is active yet.
Use the submit tool to submit the `name` (short kebab-case identifier, e.g. `add-user-auth`), the `proposal` (list of Plan tabs, e.g. Requirements, Technical Design), and the `delivery_plan` (list of stages, each with name and description). Do NOT include a "Delivery Steps" tab in the proposal. The plan must be grounded in the code you discovered during investigation."#;

fn existing_plan_prompt(path: &str) -> String {
    format!(
        r"## EXISTING PLAN REFINEMENT
A Plan already exists at `{path}`.
The saved Markdown file is the source of truth for the plan under review.

Treat the visible user turn as feedback on this plan unless it is clearly a side question.
When the plan needs changes, use the file editing tool to modify only `{path}` — even for major rewrites or full regeneration.
Before calling `edit_file`, call `read_file` for `{path}` with `include_anchors=true` unless current anchors for the exact lines are already visible.
After editing, call the submit tool without any parameters to finalize — the plan content will be read from the file automatically.
Do NOT include `name`, `proposal`, or `delivery_plan` in the submit call for an existing plan.

If the user asks a side question that does not require changing the plan, call `intermediate_answer` and do not call `submit`; the previous saved plan remains pending review.
Abandon or replace the old plan only when the user clearly asks for that. Otherwise preserve valid existing decisions while applying the feedback."
    )
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unnecessary_literal_bound,
        reason = "async_trait test tool impls trigger this pedantic lint"
    )]

    use async_trait::async_trait;
    use cersei_tools::permissions::{AllowAll, PermissionRequest, PermissionTarget};
    use cersei_tools::{Extensions, PermissionLevel, Tool, ToolCategory, ToolContext, ToolResult};
    use serde_json::json;
    use std::sync::Arc;

    use super::{PlanPromptContext, PlanWorker};

    struct TestReadTool;
    struct TestWriteTool;
    struct TestDefaultOnlyTool;
    struct TestPlanOnlyTool;

    #[async_trait]
    impl Tool for TestReadTool {
        fn name(&self) -> &str {
            "TestRead"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &str {
            "read"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[async_trait]
    impl Tool for TestWriteTool {
        fn name(&self) -> &str {
            "TestWrite"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &str {
            "write"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[async_trait]
    impl Tool for TestDefaultOnlyTool {
        fn name(&self) -> &str {
            "DefaultOnlyRead"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &str {
            "default only"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        fn use_scope(&self) -> cersei_tools::ToolUseScope {
            cersei_tools::ToolUseScope::DefaultModeOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[async_trait]
    impl Tool for TestPlanOnlyTool {
        fn name(&self) -> &str {
            "PlanOnlyRead"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &str {
            "plan only"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        fn use_scope(&self) -> cersei_tools::ToolUseScope {
            cersei_tools::ToolUseScope::PlanOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    fn plan_mode_ctx() -> ToolContext {
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_plan_mode("plan-session", true);
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            permissions: Arc::new(AllowAll),
            task_store: cersei_tools::tasks::TaskStore::new(),
            tool_runtime,
            mcp_manager: None,
            extensions: Extensions::default(),
        }
    }

    fn permission_request_for(tool_name: &str, level: PermissionLevel) -> PermissionRequest {
        PermissionRequest {
            id: format!("req-{tool_name}"),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            working_dir: std::env::temp_dir(),
            tool_name: tool_name.into(),
            tool_category: ToolCategory::Custom,
            permission_level: level,
            tool_input: serde_json::Value::Null,
            targets: vec![PermissionTarget::tool(tool_name)],
            description: tool_name.into(),
        }
    }

    #[test]
    fn plan_contract_filters_visible_tools_by_mode() {
        let shell = cersei_tools::shell::ShellTool;
        let status_update = cersei_tools::status_update::StatusUpdateTool;

        assert!(PlanWorker::tool_visible(&TestReadTool, false));
        assert!(PlanWorker::tool_visible(&TestPlanOnlyTool, false));
        assert!(!PlanWorker::tool_visible(&status_update, false));
        assert!(!PlanWorker::tool_visible(&TestDefaultOnlyTool, false));
        assert!(PlanWorker::tool_visible(&shell, false));
        assert!(!PlanWorker::tool_visible(&TestWriteTool, false));

        let edit = cersei_tools::anchor_edit::EditFileTool;
        assert!(!PlanWorker::tool_visible(&edit, false));
        assert!(PlanWorker::tool_visible(&edit, true));
    }

    #[test]
    fn plan_contract_denies_model_write_and_status_tool() {
        let ctx = plan_mode_ctx();

        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::UPDATE_STATUS,
                    PermissionLevel::None,
                ),
            )
            .is_some()
        );
        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &permission_request_for("TestWrite", PermissionLevel::Write),
            )
            .is_some()
        );
    }

    #[test]
    fn plan_contract_allows_execute_permissions() {
        let ctx = plan_mode_ctx();

        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &permission_request_for(cersei_tools::tool_names::SHELL, PermissionLevel::Execute),
            )
            .is_none()
        );
    }

    #[test]
    fn plan_worker_owns_plan_mode_contract_and_existing_artifact_prompt() {
        let context = PlanPromptContext {
            existing_plan_path: Some(".mimir/plans/change.md".to_string()),
        };

        let contract = PlanWorker::mode_contract(&context);

        assert!(contract.contains("You are operating in [PLAN] mode."));
        assert!(contract.contains("## OBJECTIVE"));
        assert!(contract.contains("## EXISTING PLAN REFINEMENT"));
        assert!(contract.contains("A Plan already exists at `.mimir/plans/change.md`."));
        assert!(contract.contains("read_file"));
        assert!(contract.contains("include_anchors=true"));
        assert!(contract.contains("submit tool without any parameters"));
        assert!(!contract.contains("Use the submit tool to submit the `name`"));
        assert!(!contract.contains("default to `[CODE]`"));
        assert!(!contract.contains("submit_plan"));
    }

    #[test]
    fn plan_worker_new_plan_contract_uses_structured_submit() {
        let contract = PlanWorker::mode_contract(&PlanPromptContext::default());

        assert!(contract.contains("## NEW PLAN SUBMISSION"));
        assert!(contract.contains("Use the submit tool to submit the `name`"));
        assert!(!contract.contains("## EXISTING PLAN REFINEMENT"));
        assert!(!contract.contains("submit_plan"));
    }

    #[test]
    fn plan_worker_response_format_requires_terminal_plan_tool() {
        let response_format = PlanWorker::response_format();

        assert!(response_format.contains("Plan Mode terminal tool"));
        assert!(response_format.contains("`submit` with a structured plan"));
        assert!(response_format.contains("without parameters"));
        assert!(response_format.contains("`intermediate_answer`"));
    }
}
