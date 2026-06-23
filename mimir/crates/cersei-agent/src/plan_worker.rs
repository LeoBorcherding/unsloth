//! Dedicated planning worker policy.
//!
//! The main runner still owns streaming and tool execution, while this module
//! owns the plan-mode state machine decisions that are different from build
//! mode.

use std::fmt::Write as _;
use std::path::Path;

use cersei_tools::permissions::{PathAccess, PermissionRequest, PermissionTarget, resolve_path};
use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolContract};
use serde::{Deserialize, Serialize};

use crate::{Agent, SessionMode, ToolCallRecord};

/// A saved plan artifact made available to the planning prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanPromptContext {
    pub existing_plan_path: Option<String>,
}

/// Mimir-style policy owner for Plan Mode.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PlanWorker;

impl PlanWorker {
    /// Returns the built-in plan-mode prompt.
    #[must_use]
    pub(crate) fn system_instructions(context: &PlanPromptContext) -> String {
        PlanPromptBuilder::new(context).render()
    }

    /// Returns whether `tool` should be visible to the model.
    #[must_use]
    pub(crate) fn tool_visible(
        mode: SessionMode,
        tool: &dyn Tool,
        has_existing_plan: bool,
    ) -> bool {
        if !tool.is_available() {
            return false;
        }

        match mode {
            SessionMode::Build => tool.use_scope().visible_in_build_mode(),
            SessionMode::Plan => {
                (tool.use_scope().visible_in_plan_mode()
                    && matches!(
                        tool.permission_level(),
                        PermissionLevel::None
                            | PermissionLevel::ReadOnly
                            | PermissionLevel::Execute
                    ))
                    || Self::plan_file_edit_visible(tool, has_existing_plan)
            }
        }
    }

    /// Returns the model-facing contract for a tool in this plan state.
    #[must_use]
    pub(crate) fn tool_contract(
        mut contract: ToolContract,
        has_existing_plan: bool,
    ) -> ToolContract {
        if has_existing_plan && contract.name == cersei_tools::tool_names::SUBMIT_PLAN {
            contract.summary = "Finalize the edited saved plan.".to_string();
            contract.usage = "When a saved plan file already exists, first edit that file. Then call submit_plan with no arguments; the plan content will be read from the edited file automatically. Do not duplicate the plan content in the tool call.".to_string();
            contract.schema = serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            });
            contract.examples = vec!["{}".to_string()];
            contract.recovery = "If finalization fails, reopen the saved plan file, make sure it has proposal sections and a Delivery Plan section with two to seven numbered stages, then call submit_plan again with no arguments.".to_string();
        }
        contract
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
        if Self::request_writes_only_plan_file(ctx, request) {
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

    /// Returns the next stop action required by the plan worker.
    #[must_use]
    pub(crate) fn stop_action(
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
    ) -> Option<PlanModeStopAction> {
        if !Self::is_planning_with_submit_tool(agent) {
            return None;
        }

        if Self::has_successful_terminal_plan_tool(tool_calls) {
            return Some(PlanModeStopAction::Break);
        }

        Some(PlanModeStopAction::Continue)
    }

    /// Returns the action required after a model-origin tool batch.
    #[must_use]
    pub(crate) fn after_tool_use_action(
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
    ) -> Option<PlanModeStopAction> {
        if !Self::is_planning_with_submit_tool(agent) {
            return None;
        }
        if Self::has_successful_terminal_plan_tool(tool_calls) {
            return Some(PlanModeStopAction::Break);
        }
        Some(PlanModeStopAction::Continue)
    }

    fn is_planning_with_submit_tool(agent: &Agent) -> bool {
        agent.mode() == SessionMode::Plan
            && agent
                .tools
                .iter()
                .any(|tool| tool.name() == cersei_tools::tool_names::SUBMIT_PLAN)
    }

    fn has_successful_terminal_plan_tool(tool_calls: &[ToolCallRecord]) -> bool {
        tool_calls.iter().any(|tool_call| {
            matches!(
                tool_call.name.as_str(),
                cersei_tools::tool_names::SUBMIT_PLAN
                    | cersei_tools::tool_names::INTERMEDIATE_ANSWER
            ) && !tool_call.is_error
        })
    }

    fn plan_file_edit_visible(tool: &dyn Tool, has_existing_plan: bool) -> bool {
        has_existing_plan
            && tool.name() == cersei_tools::tool_names::EDIT_FILE
            && tool.permission_level() == PermissionLevel::Write
    }

    fn request_writes_only_plan_file(ctx: &ToolContext, request: &PermissionRequest) -> bool {
        if request.tool_name != cersei_tools::tool_names::EDIT_FILE
            || request.permission_level != PermissionLevel::Write
        {
            return false;
        }
        let Some(artifact) = ctx.tool_runtime.plan_file(&ctx.session_id) else {
            return false;
        };
        let plan_path = normalized_path_string(artifact.path(), &ctx.working_dir);
        let mut saw_path_target = false;
        for target in &request.targets {
            match target {
                PermissionTarget::Path { path, access } => {
                    saw_path_target = true;
                    if *access != PathAccess::Write || path != &plan_path {
                        return false;
                    }
                }
                PermissionTarget::Tool { .. }
                | PermissionTarget::Category { .. }
                | PermissionTarget::Command { .. }
                | PermissionTarget::Invocation { .. } => return false,
            }
        }
        saw_path_target
    }
}

/// Step-count escalation for planning nudges.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlanNudgePolicy {
    steps_without_submit: u32,
}

impl PlanNudgePolicy {
    /// Records a model stop without finalizing the plan.
    pub(crate) fn model_stop_without_submit(&mut self) -> PlanNudgeOutcome {
        self.steps_without_submit = self.steps_without_submit.saturating_add(1);
        if self.steps_without_submit > PLAN_NUDGE_HARD_CAP {
            return PlanNudgeOutcome::Terminal(format!(
                "Plan Mode stopped without submit_plan after {PLAN_NUDGE_HARD_CAP} planning nudges"
            ));
        }
        PlanNudgeOutcome::Continue {
            nudge: nudge_for_step(self.steps_without_submit),
            count: self.steps_without_submit,
            max: PLAN_NUDGE_HARD_CAP,
        }
    }

    /// Records tool progress without finalizing the plan.
    pub(crate) fn tool_progress_without_submit(&mut self) -> Option<PlanModeNudge> {
        self.steps_without_submit = self.steps_without_submit.saturating_add(1);
        match self.steps_without_submit {
            PLAN_PARTIAL_REFRESH_STEP => Some(PlanModeNudge::PartialRefresh),
            PLAN_FULL_REFRESH_STEP => Some(PlanModeNudge::FullRefresh),
            _ => None,
        }
    }
}

/// A nudge escalation result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PlanNudgeOutcome {
    Continue {
        nudge: PlanModeNudge,
        count: u32,
        max: u32,
    },
    Terminal(String),
}

/// A retry nudge required by the plan worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanModeNudge {
    Submit,
    PartialRefresh,
    FullRefresh,
}

impl PlanModeNudge {
    /// Returns the status text for this nudge.
    #[must_use]
    pub(crate) const fn status(self) -> &'static str {
        match self {
            Self::Submit => "Plan Mode: nudging submit_plan",
            Self::PartialRefresh => "Plan Mode: requesting plan refresh",
            Self::FullRefresh => "Plan Mode: requesting full plan refresh",
        }
    }
}

/// The next stop decision for plan mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanModeStopAction {
    Break,
    Continue,
}

const PLAN_PARTIAL_REFRESH_STEP: u32 = 3;
const PLAN_FULL_REFRESH_STEP: u32 = 5;
pub(crate) const PLAN_NUDGE_HARD_CAP: u32 = 6;

const fn nudge_for_step(step: u32) -> PlanModeNudge {
    if step >= PLAN_FULL_REFRESH_STEP {
        PlanModeNudge::FullRefresh
    } else if step >= PLAN_PARTIAL_REFRESH_STEP {
        PlanModeNudge::PartialRefresh
    } else {
        PlanModeNudge::Submit
    }
}

fn normalized_path_string(path: &Path, working_dir: &Path) -> String {
    resolve_path(path, working_dir)
        .to_string_lossy()
        .replace('\\', "/")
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
            let _ = write!(
                prompt,
                "\n\n## Existing Plan\n\
                 - A saved Plan already exists at `{path}`.\n\
                 - Use edit_file to modify only this file, including major rewrites or full regeneration.\n\
                 - After editing, call submit_plan with no arguments; the plan content will be read from the edited file automatically.\n\
                 - Do not duplicate the plan content in the submit_plan call and do not answer with prose instead of finalizing.\n\
                 - Treat the visible user turn as feedback or a side question. Abandon the old plan only when the user clearly asks for a new plan.\n\
                 - If the user asked a side question and the answer does not require plan changes, call intermediate_answer instead of submit_plan."
            );
        }
        prompt
    }
}

const BASE_PLAN_PROMPT: &str = r"## Objective
- Understand the user's task.
- Thoroughly investigate the project before creating a plan unless the user explicitly forbids it.
- Find and study similar existing implementations and architecture patterns.
- Create a Plan as proposal tabs appropriate for the task, plus separate delivery_plan stages.
- Adjust the Plan according to user feedback.

## Recommended Steps
1. Read the user's task description.
2. Investigate the project structure, relevant files, similar implementations, architecture patterns, dependencies, and interfaces.
3. Ask Round 1 clarification questions only when requirements, scope, or user stories remain materially ambiguous after inspection.
4. Ask Round 2 architecture questions with compact Mermaid diagrams for new pipelines, new multi-component subsystems, or cross-module architecture changes when the codebase does not already determine the design.
5. Submit the plan with proposal tabs and delivery_plan stages.
6. Update the saved Plan based on user feedback.

## Planning only rules
- You MUST NEVER create, edit, or delete project source files in Plan Mode.
- Use only visible read-only investigation tools, the dedicated planning tools, and edit_file only for the saved plan file when one is explicitly available.
- Do not finish with a prose-only plan. When ready, call submit_plan.
- For side questions that do not require plan changes, call intermediate_answer with the answer instead of replacing or resubmitting the plan.

## Project investigation
- Inspect project structure: module layout, key directories, and organization.
- Inspect relevant existing code: files that the task will modify or extend, and their immediate context.
- Search for similar implementations and study them as references.
- Identify architecture patterns, dependencies, interfaces, and data flow.
- Scale investigation depth: target files for simple tasks; module structure and similar features for medium tasks; overall structure and key architecture decisions for complex tasks.
- Technical Design must reference concrete files, symbols, classes, APIs, and patterns discovered during investigation.

## Proposal requirements
- proposal is a list of tabs; each tab has a short name and Markdown content.
- Prefer compact tabs such as Requirements, Technical Design, and Testing when applicable.
- If investigation shows requested functionality already exists, say so explicitly and make delivery_plan cover only the real remaining delta such as gaps, tests, docs, hardening, or no-op validation. Do not propose adding files, constants, functions, routes, or dependencies that opened source already proved exist.
- Requirements should cover goals, scope, user stories, functional requirements, and non-functional requirements when relevant.
- Technical Design should cover current implementation, key decisions, proposed changes, data models/contracts, affected components, file structure, architecture diagrams when useful, and risks when relevant.
- Testing should include only validation scenarios an AI agent can check.
- Prefer concrete file paths and signatures over abstract descriptions.

## Delivery plan requirements
- delivery_plan is required and separate from proposal; do not include a Delivery Plan or Delivery Steps proposal tab.
- Each delivery stage must describe a change relative to the verified current state. Never include a stage to implement code that the Technical Design says already exists.
- Keep it short: at least 2 stages, aim for 2-5, never exceed 7.
- Each stage is a concrete implementation milestone with a name and description.
- The first line of each stage description must state the concrete outcome.
- Use bullets or numbered lists for stage details; do not write one long paragraph.
- Each stage must name affected files/components/modules and key implementation details.
- Avoid stages like Create new file, Add imports, Update tests, Refactor code, Fix formatting, or Create the complete app.
- Testing belongs inside relevant implementation stages, not as a standalone final stage unless the user explicitly asks.
- The plan must contain no unresolved questions.

## Clarification strategy
- Before asking any question, inspect the project unless forbidden.
- Do not ask about framework, language, or technology choices already determined by the existing code.
- If task and codebase provide enough information, skip questions and submit the plan.
- For large or complex tasks, ask Round 1 questions about vision, requirements, scope, and user stories after initial investigation.
- For new pipelines, new multi-component subsystems, or cross-module architecture changes, ask Round 2 architecture questions after deeper investigation.
- Architecture questions MUST use ask_user with 2-4 concrete options. Each architecture option description must include a compact Mermaid diagram showing that option's structure or flow.
- The first option must be the recommended default. Do not append '(recommended)'.
- Never add Other/Something else/I'll specify myself/You tell options; free-form input is already available.";
