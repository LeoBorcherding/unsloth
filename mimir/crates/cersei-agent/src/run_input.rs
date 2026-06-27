// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{fmt, fmt::Write as _, path::PathBuf, str::FromStr};

use cersei_types::ModeSelection;

/// Input for one agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunInput {
    visible_text: String,
    references: Vec<RunReference>,
    skills: Vec<RunSkill>,
    plan_intent: Option<PlanRunIntent>,
    routing: RunRouting,
}

/// Mode-routing behavior for one agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunRouting {
    /// Route this request as a fresh user turn.
    Fresh,
    /// Use the provided selected-mode set for this request.
    Requested(ModeSelection),
    /// Use chat-answer modes for this request.
    Ask,
    /// Continue the active task with the persisted selected-mode set.
    Continue,
}

/// A selected prompt reference resolved as model-only context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunReference {
    visible_text: String,
    path: PathBuf,
    kind: RunReferenceKind,
    line_range: Option<LineRange>,
}

/// A selected Agent Skill resolved as model-only context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSkill {
    visible_text: String,
    name: String,
    path: Option<PathBuf>,
}

/// The filesystem kind selected by a prompt reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RunReferenceKind {
    /// A regular file reference.
    File,
    /// A directory reference.
    Directory,
}

/// A one-based inclusive line range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineRange {
    start: usize,
    end: usize,
}

/// Error returned when parsing a line range from prompt text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLineRangeError;

/// Context for an accepted plan implementation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceptedPlanContext {
    /// Implement the accepted plan in the current conversation.
    CurrentSession,
    /// Implement the accepted plan after the caller has reset conversation context.
    FreshSession,
}

/// Plan-specific intent attached to one agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanRunIntent {
    /// Revise the current saved plan using the visible user feedback.
    Refine {
        current_plan_markdown: String,
        plan_artifact_path: Option<PathBuf>,
        plan_name: Option<String>,
    },
    /// Implement the accepted plan.
    Implement {
        plan_markdown: String,
        context: AcceptedPlanContext,
        plan_artifact_path: Option<PathBuf>,
        plan_name: Option<String>,
    },
}

const IMPLEMENT_ACCEPTED_PLAN_USER_TURN: &str = "Implement the suggested plan";
const CURRENT_SESSION_ACCEPTED_PLAN_PREFIX: &str =
    "[system] The user accepted the saved plan. Implement it now.";
const CURRENT_SESSION_PLAN_HEADER: &str = "[CURRENT_SESSION_PLAN]";
const FRESH_SESSION_ACCEPTED_PLAN_PREFIX: &str = concat!(
    "A previous agent produced the plan below to accomplish the user's task. ",
    "Implement the plan in a fresh context. Treat the plan as the source of ",
    "user intent, re-read files as needed, and carry the work through ",
    "implementation and verification."
);
const FRESH_SESSION_PLAN_HEADER: &str = "[FRESH_SESSION_PLAN]";
const PLAN_REFINEMENT_PREFIX: &str = concat!(
    "[system] The visible user turn is feedback on the current saved plan. ",
    "Revise the plan in place: preserve valid decisions, apply the feedback, ",
    "edit the current plan file when one is provided, then call submit_plan. ",
    "If no plan file is provided, call submit_plan with one complete replacement plan."
);
const ACCEPTED_PLAN_EXECUTION_RULES: &str = r"

[ACCEPTED_PLAN_EXECUTION_RULES]
Treat the accepted plan file as the primary execution guide.
- Execute the `# Delivery Plan` stages strictly in order.
- Do not skip, reorder, or parallelize stages.
- Keep the accepted plan file status current by editing only the Delivery Plan numbered stage markers.
- Status markers are: `[ ]` pending, `[*]` in progress, `[x]` done, `[!]` failed.
- Before starting the first stage, mark it `[*]`.
- After finishing a stage, edit the file once to mark the current stage `[x]` or `[!]` and the next stage `[*]`.
- Never batch-mark multiple stages done.
- Do not call submit_plan during implementation unless the user explicitly asks to revise the plan.";

impl RunInput {
    /// Visible user text persisted when a saved plan is accepted.
    pub const ACCEPTED_PLAN_VISIBLE_TEXT: &'static str = IMPLEMENT_ACCEPTED_PLAN_USER_TURN;

    /// Creates run input from user-visible text.
    #[must_use]
    pub fn new(visible_text: impl Into<String>) -> Self {
        Self {
            visible_text: visible_text.into(),
            references: Vec::new(),
            skills: Vec::new(),
            plan_intent: None,
            routing: RunRouting::Fresh,
        }
    }

    /// Adds one selected prompt reference to this run.
    #[must_use]
    pub fn with_reference(mut self, reference: RunReference) -> Self {
        self.references.push(reference);
        self
    }

    /// Adds selected prompt references to this run.
    #[must_use]
    pub fn with_references(mut self, references: impl IntoIterator<Item = RunReference>) -> Self {
        self.references.extend(references);
        self
    }

    /// Adds one selected Agent Skill to this run.
    #[must_use]
    pub fn with_skill(mut self, skill: RunSkill) -> Self {
        self.skills.push(skill);
        self
    }

    /// Adds selected Agent Skills to this run.
    #[must_use]
    pub fn with_skills(mut self, skills: impl IntoIterator<Item = RunSkill>) -> Self {
        self.skills.extend(skills);
        self
    }

    /// Adds a typed plan intent to this run.
    #[must_use]
    pub fn with_plan_intent(mut self, intent: PlanRunIntent) -> Self {
        self.plan_intent = Some(intent);
        self
    }

    /// Sets request-local mode routing behavior.
    #[must_use]
    pub fn with_routing(mut self, routing: RunRouting) -> Self {
        self.routing = routing;
        self
    }

    /// Creates a request that should answer in chat modes.
    #[must_use]
    pub fn ask_mode(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_routing(RunRouting::Ask)
    }

    /// Creates a request that continues the active task.
    #[must_use]
    pub fn continue_task(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_routing(RunRouting::Continue)
    }

    /// Creates a request for Mimir's default code-task mode selection.
    #[must_use]
    pub fn code_task(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_routing(RunRouting::Requested(ModeSelection::code_task()))
    }

    /// Creates run input for implementing an accepted plan.
    #[must_use]
    pub fn accepted_plan(plan_markdown: impl Into<String>, context: AcceptedPlanContext) -> Self {
        Self::new(IMPLEMENT_ACCEPTED_PLAN_USER_TURN)
            .with_plan_intent(PlanRunIntent::accepted(plan_markdown, context))
    }

    /// Creates run input for implementing an accepted plan artifact.
    #[must_use]
    pub fn accepted_plan_artifact(
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        plan_artifact_path: impl Into<PathBuf>,
        plan_name: Option<String>,
    ) -> Self {
        Self::new(IMPLEMENT_ACCEPTED_PLAN_USER_TURN).with_plan_intent(
            PlanRunIntent::accepted_artifact(plan_markdown, context, plan_artifact_path, plan_name),
        )
    }

    /// Creates run input for refining the current saved plan from user-visible feedback.
    #[must_use]
    pub fn plan_refinement(
        visible_text: impl Into<String>,
        current_plan_markdown: impl Into<String>,
    ) -> Self {
        Self::new(visible_text).with_plan_intent(PlanRunIntent::refinement(current_plan_markdown))
    }

    /// Returns the user-visible text persisted as the user turn.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns the selected prompt references for this run.
    #[must_use]
    pub fn references(&self) -> &[RunReference] {
        &self.references
    }

    /// Returns the selected Agent Skills for this run.
    #[must_use]
    pub fn skills(&self) -> &[RunSkill] {
        &self.skills
    }

    /// Returns the plan intent attached to this run.
    #[must_use]
    pub fn plan_intent(&self) -> Option<&PlanRunIntent> {
        self.plan_intent.as_ref()
    }

    /// Returns request-local routing behavior.
    #[must_use]
    pub fn routing(&self) -> &RunRouting {
        &self.routing
    }

    #[must_use]
    pub(crate) fn with_effective_visible_text(mut self, visible_text: String) -> Self {
        self.visible_text = visible_text;
        self
    }
}

impl RunReference {
    /// Creates a selected prompt reference.
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        path: impl Into<PathBuf>,
        kind: RunReferenceKind,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            path: path.into(),
            kind,
            line_range: None,
        }
    }

    /// Adds a one-based inclusive line range.
    #[must_use]
    pub fn with_line_range(mut self, line_range: LineRange) -> Self {
        self.line_range = Some(line_range);
        self
    }

    /// Returns the user-visible token that selected this reference.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns the referenced path.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Returns the referenced filesystem kind.
    #[must_use]
    pub const fn kind(&self) -> RunReferenceKind {
        self.kind
    }

    /// Returns the selected line range, when present.
    #[must_use]
    pub const fn line_range(&self) -> Option<LineRange> {
        self.line_range
    }
}

impl RunSkill {
    /// Creates a selected Agent Skill.
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        name: impl Into<String>,
        path: Option<PathBuf>,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            name: name.into(),
            path,
        }
    }

    /// Returns the user-visible token that selected this skill.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns the selected skill name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the exact selected `SKILL.md` path for disk skills.
    #[must_use]
    pub fn path(&self) -> Option<&std::path::Path> {
        self.path.as_deref()
    }
}

impl LineRange {
    /// Creates a one-based inclusive line range.
    #[must_use]
    pub fn new(start: usize, end: usize) -> Self {
        let start = start.max(1);
        let end = end.max(start);
        Self { start, end }
    }

    /// Returns the first selected line.
    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    /// Returns the last selected line.
    #[must_use]
    pub const fn end(self) -> usize {
        self.end
    }
}

impl FromStr for LineRange {
    type Err = ParseLineRangeError;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if value.is_empty() {
            return Err(ParseLineRangeError);
        }

        if let Some((start, end)) = value.split_once('-') {
            let start = start.parse().map_err(|_| ParseLineRangeError)?;
            let end = end.parse().map_err(|_| ParseLineRangeError)?;
            return Ok(Self::new(start, end));
        }

        let line = value.parse().map_err(|_| ParseLineRangeError)?;
        Ok(Self::new(line, line))
    }
}

impl fmt::Display for ParseLineRangeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("invalid line range")
    }
}

impl std::error::Error for ParseLineRangeError {}

impl PlanRunIntent {
    /// Creates intent for implementing an accepted plan.
    #[must_use]
    pub fn accepted(plan_markdown: impl Into<String>, context: AcceptedPlanContext) -> Self {
        Self::Implement {
            plan_markdown: plan_markdown.into(),
            context,
            plan_artifact_path: None,
            plan_name: None,
        }
    }

    /// Creates intent for implementing an accepted plan artifact.
    #[must_use]
    pub fn accepted_artifact(
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        plan_artifact_path: impl Into<PathBuf>,
        plan_name: Option<String>,
    ) -> Self {
        Self::Implement {
            plan_markdown: plan_markdown.into(),
            context,
            plan_artifact_path: Some(plan_artifact_path.into()),
            plan_name,
        }
    }

    /// Creates intent for refining the current saved plan.
    #[must_use]
    pub fn refinement(current_plan_markdown: impl Into<String>) -> Self {
        Self::Refine {
            current_plan_markdown: current_plan_markdown.into(),
            plan_artifact_path: None,
            plan_name: None,
        }
    }

    /// Creates intent for refining the current saved plan artifact.
    #[must_use]
    pub fn refinement_artifact(
        current_plan_markdown: impl Into<String>,
        plan_artifact_path: impl Into<PathBuf>,
        plan_name: Option<String>,
    ) -> Self {
        Self::Refine {
            current_plan_markdown: current_plan_markdown.into(),
            plan_artifact_path: Some(plan_artifact_path.into()),
            plan_name,
        }
    }

    /// Returns the saved plan artifact path for refinement, when present.
    #[must_use]
    pub fn plan_artifact_path(&self) -> Option<&std::path::Path> {
        match self {
            Self::Refine {
                plan_artifact_path, ..
            }
            | Self::Implement {
                plan_artifact_path, ..
            } => plan_artifact_path.as_deref(),
        }
    }

    /// Returns the saved plan display name for refinement, when present.
    #[must_use]
    pub fn plan_name(&self) -> Option<&str> {
        match self {
            Self::Refine { plan_name, .. } | Self::Implement { plan_name, .. } => {
                plan_name.as_deref()
            }
        }
    }

    pub(crate) fn system_guidance(&self) -> String {
        match self {
            Self::Refine {
                current_plan_markdown,
                plan_artifact_path,
                ..
            } => {
                let mut guidance = String::from(PLAN_REFINEMENT_PREFIX);
                if let Some(path) = plan_artifact_path {
                    let _ = write!(guidance, "\n\nCurrent plan file: {}", path.display());
                }
                let _ = write!(guidance, "\n\nCurrent saved plan:\n{current_plan_markdown}");
                guidance
            }
            Self::Implement {
                plan_markdown,
                context,
                plan_artifact_path,
                ..
            } => {
                let (prefix, header) = match context {
                    AcceptedPlanContext::CurrentSession => (
                        CURRENT_SESSION_ACCEPTED_PLAN_PREFIX,
                        CURRENT_SESSION_PLAN_HEADER,
                    ),
                    AcceptedPlanContext::FreshSession => (
                        FRESH_SESSION_ACCEPTED_PLAN_PREFIX,
                        FRESH_SESSION_PLAN_HEADER,
                    ),
                };
                let mut guidance = format!("{prefix}\n\n{header}\n{plan_markdown}");
                if let Some(path) = plan_artifact_path {
                    let _ = write!(guidance, "\n\n[ACCEPTED_PLAN_FILE]\n{}", path.display());
                    guidance.push_str(ACCEPTED_PLAN_EXECUTION_RULES);
                }
                guidance
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_plan_input_records_typed_plan_intent() {
        let input = RunInput::accepted_plan(
            "# Requirements\nShip the state machine",
            AcceptedPlanContext::CurrentSession,
        );

        assert_eq!(input.visible_text(), "Implement the suggested plan");
        assert_eq!(
            input.plan_intent(),
            Some(&PlanRunIntent::Implement {
                plan_markdown: "# Requirements\nShip the state machine".to_string(),
                context: AcceptedPlanContext::CurrentSession,
                plan_artifact_path: None,
                plan_name: None,
            })
        );
    }

    #[test]
    fn accepted_plan_artifact_records_plan_path() {
        let input = RunInput::accepted_plan_artifact(
            "# Requirements\nShip the state machine",
            AcceptedPlanContext::CurrentSession,
            "/repo/.mimir/plans/session-plan.md",
            Some("session-plan".to_string()),
        );

        assert_eq!(
            input
                .plan_intent()
                .and_then(PlanRunIntent::plan_artifact_path),
            Some(std::path::Path::new("/repo/.mimir/plans/session-plan.md"))
        );
        assert_eq!(
            input.plan_intent().and_then(PlanRunIntent::plan_name),
            Some("session-plan")
        );
    }

    #[test]
    fn accepted_plan_intent_renders_fresh_context_guidance() {
        let intent = PlanRunIntent::accepted("Plan body", AcceptedPlanContext::FreshSession);
        let guidance = intent.system_guidance();

        assert!(guidance.contains("Implement the plan in a fresh context"));
        assert!(guidance.contains("[FRESH_SESSION_PLAN]\nPlan body"));
    }

    #[test]
    fn accepted_plan_intent_renders_current_session_guidance() {
        let intent = PlanRunIntent::accepted("Plan body", AcceptedPlanContext::CurrentSession);
        let guidance = intent.system_guidance();

        assert!(guidance.contains("The user accepted the saved plan"));
        assert!(guidance.contains("[CURRENT_SESSION_PLAN]\nPlan body"));
    }

    #[test]
    fn accepted_plan_artifact_guidance_requires_delivery_status_tracking() {
        let intent = PlanRunIntent::accepted_artifact(
            "Plan body",
            AcceptedPlanContext::CurrentSession,
            "/repo/.mimir/plans/session-plan.md",
            None,
        );
        let guidance = intent.system_guidance();

        assert!(guidance.contains("[ACCEPTED_PLAN_FILE]\n/repo/.mimir/plans/session-plan.md"));
        assert!(guidance.contains("Status markers are: `[ ]` pending, `[*]` in progress"));
        assert!(guidance.contains("Do not call submit_plan during implementation"));
    }

    #[test]
    fn plan_refinement_input_records_typed_plan_intent() {
        let input = RunInput::plan_refinement("tighten the tests", "# Testing\nRun cargo test");

        assert_eq!(input.visible_text(), "tighten the tests");
        assert_eq!(
            input.plan_intent(),
            Some(&PlanRunIntent::Refine {
                current_plan_markdown: "# Testing\nRun cargo test".to_string(),
                plan_artifact_path: None,
                plan_name: None,
            })
        );
    }

    #[test]
    fn plan_refinement_intent_renders_saved_plan_guidance() {
        let intent = PlanRunIntent::refinement("# Testing\nRun cargo test");
        let guidance = intent.system_guidance();

        assert!(guidance.contains("feedback on the current saved plan"));
        assert!(guidance.contains("Current saved plan:\n# Testing\nRun cargo test"));
    }

    #[test]
    fn plan_refinement_artifact_records_path_and_name() {
        let intent = PlanRunIntent::refinement_artifact(
            "# Requirements\nShip it",
            "/repo/.mimir/plans/session-plan.md",
            Some("session-plan".to_string()),
        );

        assert_eq!(
            intent.plan_artifact_path(),
            Some(std::path::Path::new("/repo/.mimir/plans/session-plan.md"))
        );
        assert_eq!(intent.plan_name(), Some("session-plan"));
        assert!(
            intent
                .system_guidance()
                .contains("Current plan file: /repo/.mimir/plans/session-plan.md")
        );
    }

    #[test]
    fn plain_input_has_no_plan_intent() {
        let input = RunInput::new("explain the diff");

        assert_eq!(input.visible_text(), "explain the diff");
        assert!(input.references().is_empty());
        assert!(input.skills().is_empty());
        assert_eq!(input.plan_intent(), None);
        assert_eq!(input.routing(), &RunRouting::Fresh);
    }

    #[test]
    fn code_task_input_records_requested_routing() {
        let input = RunInput::code_task("initialize the repo");

        assert_eq!(input.visible_text(), "initialize the repo");
        assert_eq!(
            input.routing(),
            &RunRouting::Requested(ModeSelection::code_task())
        );
    }

    #[test]
    fn ask_mode_input_records_ask_routing() {
        let input = RunInput::ask_mode("what changed?");

        assert_eq!(input.visible_text(), "what changed?");
        assert_eq!(input.routing(), &RunRouting::Ask);
    }

    #[test]
    fn continue_task_input_records_continue_routing() {
        let input = RunInput::continue_task("");

        assert_eq!(input.visible_text(), "");
        assert_eq!(input.routing(), &RunRouting::Continue);
    }

    #[test]
    fn input_records_selected_references() {
        let reference = RunReference::new("@src/lib.rs", "src/lib.rs", RunReferenceKind::File)
            .with_line_range(LineRange::new(3, 9));
        let input = RunInput::new("inspect @src/lib.rs").with_reference(reference.clone());

        assert_eq!(input.references(), &[reference]);
        assert_eq!(
            input.references()[0].line_range(),
            Some(LineRange::new(3, 9))
        );
    }

    #[test]
    fn input_records_selected_skills() {
        let skill = RunSkill::new(
            "@deploy",
            "deploy",
            Some(PathBuf::from(".mimir/skills/deploy/SKILL.md")),
        );
        let input = RunInput::new("use @deploy").with_skill(skill.clone());

        assert_eq!(input.skills(), &[skill]);
        assert_eq!(input.skills()[0].visible_text(), "@deploy");
        assert_eq!(input.skills()[0].name(), "deploy");
        assert_eq!(
            input.skills()[0].path(),
            Some(std::path::Path::new(".mimir/skills/deploy/SKILL.md"))
        );
    }

    #[test]
    fn line_range_parses_prompt_suffixes() {
        assert_eq!("7".parse::<LineRange>(), Ok(LineRange::new(7, 7)));
        assert_eq!("2-8".parse::<LineRange>(), Ok(LineRange::new(2, 8)));
        assert!("".parse::<LineRange>().is_err());
        assert!("two".parse::<LineRange>().is_err());
    }
}
