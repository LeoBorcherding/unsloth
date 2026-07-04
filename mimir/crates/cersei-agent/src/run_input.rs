// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{fmt, fmt::Write as _, path::PathBuf, str::FromStr};

use cersei_memory::{PromptCommandImage, PromptCommandStatus, SessionPromptCommand};
use cersei_types::{
    AcceptedPlanContext, ModeSelection, PlanArtifactRef, PromptCommandLineRange,
    PromptCommandReference, PromptCommandReferenceKind, PromptCommandSkill, PromptIntent,
    TaskIntent,
};

/// Input for one agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunInput {
    visible_text: String,
    references: Vec<RunReference>,
    skills: Vec<RunSkill>,

    images: Vec<RunImage>,
    prompt_intent: PromptIntent,
    task_intent: TaskIntent,
    plan_markdown: Option<String>,
    prompt_command_id: Option<String>,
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
/// An image attachment selected in the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunImage {
    placeholder: String,
    media_type: String,
    data: String,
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
    "Revise the active plan artifact if needed, preserve valid decisions, ",
    "apply the feedback, and finish by calling submit without parameters."
);
const ACCEPTED_PLAN_EXECUTION_RULES: &str = r"

[ACCEPTED_PLAN_EXECUTION_RULES]
Treat the accepted plan file as the primary execution guide and reviewed design artifact.
- Execute the `# Delivery Plan` stages strictly in order.
- Do not skip, reorder, or parallelize stages unless the user explicitly changes the plan.
- Do not edit the accepted plan file just to track implementation progress; `update_status` is the live work-status surface during implementation.
- When `update_status` is available, initialize and refresh its complete snapshot from the accepted Delivery Plan stages: completed stages as `completed`, the current stage as `in_progress`, not-yet-started stages as `pending`, blocked unsuccessful stages as `failed`, and abandoned stages as `cancelled`.
- Keep at most one item `in_progress`; before advancing, update the current stage to `completed` or `failed` and the next stage to `in_progress` in the same `update_status` snapshot.
- Edit the accepted plan file only when the user explicitly asks to revise the plan itself; otherwise modify project files according to the plan.";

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

            images: Vec::new(),
            prompt_intent: PromptIntent::Fresh,
            task_intent: TaskIntent::AutoRoute,
            plan_markdown: None,
            prompt_command_id: None,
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

    /// Adds one image attachment to this run.
    #[must_use]
    pub fn with_image(mut self, image: RunImage) -> Self {
        self.images.push(image);
        self
    }

    /// Adds image attachments to this run.
    #[must_use]
    pub fn with_images(mut self, images: impl IntoIterator<Item = RunImage>) -> Self {
        self.images.extend(images);
        self
    }

    /// Sets the prompt intent for this run.
    #[must_use]
    pub fn with_prompt_intent(mut self, intent: PromptIntent) -> Self {
        self.prompt_intent = intent;
        self
    }

    /// Sets the task intent for this run.
    #[must_use]
    pub fn with_task_intent(mut self, intent: TaskIntent) -> Self {
        self.task_intent = intent;
        self
    }

    /// Adds the plan markdown used for request-local plan guidance.
    #[must_use]
    pub fn with_plan_markdown(mut self, markdown: impl Into<String>) -> Self {
        self.plan_markdown = Some(markdown.into());
        self
    }

    /// Uses an already-persisted prompt command id for this run.
    #[must_use]
    pub fn with_prompt_command_id(mut self, command_id: impl Into<String>) -> Self {
        self.prompt_command_id = Some(command_id.into());
        self
    }

    /// Creates a request that should answer in chat modes.
    #[must_use]
    pub fn ask_mode(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_prompt_intent(PromptIntent::Ask)
    }

    /// Creates a request that continues the active task.
    #[must_use]
    pub fn continue_task(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_prompt_intent(PromptIntent::Continue)
    }

    /// Creates a request for Mimir's default code-task mode selection.
    #[must_use]
    pub fn code_task(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_task_intent(TaskIntent::Mode {
            selection: ModeSelection::code_task(),
        })
    }

    /// Creates run input for implementing an accepted plan artifact.
    #[must_use]
    pub fn accepted_plan_artifact(
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        plan_artifact_path: impl Into<PathBuf>,
        plan_name: Option<String>,
    ) -> Self {
        let path = plan_artifact_path.into();
        let display_name = plan_name.unwrap_or_else(|| plan_name_from_path(&path));
        let artifact = PlanArtifactRef::new(
            display_name.clone(),
            path,
            display_name.clone(),
            display_name,
        );
        Self::plan_implementation_artifact(
            IMPLEMENT_ACCEPTED_PLAN_USER_TURN,
            plan_markdown,
            context,
            artifact,
        )
    }

    /// Creates run input for steering an accepted plan implementation.
    #[must_use]
    pub fn plan_implementation_artifact(
        visible_text: impl Into<String>,
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        artifact: PlanArtifactRef,
    ) -> Self {
        Self::new(visible_text)
            .with_task_intent(TaskIntent::PlanImplement { artifact, context })
            .with_plan_markdown(plan_markdown)
    }

    /// Creates run input for refining the current saved plan from user-visible feedback.
    #[must_use]
    pub fn plan_refinement(
        visible_text: impl Into<String>,
        current_plan_markdown: impl Into<String>,
    ) -> Self {
        Self::new(visible_text).with_plan_markdown(current_plan_markdown)
    }

    /// Creates run input for refining the current saved plan artifact.
    #[must_use]
    pub fn plan_refinement_artifact(
        visible_text: impl Into<String>,
        current_plan_markdown: impl Into<String>,
        artifact: PlanArtifactRef,
    ) -> Self {
        Self::new(visible_text)
            .with_task_intent(TaskIntent::PlanRefine { artifact })
            .with_plan_markdown(current_plan_markdown)
    }

    /// Creates a realtime follow-up request from another input.
    #[must_use]
    pub fn realtime_follow_up(mut self) -> Self {
        self.prompt_intent = PromptIntent::RealtimeFollowUp;
        self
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

    /// Returns image attachments for this run.
    #[must_use]
    pub fn images(&self) -> &[RunImage] {
        &self.images
    }

    /// Returns the prompt intent attached to this run.
    #[must_use]
    pub const fn prompt_intent(&self) -> PromptIntent {
        self.prompt_intent
    }

    /// Returns the task intent attached to this run.
    #[must_use]
    pub const fn task_intent(&self) -> &TaskIntent {
        &self.task_intent
    }

    /// Returns plan guidance text when this run is plan-specific.
    #[must_use]
    pub(crate) fn plan_guidance(&self) -> Option<String> {
        plan_guidance(&self.task_intent, self.plan_markdown.as_deref())
    }

    #[must_use]
    pub(crate) fn model_text(&self) -> String {
        match self.prompt_intent {
            PromptIntent::RealtimeFollowUp => realtime_follow_up_text(&self.visible_text),
            PromptIntent::Continue => issue_update_text(&self.visible_text),
            PromptIntent::Fresh | PromptIntent::Ask => issue_description_text(&self.visible_text),
        }
    }

    /// Returns the persisted prompt command id supplied by the caller.
    #[must_use]
    pub fn prompt_command_id(&self) -> Option<&str> {
        self.prompt_command_id.as_deref()
    }

    /// Builds the persisted prompt command lifecycle entry for this input.
    #[must_use]
    pub fn prompt_command(
        &self,
        command_id: impl Into<String>,
        status: PromptCommandStatus,
    ) -> SessionPromptCommand {
        SessionPromptCommand {
            command_id: command_id.into(),
            status,
            text: self.visible_text().to_string(),
            references: self
                .references()
                .iter()
                .map(PromptCommandReference::from)
                .collect(),
            skills: self.skills().iter().map(PromptCommandSkill::from).collect(),

            images: self.images().iter().map(PromptCommandImage::from).collect(),
            prompt_intent: self.prompt_intent(),
            task_intent: self.task_intent().clone(),
        }
    }

    /// Hydrates run input from a persisted prompt command.
    #[must_use]
    pub fn from_prompt_command(command: SessionPromptCommand) -> Self {
        let SessionPromptCommand {
            command_id,
            text,
            references,
            skills,

            images,
            prompt_intent,
            task_intent,
            ..
        } = command;
        Self {
            visible_text: text,
            references: references.into_iter().map(RunReference::from).collect(),
            skills: skills.into_iter().map(RunSkill::from).collect(),
            images: images.into_iter().map(RunImage::from).collect(),
            prompt_intent,
            task_intent,
            plan_markdown: None,
            prompt_command_id: Some(command_id),
        }
    }

    #[must_use]
    pub(crate) fn with_effective_visible_text(mut self, visible_text: String) -> Self {
        self.visible_text = visible_text;
        self
    }
}

impl RunImage {
    /// Creates a run image attachment from base64 image data.
    #[must_use]
    pub fn new(
        placeholder: impl Into<String>,
        media_type: impl Into<String>,
        data: impl Into<String>,
    ) -> Self {
        Self {
            placeholder: placeholder.into(),
            media_type: media_type.into(),
            data: data.into(),
        }
    }

    /// Returns the user-visible image placeholder.
    #[must_use]
    pub fn placeholder(&self) -> &str {
        &self.placeholder
    }

    /// Returns the image media type.
    #[must_use]
    pub fn media_type(&self) -> &str {
        &self.media_type
    }

    /// Returns base64-encoded image data.
    #[must_use]
    pub fn data(&self) -> &str {
        &self.data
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

impl From<&RunReference> for PromptCommandReference {
    fn from(reference: &RunReference) -> Self {
        Self {
            visible_text: reference.visible_text().to_string(),
            path: reference.path().to_path_buf(),
            kind: PromptCommandReferenceKind::from(reference.kind()),
            line_range: reference.line_range().map(PromptCommandLineRange::from),
        }
    }
}

impl From<PromptCommandReference> for RunReference {
    fn from(reference: PromptCommandReference) -> Self {
        let mut run_reference = Self::new(
            reference.visible_text,
            reference.path,
            reference.kind.into(),
        );
        if let Some(line_range) = reference.line_range {
            run_reference = run_reference.with_line_range(line_range.into());
        }
        run_reference
    }
}

impl From<RunReferenceKind> for PromptCommandReferenceKind {
    fn from(kind: RunReferenceKind) -> Self {
        match kind {
            RunReferenceKind::File => Self::File,
            RunReferenceKind::Directory => Self::Directory,
        }
    }
}

impl From<PromptCommandReferenceKind> for RunReferenceKind {
    fn from(kind: PromptCommandReferenceKind) -> Self {
        match kind {
            PromptCommandReferenceKind::File => Self::File,
            PromptCommandReferenceKind::Directory => Self::Directory,
        }
    }
}

impl From<LineRange> for PromptCommandLineRange {
    fn from(range: LineRange) -> Self {
        Self {
            start: range.start(),
            end: range.end(),
        }
    }
}

impl From<PromptCommandLineRange> for LineRange {
    fn from(range: PromptCommandLineRange) -> Self {
        Self::new(range.start, range.end)
    }
}

impl From<&RunSkill> for PromptCommandSkill {
    fn from(skill: &RunSkill) -> Self {
        Self {
            visible_text: skill.visible_text().to_string(),
            name: skill.name().to_string(),
            path: skill.path().map(std::path::Path::to_path_buf),
        }
    }
}

impl From<PromptCommandSkill> for RunSkill {
    fn from(skill: PromptCommandSkill) -> Self {
        Self::new(skill.visible_text, skill.name, skill.path)
    }
}

impl From<&RunImage> for PromptCommandImage {
    fn from(image: &RunImage) -> Self {
        Self {
            placeholder: image.placeholder().to_string(),
            media_type: image.media_type().to_string(),
            data: image.data().to_string(),
        }
    }
}

impl From<PromptCommandImage> for RunImage {
    fn from(image: PromptCommandImage) -> Self {
        Self::new(image.placeholder, image.media_type, image.data)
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

fn plan_guidance(intent: &TaskIntent, plan_markdown: Option<&str>) -> Option<String> {
    match intent {
        TaskIntent::PlanRefine { artifact } => {
            let current_plan_markdown = plan_markdown.unwrap_or_default();
            let mut guidance = String::from(PLAN_REFINEMENT_PREFIX);
            let _ = write!(
                guidance,
                "\n\nCurrent plan file: {}",
                artifact.path.display()
            );
            let _ = write!(guidance, "\n\nCurrent saved plan:\n{current_plan_markdown}");
            Some(guidance)
        }
        TaskIntent::PlanImplement { artifact, context } => {
            let plan_markdown = plan_markdown.unwrap_or_default();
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
            let _ = write!(
                guidance,
                "\n\n[ACCEPTED_PLAN_FILE]\n{}",
                artifact.path.display()
            );
            guidance.push_str(ACCEPTED_PLAN_EXECUTION_RULES);
            Some(guidance)
        }
        TaskIntent::AutoRoute | TaskIntent::Mode { .. } | TaskIntent::PlanDraft => None,
    }
}

fn plan_name_from_path(path: &std::path::Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.trim().is_empty())
        .map_or_else(|| "plan".to_string(), ToString::to_string)
}

fn issue_description_text(text: &str) -> String {
    format!("<issue_description>\n{}\n</issue_description>", text.trim())
}

fn issue_update_text(text: &str) -> String {
    format!("<issue_update>\n{}\n</issue_update>", text.trim())
}

fn realtime_follow_up_text(text: &str) -> String {
    format!(
        "<issue_update>\n<real_time_follow_up>\n{}\n</real_time_follow_up>\n</issue_update>",
        text.trim()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_plan_artifact_records_plan_task_intent() {
        let input = RunInput::accepted_plan_artifact(
            "# Requirements\nShip the state machine",
            AcceptedPlanContext::CurrentSession,
            "/repo/.mimir/plans/session-plan.md",
            Some("session-plan".to_string()),
        );

        assert_eq!(
            input.task_intent(),
            &TaskIntent::PlanImplement {
                artifact: PlanArtifactRef::new(
                    "session-plan",
                    "/repo/.mimir/plans/session-plan.md",
                    "session-plan",
                    "session-plan"
                ),
                context: AcceptedPlanContext::CurrentSession,
            }
        );
    }

    #[test]
    fn accepted_plan_task_renders_fresh_context_guidance() {
        let input = RunInput::accepted_plan_artifact(
            "Plan body",
            AcceptedPlanContext::FreshSession,
            "/repo/.mimir/plans/session-plan.md",
            None,
        );
        let guidance = input.plan_guidance().expect("plan guidance");

        assert!(guidance.contains("Implement the plan in a fresh context"));
        assert!(guidance.contains("[FRESH_SESSION_PLAN]\nPlan body"));
    }

    #[test]
    fn accepted_plan_task_renders_current_session_guidance() {
        let input = RunInput::accepted_plan_artifact(
            "Plan body",
            AcceptedPlanContext::CurrentSession,
            "/repo/.mimir/plans/session-plan.md",
            None,
        );
        let guidance = input.plan_guidance().expect("plan guidance");

        assert!(guidance.contains("The user accepted the saved plan"));
        assert!(guidance.contains("[CURRENT_SESSION_PLAN]\nPlan body"));
    }

    #[test]
    fn accepted_plan_artifact_guidance_uses_update_status_not_plan_markers() {
        let input = RunInput::accepted_plan_artifact(
            "Plan body",
            AcceptedPlanContext::CurrentSession,
            "/repo/.mimir/plans/session-plan.md",
            None,
        );
        let guidance = input.plan_guidance().expect("plan guidance");

        assert!(guidance.contains("[ACCEPTED_PLAN_FILE]\n/repo/.mimir/plans/session-plan.md"));
        assert!(guidance.contains("`update_status` is the live work-status surface"));
        assert!(guidance.contains("Keep at most one item `in_progress`"));
        assert!(
            guidance.contains("Edit the accepted plan file only when the user explicitly asks")
        );
        assert!(!guidance.contains("Status markers are:"));
        assert!(!guidance.contains("`[*]`"));
    }

    #[test]
    fn plan_refinement_input_records_typed_task_intent() {
        let artifact = PlanArtifactRef::new(
            "plan-1",
            "/repo/.mimir/plans/session-plan.md",
            "session-plan",
            "session plan",
        );
        let input = RunInput::plan_refinement_artifact(
            "tighten the tests",
            "# Testing\nRun cargo test",
            artifact.clone(),
        );

        assert_eq!(input.visible_text(), "tighten the tests");
        assert_eq!(input.task_intent(), &TaskIntent::PlanRefine { artifact });
    }

    #[test]
    fn plan_refinement_task_renders_saved_plan_guidance() {
        let input = RunInput::plan_refinement_artifact(
            "tighten the tests",
            "# Testing\nRun cargo test",
            PlanArtifactRef::new(
                "plan-1",
                "/repo/.mimir/plans/session-plan.md",
                "session-plan",
                "session plan",
            ),
        );
        let guidance = input.plan_guidance().expect("plan guidance");

        assert!(guidance.contains("feedback on the current saved plan"));
        assert!(guidance.contains("Current plan file: /repo/.mimir/plans/session-plan.md"));
        assert!(guidance.contains("Current saved plan:\n# Testing\nRun cargo test"));
    }

    #[test]
    fn plain_input_uses_fresh_autoroute_intent() {
        let input = RunInput::new("explain the diff");

        assert_eq!(input.visible_text(), "explain the diff");
        assert!(input.references().is_empty());
        assert!(input.skills().is_empty());
        assert_eq!(input.prompt_intent(), PromptIntent::Fresh);
        assert_eq!(input.task_intent(), &TaskIntent::AutoRoute);
        assert_eq!(
            input.model_text(),
            "<issue_description>\nexplain the diff\n</issue_description>"
        );
    }

    #[test]
    fn code_task_input_records_mode_task_intent() {
        let input = RunInput::code_task("initialize the repo");

        assert_eq!(input.visible_text(), "initialize the repo");
        assert_eq!(
            input.task_intent(),
            &TaskIntent::Mode {
                selection: ModeSelection::code_task()
            }
        );
    }

    #[test]
    fn ask_mode_input_records_ask_prompt_intent() {
        let input = RunInput::ask_mode("what changed?");

        assert_eq!(input.visible_text(), "what changed?");
        assert_eq!(input.prompt_intent(), PromptIntent::Ask);
        assert_eq!(
            input.model_text(),
            "<issue_description>\nwhat changed?\n</issue_description>"
        );
    }

    #[test]
    fn continue_task_input_records_continue_prompt_intent() {
        let input = RunInput::continue_task("");

        assert_eq!(input.visible_text(), "");
        assert_eq!(input.prompt_intent(), PromptIntent::Continue);
        assert_eq!(input.model_text(), "<issue_update>\n\n</issue_update>");
    }

    #[test]
    fn realtime_follow_up_wraps_model_text_latest_first() {
        let input = RunInput::new("steer this").realtime_follow_up();

        assert_eq!(input.prompt_intent(), PromptIntent::RealtimeFollowUp);
        assert_eq!(input.visible_text(), "steer this");
        assert_eq!(
            input.model_text(),
            "<issue_update>\n<real_time_follow_up>\nsteer this\n</real_time_follow_up>\n</issue_update>"
        );
    }

    #[test]
    fn prompt_command_round_trips_structured_attachments() {
        let reference = RunReference::new("@src/lib.rs:3-5", "src/lib.rs", RunReferenceKind::File)
            .with_line_range(LineRange::new(3, 5));
        let skill = RunSkill::new(
            "@deploy",
            "deploy",
            Some(PathBuf::from("/skills/deploy/SKILL.md")),
        );
        let input = RunInput::new("ship it")
            .with_reference(reference.clone())
            .with_skill(skill.clone())
            .with_image(RunImage::new("[Image #1]", "image/png", "abc123"))
            .realtime_follow_up()
            .with_prompt_command_id("prompt-1");

        let restored = RunInput::from_prompt_command(
            input.prompt_command("prompt-1", PromptCommandStatus::Queued),
        );

        assert_eq!(restored.visible_text(), "ship it");
        assert_eq!(restored.prompt_command_id(), Some("prompt-1"));
        assert_eq!(restored.prompt_intent(), PromptIntent::RealtimeFollowUp);
        assert_eq!(restored.references(), &[reference]);
        assert_eq!(restored.skills(), &[skill]);

        assert_eq!(restored.images().len(), 1);
        assert_eq!(restored.images()[0].placeholder(), "[Image #1]");
        assert_eq!(restored.images()[0].media_type(), "image/png");
        assert_eq!(restored.images()[0].data(), "abc123");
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
