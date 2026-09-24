use std::{fmt, ops::Range, path::PathBuf, str::FromStr};

use mimir_memory::{PromptCommandImage, PromptCommandStatus, SessionPromptCommand};
use mimir_types::{
    AcceptedPlanContext, GoalContext, ImageDetail, ImageSource, PlanArtifactIdentity, PluginNotice,
    PromptCommandLineRange, PromptCommandReference, PromptCommandReferenceKind, PromptCommandSkill,
    PromptCommandSubagentCompletion, PromptCommandSubagentMention, PromptCommandTextRange,
    PromptIntent, SubagentRunPresentation, TaskIntent,
};

const MAX_SESSION_WORKER_CONTEXT: usize = 8;

/// Input for one agent run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunInput {
    visible_text: String,
    references: Vec<RunReference>,
    skills: Vec<RunSkill>,
    subagent_mentions: Vec<RunSubagentMention>,
    subagent_completions: Vec<PromptCommandSubagentCompletion>,
    plugin_notices: Vec<PluginNotice>,
    session_workers: Vec<SubagentRunPresentation>,
    omitted_session_workers: usize,
    images: Vec<RunImage>,
    prompt_intent: PromptIntent,
    task_intent: TaskIntent,
    plan_markdown: Option<String>,
    subagent_role_context: Option<String>,
    prompt_command_id: Option<String>,
    execution_window: Option<crate::ExecutionWindow>,
}

/// Request-local context that model-facing delegation tools may forward to a child.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationContextSnapshot {
    pub current_request: String,
    pub references: Vec<RunReference>,
    pub skills: Vec<RunSkill>,
    pub task_intent: TaskIntent,
    pub plan_markdown: Option<String>,
    pub plan_artifact: Option<PlanArtifactIdentity>,
    pub issue_updates: Vec<String>,
    pub parent_session_mode: mimir_types::SessionMode,
    pub parent_turn_mode: mimir_types::TurnMode,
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
    text_range: Option<Range<usize>>,
}

/// A selected subagent resolved as model-only context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSubagentMention {
    visible_text: String,
    name: String,
    description: String,
    text_range: Option<Range<usize>>,
}

/// An image attachment selected in the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunImage {
    placeholder: String,
    source: ImageSource,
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
            subagent_mentions: Vec::new(),
            subagent_completions: Vec::new(),
            plugin_notices: Vec::new(),
            session_workers: Vec::new(),
            omitted_session_workers: 0,
            images: Vec::new(),
            prompt_intent: PromptIntent::Fresh,
            task_intent: TaskIntent::AutoRoute,
            plan_markdown: None,

            subagent_role_context: None,
            prompt_command_id: None,
            execution_window: None,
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

    /// Adds one selected subagent mention to this run.
    #[must_use]
    pub fn with_subagent_mention(mut self, mention: RunSubagentMention) -> Self {
        self.subagent_mentions.push(mention);
        self
    }

    /// Adds selected subagent mentions to this run.
    #[must_use]
    pub fn with_subagent_mentions(
        mut self,
        mentions: impl IntoIterator<Item = RunSubagentMention>,
    ) -> Self {
        self.subagent_mentions.extend(mentions);
        self
    }

    /// Creates hidden boundary input carrying completed background subagents
    /// and plugin status notices; neither is user instruction.
    #[must_use]
    pub fn boundary_follow_up(
        completions: impl IntoIterator<Item = PromptCommandSubagentCompletion>,
        notices: impl IntoIterator<Item = PluginNotice>,
    ) -> Self {
        let mut input = Self::continue_task("");
        input.subagent_completions.extend(completions);
        input.plugin_notices.extend(notices);
        input
    }

    /// Sets the bounded point-in-time snapshot of session workers.
    #[must_use]
    pub fn with_session_workers(
        mut self,
        subagents: impl IntoIterator<Item = SubagentRunPresentation>,
    ) -> Self {
        self.session_workers.clear();
        let mut workers = subagents.into_iter().collect::<Vec<_>>();
        workers.sort_by_key(|worker| worker.status.is_terminal());
        self.omitted_session_workers = workers.len().saturating_sub(MAX_SESSION_WORKER_CONTEXT);
        self.session_workers
            .extend(workers.into_iter().take(MAX_SESSION_WORKER_CONTEXT));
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

    /// Appends role-specific automatic context after selected references and skills.
    #[must_use]
    pub fn with_subagent_role_context(mut self, context: impl Into<String>) -> Self {
        self.subagent_role_context = Some(context.into());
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
        Self::new(visible_text).with_task_intent(TaskIntent::CodeTask)
    }

    /// Returns goal metadata when this input belongs to a goal.
    #[must_use]
    pub const fn goal_context(&self) -> Option<&GoalContext> {
        match &self.task_intent {
            TaskIntent::Goal { goal } => Some(goal),
            _ => None,
        }
    }

    /// Creates run input for implementing an accepted plan artifact.
    #[must_use]
    pub fn accepted_plan_artifact(
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        artifact: PlanArtifactIdentity,
    ) -> Self {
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
        artifact: PlanArtifactIdentity,
    ) -> Self {
        Self::new(visible_text)
            .with_task_intent(TaskIntent::PlanImplement { artifact, context })
            .with_plan_markdown(plan_markdown)
    }

    /// Creates run input for refining the current saved plan artifact.
    #[must_use]
    pub fn plan_refinement_artifact(
        visible_text: impl Into<String>,
        current_plan_markdown: impl Into<String>,
        artifact: PlanArtifactIdentity,
    ) -> Self {
        Self::new(visible_text)
            .with_task_intent(TaskIntent::PlanRefine {
                artifact,
                default_new: false,
            })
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

    /// Replaces only the user-visible text while preserving every typed attachment.
    #[must_use]
    pub fn with_visible_text(mut self, visible_text: impl Into<String>) -> Self {
        self.visible_text = visible_text.into();
        self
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

    /// Returns selected subagent mentions for this run.
    #[must_use]
    pub fn subagent_mentions(&self) -> &[RunSubagentMention] {
        &self.subagent_mentions
    }

    /// Returns exact selected skill and subagent occurrence ranges.
    pub fn selected_mention_ranges(&self) -> impl Iterator<Item = &Range<usize>> {
        self.skills.iter().filter_map(RunSkill::text_range).chain(
            self.subagent_mentions
                .iter()
                .filter_map(RunSubagentMention::text_range),
        )
    }

    /// Returns background subagent completions supplied to the model.
    #[must_use]
    pub fn subagent_completions(&self) -> &[PromptCommandSubagentCompletion] {
        &self.subagent_completions
    }

    /// Returns plugin status notices supplied to the model.
    #[must_use]
    pub fn plugin_notices(&self) -> &[PluginNotice] {
        &self.plugin_notices
    }

    /// Returns whether this input carries boundary updates rather than only user text.
    #[must_use]
    pub fn has_boundary_updates(&self) -> bool {
        !self.subagent_completions.is_empty() || !self.plugin_notices.is_empty()
    }

    /// Returns the point-in-time session worker snapshot.
    #[must_use]
    pub fn session_workers(&self) -> &[SubagentRunPresentation] {
        &self.session_workers
    }

    /// Returns the number of session workers omitted from the bounded reminder.
    #[must_use]
    pub fn omitted_session_workers(&self) -> usize {
        self.omitted_session_workers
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

    #[must_use]
    pub(crate) fn subagent_role_context(&self) -> Option<&str> {
        self.subagent_role_context.as_deref()
    }

    /// Returns plan guidance text when this run is plan-specific.
    #[must_use]
    pub(crate) fn plan_guidance(&self, cwd: &std::path::Path) -> Option<String> {
        crate::plan_guidance::render(&self.task_intent, self.plan_markdown.as_deref(), cwd)
    }

    #[must_use]
    pub(crate) fn model_text(&self) -> String {
        if self.visible_text.is_empty() && self.has_boundary_updates() {
            return String::new();
        }
        match self.prompt_intent {
            PromptIntent::RealtimeFollowUp => realtime_follow_up_text(&self.visible_text),
            PromptIntent::Continue => issue_update_text(&self.visible_text),
            PromptIntent::Fresh | PromptIntent::Ask => issue_description_text(&self.visible_text),
        }
    }

    /// Captures only typed request-local values safe for delegation.
    #[must_use]
    pub fn delegation_context(
        &self,
        parent_session_mode: mimir_types::SessionMode,
        parent_turn_mode: mimir_types::TurnMode,
        history: &[mimir_types::Message],
    ) -> DelegationContextSnapshot {
        let issue_updates = authored_issue_updates(history, Some(&self.visible_text));
        let plan_artifact = match &self.task_intent {
            TaskIntent::PlanImplement { artifact, .. }
            | TaskIntent::PlanRefine { artifact, .. } => Some(artifact.clone()),
            _ => None,
        };
        DelegationContextSnapshot {
            current_request: self.visible_text.clone(),
            references: self.references.clone(),
            skills: self.skills.clone(),
            task_intent: self.task_intent.clone(),
            plan_markdown: self.plan_markdown.clone(),
            plan_artifact,
            issue_updates,
            parent_session_mode,
            parent_turn_mode,
        }
    }

    /// Uses an absolute execution window for this run.
    #[must_use]
    pub fn with_execution_window(mut self, window: crate::ExecutionWindow) -> Self {
        self.execution_window = Some(window);
        self
    }

    /// Returns the absolute execution window, when bounded.
    #[must_use]
    pub const fn execution_window(&self) -> Option<&crate::ExecutionWindow> {
        self.execution_window.as_ref()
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
            subagents: self
                .subagent_mentions()
                .iter()
                .map(PromptCommandSubagentMention::from)
                .collect(),
            subagent_completions: self.subagent_completions().to_vec(),
            plugin_notices: self.plugin_notices.clone(),
            images: self.images().iter().map(PromptCommandImage::from).collect(),
            prompt_intent: self.prompt_intent(),
            task_intent: self.task_intent().clone(),
        }
    }

    #[must_use]
    pub(crate) fn with_effective_visible_text(mut self, visible_text: String) -> Self {
        self.visible_text = visible_text;
        self
    }
}
impl RunImage {
    /// Creates a run image attachment from a source descriptor.
    #[must_use]
    pub fn new(placeholder: impl Into<String>, source: ImageSource) -> Self {
        Self {
            placeholder: placeholder.into(),
            source,
        }
    }

    /// Creates a run image attachment from a local file path.
    #[must_use]
    pub fn local_path(
        placeholder: impl Into<String>,
        path: impl Into<String>,
        detail: Option<ImageDetail>,
    ) -> Self {
        Self::new(placeholder, ImageSource::local_path(path, detail))
    }

    /// Creates a run image attachment from a session artifact path.
    #[must_use]
    pub fn session_artifact(
        placeholder: impl Into<String>,
        path: impl Into<String>,
        detail: Option<ImageDetail>,
    ) -> Self {
        Self::new(placeholder, ImageSource::session_artifact(path, detail))
    }

    /// Returns the user-visible image placeholder.
    #[must_use]
    pub fn placeholder(&self) -> &str {
        &self.placeholder
    }

    /// Returns the image source descriptor.
    #[must_use]
    pub const fn source(&self) -> &ImageSource {
        &self.source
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
        text_range: Option<Range<usize>>,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            name: name.into(),
            path,
            text_range,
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

    /// Returns the exact byte range selected in the visible prompt, when present.
    #[must_use]
    pub fn text_range(&self) -> Option<&Range<usize>> {
        self.text_range.as_ref()
    }
}

impl RunSubagentMention {
    /// Creates a selected subagent mention.
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        name: impl Into<String>,
        description: impl Into<String>,
        text_range: Option<Range<usize>>,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            name: name.into(),
            description: description.into(),
            text_range,
        }
    }

    /// Returns the user-visible token that selected this subagent.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns the selected subagent name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the selected subagent description.
    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Returns the exact byte range selected in the visible prompt, when present.
    #[must_use]
    pub fn text_range(&self) -> Option<&Range<usize>> {
        self.text_range.as_ref()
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

impl From<RunReferenceKind> for PromptCommandReferenceKind {
    fn from(kind: RunReferenceKind) -> Self {
        match kind {
            RunReferenceKind::File => Self::File,
            RunReferenceKind::Directory => Self::Directory,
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

impl From<&RunSkill> for PromptCommandSkill {
    fn from(skill: &RunSkill) -> Self {
        Self {
            visible_text: skill.visible_text().to_string(),
            name: skill.name().to_string(),
            path: skill.path().map(std::path::Path::to_path_buf),
            text_range: skill.text_range().map(|range| PromptCommandTextRange {
                start: range.start,
                end: range.end,
            }),
        }
    }
}

impl From<&RunSubagentMention> for PromptCommandSubagentMention {
    fn from(mention: &RunSubagentMention) -> Self {
        Self {
            visible_text: mention.visible_text().to_string(),
            name: mention.name().to_string(),
            description: mention.description().to_string(),
            text_range: mention.text_range().map(|range| PromptCommandTextRange {
                start: range.start,
                end: range.end,
            }),
        }
    }
}

impl From<&RunImage> for PromptCommandImage {
    fn from(image: &RunImage) -> Self {
        Self {
            placeholder: image.placeholder().to_string(),
            source: image.source().clone(),
        }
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

/// User-authored requests retained through structural checkpoints.
pub(crate) fn authored_issue_updates(
    history: &[mimir_types::Message],
    current_request: Option<&str>,
) -> Vec<String> {
    let mut authored = Vec::new();
    for message in history {
        let mimir_types::Message::User(user) = message else {
            continue;
        };
        let is_checkpoint = user
            .details
            .get("history_checkpoint")
            .and_then(serde_json::Value::as_bool)
            == Some(true);
        if is_checkpoint {
            authored.extend(
                user.details
                    .get(crate::history_compression::CHECKPOINT_ISSUE_UPDATES_KEY)
                    .and_then(serde_json::Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_string),
            );
            continue;
        }
        if user.details.get("checkpoint_artifacts").is_none() {
            let text = message.display_text();
            if !text.trim().is_empty() && current_request != Some(text.as_str()) {
                authored.push(text);
            }
        }
    }
    crate::history_compression::bounded_issue_updates(authored)
}

fn issue_description_text(text: &str) -> String {
    format!("<issue_description>\n{}\n</issue_description>", text.trim())
}

fn issue_update_text(text: &str) -> String {
    format!("<issue_update>\n{}\n</issue_update>", text.trim())
}

pub(crate) fn realtime_follow_up_text(text: &str) -> String {
    format!(
        "<issue_update>\n<real_time_follow_up>\n{}\n</real_time_follow_up>\n</issue_update>",
        text.trim()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_identity() -> PlanArtifactIdentity {
        PlanArtifactIdentity::new("plan-1", "session-plan", "session plan")
    }

    #[test]
    fn accepted_plan_artifact_records_plan_task_intent() {
        let input = RunInput::accepted_plan_artifact(
            "# Requirements\nShip the state machine",
            AcceptedPlanContext::CurrentSession,
            plan_identity(),
        );

        assert_eq!(
            input.task_intent(),
            &TaskIntent::PlanImplement {
                artifact: plan_identity(),
                context: AcceptedPlanContext::CurrentSession,
            }
        );
    }

    #[test]
    fn delegation_context_keeps_plan_identity_and_bounded_user_request_chain() {
        let identity = plan_identity();
        let input = RunInput::plan_refinement_artifact(
            "review the implementation",
            "# Accepted spec\nDo the work",
            identity.clone(),
        );
        let history = vec![
            mimir_types::Message::user("<issue_description>Original task</issue_description>"),
            mimir_types::Message::assistant("assistant reasoning must stay private"),
            mimir_types::Message::user("<issue_update>Accepted direct replacement</issue_update>"),
        ];
        let snapshot = input.delegation_context(
            mimir_types::SessionMode::Build,
            mimir_types::TurnMode::Build(mimir_types::BuildSubmode::Code),
            &history,
        );

        assert_eq!(snapshot.plan_artifact, Some(identity));
        assert_eq!(snapshot.issue_updates.len(), 2);
        assert!(snapshot.issue_updates[0].contains("Original task"));
        assert!(snapshot.issue_updates[1].contains("Accepted direct replacement"));
        assert!(
            snapshot
                .issue_updates
                .iter()
                .all(|item| !item.contains("assistant reasoning"))
        );
        let checkpoint = mimir_types::Message::user_with_details(
            "<issue_update>generated checkpoint must not delegate</issue_update>",
            serde_json::json!({
                "history_checkpoint": true,
                "checkpoint_issue_updates": [
                    "<issue_description>Original task</issue_description>",
                    "<issue_update>Accepted direct replacement</issue_update>"
                ]
            }),
        );
        let history = [history, vec![checkpoint]].concat();
        let snapshot = input.delegation_context(
            mimir_types::SessionMode::Build,
            mimir_types::TurnMode::Build(mimir_types::BuildSubmode::Code),
            &history,
        );
        assert_eq!(snapshot.issue_updates.len(), 2);
        assert!(
            snapshot
                .issue_updates
                .iter()
                .all(|item| !item.contains("generated checkpoint"))
        );
    }

    #[test]
    fn accepted_plan_context_guidance_cases_are_distinct() {
        struct Case {
            name: &'static str,
            context: AcceptedPlanContext,
            expected_prefix: &'static str,
            expected_plan_block: &'static str,
        }

        for case in [
            Case {
                name: "accepted_plan_task_renders_fresh_context_guidance",
                context: AcceptedPlanContext::FreshSession,
                expected_prefix: "Implement the plan in a fresh context",
                expected_plan_block: "[FRESH_SESSION_PLAN]\nPlan body",
            },
            Case {
                name: "accepted_plan_task_renders_current_session_guidance",
                context: AcceptedPlanContext::CurrentSession,
                expected_prefix: "The user accepted the saved plan",
                expected_plan_block: "[CURRENT_SESSION_PLAN]\nPlan body",
            },
        ] {
            let input =
                RunInput::accepted_plan_artifact("Plan body", case.context, plan_identity());
            let guidance = input
                .plan_guidance(std::path::Path::new("/repo"))
                .expect("accepted plan must produce guidance");

            assert!(
                guidance.contains(case.expected_prefix),
                "case: {} missing context contract",
                case.name
            );
            assert!(
                guidance.contains(case.expected_plan_block),
                "case: {} missing exact plan block",
                case.name
            );
        }
    }

    #[test]
    fn accepted_plan_artifact_guidance_uses_update_status_not_plan_markers() {
        let input = RunInput::accepted_plan_artifact(
            "Plan body",
            AcceptedPlanContext::CurrentSession,
            plan_identity(),
        );
        let guidance = input
            .plan_guidance(std::path::Path::new("/repo"))
            .expect("plan guidance");

        assert!(guidance.contains("[ACCEPTED_PLAN_FILE]\n/repo/.mimir/plans/session-plan.md"));
        assert!(guidance.contains("`update_status` is the live work-status surface"));
        assert!(guidance.contains("One `in_progress` item is normal for direct work"));
        assert!(
            guidance.contains("Use multiple only while independent stages are actually concurrent")
        );
        assert!(
            guidance.contains("Edit the accepted plan file only when the user explicitly asks")
        );
        assert!(!guidance.contains("Status markers are:"));
        assert!(!guidance.contains("`[*]`"));
    }

    #[test]
    fn plan_refinement_input_records_typed_task_intent() {
        let artifact = plan_identity();
        let input = RunInput::plan_refinement_artifact(
            "tighten the tests",
            "# Testing\nRun cargo test",
            artifact.clone(),
        );

        assert_eq!(input.visible_text(), "tighten the tests");
        assert_eq!(
            input.task_intent(),
            &TaskIntent::PlanRefine {
                artifact,
                default_new: false
            }
        );
    }

    #[test]
    fn plan_refinement_task_renders_saved_plan_guidance() {
        let input = RunInput::plan_refinement_artifact(
            "tighten the tests",
            "# Testing\nRun cargo test",
            plan_identity(),
        );
        let guidance = input
            .plan_guidance(std::path::Path::new("/repo"))
            .expect("plan guidance");

        assert!(guidance.contains("related feedback refines this artifact"));
        assert!(guidance.contains("Current plan file: /repo/.mimir/plans/session-plan.md"));
        assert!(guidance.contains("Current saved plan:\n# Testing\nRun cargo test"));
        assert!(guidance.contains("source of truth"));
        assert!(guidance.contains("include_anchors=true"));
        assert!(guidance.contains("intermediate_answer"));
    }

    #[test]
    fn saved_plan_default_round_trips_and_old_refinement_requests_remain_readable() {
        let old = TaskIntent::PlanRefine {
            artifact: plan_identity(),
            default_new: false,
        };
        let value = serde_json::to_value(&old).unwrap();
        assert!(value.get("default_new").is_none());
        assert_eq!(serde_json::from_value::<TaskIntent>(value).unwrap(), old);
        let input = RunInput::new("Plan another task").with_task_intent(TaskIntent::PlanRefine {
            artifact: plan_identity(),
            default_new: true,
        });
        let command = input.prompt_command("plan-next", PromptCommandStatus::Started);
        let restored: SessionPromptCommand =
            serde_json::from_value(serde_json::to_value(command).unwrap()).unwrap();
        assert_eq!(&restored.task_intent, input.task_intent());
        assert!(
            input
                .plan_guidance(std::path::Path::new("/repo"))
                .unwrap()
                .contains("Default to a fresh planning task")
        );
    }

    #[test]
    fn plain_input_uses_fresh_autoroute_intent() {
        let input = RunInput::new("explain the diff");

        assert_eq!(input.visible_text(), "explain the diff");
        assert!(input.references().is_empty());
        assert!(input.skills().is_empty());
        assert!(input.subagent_mentions().is_empty());
        assert_eq!(input.prompt_intent(), PromptIntent::Fresh);
        assert_eq!(input.task_intent(), &TaskIntent::AutoRoute);

        assert_eq!(
            input.model_text(),
            "<issue_description>\nexplain the diff\n</issue_description>"
        );
    }

    #[test]
    fn code_task_input_records_code_task_intent() {
        let input = RunInput::code_task("initialize the repo");

        assert_eq!(input.visible_text(), "initialize the repo");
        assert_eq!(input.task_intent(), &TaskIntent::CodeTask);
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
            Some(5..12),
        );
        let subagent =
            RunSubagentMention::new("@explore", "explore", "Find relevant code", Some(18..26));
        let input = RunInput::new("ship @deploy with @explore")
            .with_reference(reference.clone())
            .with_skill(skill.clone())
            .with_subagent_mention(subagent.clone())
            .with_image(RunImage::local_path(
                "[Image #1]",
                "/tmp/image.png",
                Some(ImageDetail::High),
            ))
            .realtime_follow_up()
            .with_prompt_command_id("prompt-1");

        let command = input.prompt_command("prompt-1", PromptCommandStatus::Queued);
        let restored: SessionPromptCommand =
            serde_json::from_value(serde_json::to_value(command).unwrap()).unwrap();

        assert_eq!(restored.text, "ship @deploy with @explore");
        assert_eq!(restored.command_id, "prompt-1");
        assert_eq!(restored.prompt_intent, PromptIntent::RealtimeFollowUp);
        assert_eq!(restored.references.len(), 1);
        assert_eq!(
            restored.references[0].visible_text,
            reference.visible_text()
        );
        assert_eq!(restored.references[0].path, reference.path());
        assert_eq!(
            restored.references[0].kind,
            PromptCommandReferenceKind::File
        );
        assert_eq!(
            restored.references[0].line_range,
            Some(PromptCommandLineRange { start: 3, end: 5 })
        );
        assert_eq!(restored.skills.len(), 1);
        assert_eq!(restored.skills[0].visible_text, skill.visible_text());
        assert_eq!(restored.skills[0].name, skill.name());
        assert_eq!(restored.skills[0].path.as_deref(), skill.path());
        assert_eq!(
            restored.skills[0].text_range,
            Some(PromptCommandTextRange { start: 5, end: 12 })
        );
        assert_eq!(restored.subagents.len(), 1);
        assert_eq!(restored.subagents[0].visible_text, subagent.visible_text());
        assert_eq!(restored.subagents[0].name, subagent.name());
        assert_eq!(restored.subagents[0].description, subagent.description());
        assert_eq!(
            restored.subagents[0].text_range,
            Some(PromptCommandTextRange { start: 18, end: 26 })
        );

        assert_eq!(restored.images.len(), 1);
        assert_eq!(restored.images[0].placeholder, "[Image #1]");
        assert_eq!(
            restored.images[0].source,
            ImageSource::local_path("/tmp/image.png", Some(ImageDetail::High))
        );
    }

    #[test]
    fn prompt_command_round_trips_hidden_subagent_completions() {
        let completion = PromptCommandSubagentCompletion::new(
            "agent-42",
            "explore",
            "Trace auth callers",
            mimir_types::SubagentRunStatus::Completed,
            "Found the call graph",
        )
        .with_changed_files(["src/auth.rs".to_string()], 2)
        .with_result_truncated(true);
        let input = RunInput::boundary_follow_up([completion.clone()], []);

        assert!(input.model_text().is_empty());
        let command = input.prompt_command("prompt-1", PromptCommandStatus::Completed);
        assert!(command.text.is_empty());
        assert_eq!(command.subagent_completions.len(), 1);

        let restored: SessionPromptCommand =
            serde_json::from_value(serde_json::to_value(command).unwrap()).unwrap();

        assert!(restored.text.is_empty());
        assert_eq!(restored.prompt_intent, PromptIntent::Continue);
        assert_eq!(restored.subagent_completions, [completion]);
    }

    #[test]
    fn prompt_command_round_trips_plugin_notices() {
        let notice = mimir_types::PluginNotice {
            plugin: "tracker".into(),
            name: "Tracker".into(),
            key: "task-7".into(),
            title: "Task 7 review finished".into(),
            body: "Review passed.".into(),
            wake: true,
        };
        let input = RunInput::boundary_follow_up([], [notice.clone()]);

        assert!(input.model_text().is_empty());
        let command = input.prompt_command("prompt-1", PromptCommandStatus::Started);
        let value = serde_json::to_value(&command).unwrap();
        assert_eq!(value["pluginNotices"][0]["title"], "Task 7 review finished");
        let mut legacy = value.clone();
        let restored: SessionPromptCommand = serde_json::from_value(value).unwrap();
        assert_eq!(restored.plugin_notices, [notice]);
        // Notices saved before names and wake existed still load.
        let saved = legacy["pluginNotices"][0].as_object_mut().unwrap();
        saved.remove("name");
        saved.remove("wake");
        let restored: SessionPromptCommand = serde_json::from_value(legacy).unwrap();
        assert!(restored.plugin_notices[0].name.is_empty());
        assert!(!restored.plugin_notices[0].wake);

        let ordinary =
            RunInput::new("hello").prompt_command("prompt-2", PromptCommandStatus::Queued);
        let value = serde_json::to_value(&ordinary).unwrap();
        assert!(
            value.get("pluginNotices").is_none(),
            "commands without notices keep their existing shape"
        );
    }

    #[test]
    fn session_worker_snapshot_is_bounded_and_replaced_on_refresh() {
        let subagents = (0..10).map(|index| {
            SubagentRunPresentation::new(
                format!("agent-{index}"),
                "explore",
                "Inspect the current task",
                mimir_types::SubagentRunStatus::Running,
            )
        });
        let input = RunInput::new("steer this")
            .realtime_follow_up()
            .with_session_workers(subagents);
        assert_eq!(input.session_workers().len(), MAX_SESSION_WORKER_CONTEXT);
        assert_eq!(input.omitted_session_workers(), 2);

        let input = input.with_session_workers([SubagentRunPresentation::new(
            "agent-current",
            "explore",
            "Current snapshot",
            mimir_types::SubagentRunStatus::Running,
        )]);

        assert_eq!(input.session_workers().len(), 1);
        assert_eq!(input.omitted_session_workers(), 0);
        assert_eq!(input.session_workers()[0].agent_id, "agent-current");
    }

    #[test]
    fn session_worker_snapshot_prioritizes_active_workers_before_truncation() {
        let workers = (0..10).map(|index| {
            SubagentRunPresentation::new(
                format!("agent-{index}"),
                "review",
                "Review assignment",
                if index == 9 {
                    mimir_types::SubagentRunStatus::Queued
                } else {
                    mimir_types::SubagentRunStatus::Completed
                },
            )
        });
        let input = RunInput::new("follow up").with_session_workers(workers);
        assert_eq!(input.session_workers()[0].agent_id, "agent-9");
        assert_eq!(input.session_workers()[1].agent_id, "agent-0");
        assert_eq!(input.omitted_session_workers(), 2);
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
            Some(4..11),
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
    fn input_records_selected_subagents() {
        let mention = RunSubagentMention::new(
            "@explore",
            "explore",
            "Search and analyze the codebase",
            Some(4..12),
        );
        let input = RunInput::new("use @explore").with_subagent_mention(mention.clone());

        assert_eq!(input.subagent_mentions(), &[mention]);
        assert_eq!(input.subagent_mentions()[0].visible_text(), "@explore");
        assert_eq!(input.subagent_mentions()[0].name(), "explore");
    }

    #[test]
    fn line_range_parses_prompt_suffixes() {
        assert_eq!("7".parse::<LineRange>(), Ok(LineRange::new(7, 7)));
        assert_eq!("2-8".parse::<LineRange>(), Ok(LineRange::new(2, 8)));
        assert!("".parse::<LineRange>().is_err());
        assert!("two".parse::<LineRange>().is_err());
    }
}
