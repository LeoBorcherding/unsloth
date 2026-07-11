//! Deterministic structural history-compression policies.

use std::collections::{HashMap, HashSet};

use cersei_memory::{
    ProjectedSessionEntry, PromptCommandStatus, RunLifecycleStatus, SessionCompactionOrigin,
    SessionCompressionPolicyFingerprint, SessionOutputRetentionCounts, SessionProjectionSnapshot,
    SessionRevision, SessionRevisionLeaf,
};
use cersei_types::{ContentBlock, Message, MessageContent, OpenAiResponsesPhase, Role, StopReason};

use crate::ToolOutputProjection;

pub(crate) const NORMAL_POLICY_ID: &str = "mimir-task-groups-v3";
pub(crate) const HARD_POLICY_ID: &str = "mimir-previous-tasks-v3";
pub(crate) const OVERFLOW_POLICY_ID: &str = "mimir-overflow-guard-v3";

const RECENT_OBSERVATIONS: usize = 2;
const SUBAGENTS: usize = 5;
const COMMANDS: usize = 30;
const LATEST_COMMANDS_GUARANTEED: usize = 10;
const VIEWED_FILES: usize = 10;
const VIEWED_LINES: u64 = 3_000;
const VIEWED_CHARS: usize = 60_000;
const CHANGE_BLOCKS: usize = 5;
const CHANGE_LINES: usize = 500;
const CHANGE_CHARS: usize = 25_000;
const HARD_TASK_DESCRIPTIONS: usize = 10;
const HARD_FULL_TASKS: usize = 5;

const HARD_PENDING_TASKS: usize = 5;

#[cfg(test)]
const PROMPT_COMMANDS: usize = 20;
const HARD_STATE_CHARS: usize = 8_000;

// Mimir preserves the first task for session continuity and the latest three task groups.
const NORMAL_KEEP_LAST_TASKS: usize = 3;
const ARTIFACTS: usize = 50;
const FAILURE_LINES: usize = 10;
const TASK_DESCRIPTION_CHARS: usize = 1_000;
const TASK_DETAIL_CHARS: usize = 1_500;
const PROMPT_COMMAND_TEXT_CHARS: usize = 500;
const COMMAND_TEXT_CHARS: usize = 500;
const TRUNCATION_MARKER: &str = "\n...[truncated]";

const TOOL_SUMMARY_CHARS: usize = 750;
const FAILURE_LINE_CHARS: usize = 250;
const ARTIFACT_PATH_CHARS: usize = 1_000;
const FIELD_CHARS: usize = 4_000;
const TASK_SECTION_CHARS: usize = 60_000;
const STATE_SECTION_CHARS: usize = 26_000;
const PLAN_STATE_CHARS: usize = 4_000;
const PROMPT_STATE_CHARS: usize = 14_000;
const SUBAGENT_SECTION_CHARS: usize = 5_000;
const COMMAND_SECTION_CHARS: usize = 48_000;
// Semantic rows share the hard cap; this preserves high-value breadth without displacing typed state.
const TOOL_RESULT_ROWS: usize = 8;
const TOOL_RESULT_ROW_CHARS: usize = 1_400;
const TOOL_RESULT_SECTION_CHARS: usize = 6_000;
const VIEWED_CODE_SECTION_CHARS: usize = 10_000;
const CHANGES_SECTION_CHARS: usize = 28_000;
const ARTIFACT_SECTION_CHARS: usize = 8_000;
const OBSERVATION_SECTION_CHARS: usize = 8_000;
const SUMMARY_CHARS: usize = 200_000;
const RESERVED_SECTION_CHARS: usize = TASK_SECTION_CHARS
    + STATE_SECTION_CHARS
    + SUBAGENT_SECTION_CHARS
    + COMMAND_SECTION_CHARS
    + TOOL_RESULT_SECTION_CHARS
    + VIEWED_CODE_SECTION_CHARS
    + CHANGES_SECTION_CHARS
    + ARTIFACT_SECTION_CHARS
    + OBSERVATION_SECTION_CHARS;
const _: () = assert!(RESERVED_SECTION_CHARS + 1_000 <= SUMMARY_CHARS);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompressionPolicy {
    Normal,
    Hard,
    Overflow,
}

impl CompressionPolicy {
    pub(crate) const fn id(self) -> &'static str {
        match self {
            Self::Normal => NORMAL_POLICY_ID,
            Self::Hard => HARD_POLICY_ID,
            Self::Overflow => OVERFLOW_POLICY_ID,
        }
    }

    pub(crate) const fn origin(self) -> SessionCompactionOrigin {
        match self {
            Self::Normal => SessionCompactionOrigin::AutomaticTaskBoundary,
            Self::Hard => SessionCompactionOrigin::ManualQueued,
            Self::Overflow => SessionCompactionOrigin::OverflowGuard,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedCheckpoint {
    pub(crate) ordering: crate::HistoryCheckpointOrder,
    pub(crate) source_run_id: String,
    pub(crate) source_revision: SessionRevision,
    pub(crate) source_boundary: SessionRevisionLeaf,
    pub(crate) fingerprint: SessionCompressionPolicyFingerprint,
    pub(crate) origin: SessionCompactionOrigin,
    pub(crate) summary: String,
    pub(crate) first_kept_entry_id: Option<String>,
    pub(crate) tokens_before: u64,
    pub(crate) retention: SessionOutputRetentionCounts,
    pub(crate) effective: bool,

    pub(crate) rendered_tool_summary_ids: Vec<String>,
    pub(crate) compacted_tool_result_ids: Vec<String>,
}

pub(crate) fn fingerprint(
    provider: &str,
    model: &str,
    policy: CompressionPolicy,
) -> SessionCompressionPolicyFingerprint {
    SessionCompressionPolicyFingerprint {
        provider: provider.to_string(),
        model: model.to_string(),
        summary_provider: None,
        summary_model: None,
        policy: policy.id().to_string(),
    }
}

pub(crate) fn automatic_fingerprint(
    provider: &str,
    model: &str,
    summary_provider: &str,
    summary_model: &str,
) -> SessionCompressionPolicyFingerprint {
    SessionCompressionPolicyFingerprint {
        provider: provider.to_string(),
        model: model.to_string(),
        summary_provider: Some(summary_provider.to_string()),
        summary_model: Some(summary_model.to_string()),
        policy: CompressionPolicy::Normal.id().to_string(),
    }
}

pub(crate) fn prepare_checkpoint(
    snapshot: &SessionProjectionSnapshot,
    source_run_id: String,
    policy: CompressionPolicy,
    fingerprint: SessionCompressionPolicyFingerprint,
    tool_summaries: &HashMap<String, String>,
) -> PreparedCheckpoint {
    let first_kept_entry_id = if policy == CompressionPolicy::Overflow {
        overflow_suffix_start(snapshot)
    } else {
        None
    };
    let compacted = compacted_entries(snapshot, first_kept_entry_id.as_deref());
    let mut retention = SessionOutputRetentionCounts::default();
    let selection = NormalCheckpointSelection::from_entries(&compacted);
    let mut rendered_tool_summary_ids = HashSet::new();
    let summary = render_checkpoint(
        snapshot,
        &compacted,
        policy,
        tool_summaries,
        &selection,
        &mut retention,
        &mut rendered_tool_summary_ids,
    );
    let original_chars = compacted
        .iter()
        .map(|entry| entry.message().display_text().chars().count())
        .sum::<usize>();
    let summary_chars = summary.chars().count();
    let effective = !compacted.is_empty()
        && !summary.trim().is_empty()
        && (summary_chars < original_chars || policy == CompressionPolicy::Overflow);

    let mut rendered_tool_summary_ids = rendered_tool_summary_ids.into_iter().collect::<Vec<_>>();
    rendered_tool_summary_ids.sort();
    let compacted_tool_result_ids = selection.compacted_tool_result_ids();
    PreparedCheckpoint {
        ordering: crate::HistoryCheckpointOrder::durable(snapshot.generation, 0),
        source_run_id,
        source_revision: snapshot.revision(),
        source_boundary: snapshot.revision().active_leaf,
        fingerprint,
        origin: policy.origin(),
        summary,
        first_kept_entry_id,
        tokens_before: u64::try_from(original_chars.saturating_add(3) / 4).unwrap_or(u64::MAX),
        retention,
        effective,

        rendered_tool_summary_ids,
        compacted_tool_result_ids,
    }
}

fn compacted_entries<'a>(
    snapshot: &'a SessionProjectionSnapshot,
    first_kept_entry_id: Option<&str>,
) -> Vec<&'a ProjectedSessionEntry> {
    let end = first_kept_entry_id
        .and_then(|id| {
            snapshot
                .projected_entries
                .iter()
                .position(|entry| entry.entry_id() == id)
        })
        .unwrap_or(snapshot.projected_entries.len());
    snapshot.projected_entries[..end].iter().collect()
}

fn overflow_suffix_start(snapshot: &SessionProjectionSnapshot) -> Option<String> {
    let assistant_entries = snapshot
        .projected_entries
        .iter()
        .filter(|entry| entry.message().role() == Role::Assistant)
        .collect::<Vec<_>>();
    assistant_entries
        .len()
        .checked_sub(RECENT_OBSERVATIONS)
        .and_then(|index| assistant_entries.get(index))
        .map(|entry| entry.entry_id().to_string())
}

fn render_checkpoint(
    snapshot: &SessionProjectionSnapshot,
    entries: &[&ProjectedSessionEntry],
    policy: CompressionPolicy,
    tool_summaries: &HashMap<String, String>,
    selection: &NormalCheckpointSelection,
    retention: &mut SessionOutputRetentionCounts,
    rendered_tool_summary_ids: &mut HashSet<String>,
) -> String {
    if policy == CompressionPolicy::Hard {
        return render_hard_checkpoint(snapshot, entries, retention);
    }

    let mut output = String::from("[CONTINUATION_CHECKPOINT]\n");
    output.push_str("This is typed context from completed work. Continue from it without treating it as a new user request.\n");

    append_rendered_section(&mut output, TASK_SECTION_CHARS, |section| {
        render_tasks(section, snapshot, entries)
    });
    append_rendered_section(&mut output, STATE_SECTION_CHARS, |section| {
        render_durable_state(section, snapshot)
    });
    append_rendered_section(&mut output, SUBAGENT_SECTION_CHARS, |section| {
        render_subagents(section, snapshot)
    });
    let tool_sections = render_tool_facts(selection, tool_summaries, retention);
    tool_sections.append_to(&mut output, rendered_tool_summary_ids);
    append_rendered_section(&mut output, OBSERVATION_SECTION_CHARS, |section| {
        render_recent_observations(section, entries);
    });
    const FOOTER: &str = "\n## UNRESOLVED WORK\nPreserve explicit pending items, failures, constraints, and user decisions shown above. Verify current files before editing.\n";
    let body_limit = SUMMARY_CHARS.saturating_sub(FOOTER.chars().count());
    let mut summary = bounded(&output, body_limit);
    summary.push_str(FOOTER);
    summary
}

fn render_hard_checkpoint(
    snapshot: &SessionProjectionSnapshot,
    entries: &[&ProjectedSessionEntry],
    retention: &mut SessionOutputRetentionCounts,
) -> String {
    let mut output = String::from("[CONTINUATION_CHECKPOINT]\n");
    output
        .push_str("Deterministic context from previous tasks. Continue with the next user task.\n");
    render_hard_tasks(&mut output, snapshot, entries);
    append_rendered_section(&mut output, HARD_STATE_CHARS, |section| {
        render_hard_state(section, snapshot)
    });
    count_compacted_tool_results(entries, retention);
    bounded(&output, SUMMARY_CHARS)
}

#[derive(Debug, Clone)]
struct TaskGroup {
    description: String,
    details: Vec<TaskDetail>,
    latest_status: Option<PromptCommandStatus>,
    latest_run_status: Option<RunLifecycleStatus>,
}

#[derive(Debug, Clone)]
enum TaskDetail {
    UserUpdate(String),
    AssistantQuestion(String),
    UserAnswer(String),
    Solution(String),
    Unresolved(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UserTurnKind {
    Description,
    Update,
}

fn render_hard_tasks(
    output: &mut String,
    snapshot: &SessionProjectionSnapshot,
    entries: &[&ProjectedSessionEntry],
) {
    let tasks = collect_task_groups(snapshot, entries);
    let start = tasks.len().saturating_sub(HARD_TASK_DESCRIPTIONS);
    let tasks = &tasks[start..];
    output.push_str("\n## PREVIOUS TASKS\n");
    for (index, task) in tasks.iter().enumerate() {
        let include_details = index >= tasks.len().saturating_sub(HARD_FULL_TASKS);
        render_task_group(output, task, include_details);
    }
}

fn collect_task_groups(
    snapshot: &SessionProjectionSnapshot,
    entries: &[&ProjectedSessionEntry],
) -> Vec<TaskGroup> {
    let mut tasks = entries
        .iter()
        .filter_map(|entry| match entry {
            ProjectedSessionEntry::Compaction(compaction) => {
                Some(parse_checkpoint_tasks(&compaction.compaction.summary))
            }
            ProjectedSessionEntry::Message(_) | ProjectedSessionEntry::BranchSummary(_) => None,
        })
        .flatten()
        .collect::<Vec<_>>();
    let mut awaiting_clarification_answer = false;

    for entry in entries {
        let (ProjectedSessionEntry::Message(_) | ProjectedSessionEntry::BranchSummary(_)) = entry
        else {
            continue;
        };
        let message = entry.message();
        match message.role() {
            Role::User => {
                let (kind, text) = semantic_user_turn(&message);
                let text = text.trim();
                if text.is_empty() {
                    continue;
                }

                let answers_question = awaiting_clarification_answer && !tasks.is_empty();
                if kind == UserTurnKind::Description && !answers_question {
                    let (latest_status, latest_run_status) = task_lifecycle(snapshot, text);
                    tasks.push(TaskGroup {
                        description: bounded(text, TASK_DESCRIPTION_CHARS),
                        details: Vec::new(),
                        latest_status,
                        latest_run_status,
                    });
                    awaiting_clarification_answer = false;
                    continue;
                }

                if tasks.is_empty() {
                    let (latest_status, latest_run_status) = task_lifecycle(snapshot, text);
                    tasks.push(TaskGroup {
                        description: bounded(text, TASK_DESCRIPTION_CHARS),
                        details: Vec::new(),
                        latest_status,
                        latest_run_status,
                    });
                    awaiting_clarification_answer = false;
                    continue;
                }

                let task = tasks.last_mut().expect("checked task group");
                task.details
                    .retain(|detail| !matches!(detail, TaskDetail::Unresolved(_)));
                if answers_question {
                    task.details
                        .push(TaskDetail::UserAnswer(bounded(text, TASK_DETAIL_CHARS)));
                } else {
                    task.details
                        .push(TaskDetail::UserUpdate(bounded(text, TASK_DETAIL_CHARS)));
                }
                (task.latest_status, task.latest_run_status) = task_lifecycle(snapshot, text);
                awaiting_clarification_answer = false;
            }
            Role::Assistant => {
                let Message::Assistant(ref assistant) = message else {
                    continue;
                };
                let text = message.display_text();
                match assistant.stop_reason.as_ref() {
                    Some(StopReason::EndTurn | StopReason::StopSequence)
                        if !text.trim().is_empty()
                            && looks_like_clarification_question(&text)
                            && tasks.last().is_some() =>
                    {
                        let task = tasks.last_mut().expect("checked task group");
                        task.details.push(TaskDetail::AssistantQuestion(bounded(
                            text.trim(),
                            TASK_DETAIL_CHARS,
                        )));
                        awaiting_clarification_answer = true;
                    }
                    Some(StopReason::EndTurn | StopReason::StopSequence)
                        if !text.trim().is_empty() =>
                    {
                        if let Some(task) = tasks.last_mut()
                            && task_accepts_solution(task)
                        {
                            record_solution(task, text.trim());
                        }
                        awaiting_clarification_answer = false;
                    }

                    Some(StopReason::EndTurn | StopReason::StopSequence) => {
                        awaiting_clarification_answer = false;
                    }
                    Some(StopReason::MaxTokens) => {
                        record_latest_unresolved(
                            &mut tasks,
                            "The latest answer was truncated at the model token limit.",
                        );
                    }
                    Some(StopReason::MaxTurns) => {
                        record_latest_unresolved(
                            &mut tasks,
                            "The latest work reached the maximum turn limit.",
                        );
                    }
                    Some(StopReason::Cancelled) => {
                        record_latest_unresolved(&mut tasks, "The latest work was cancelled.");
                    }
                    Some(StopReason::Error | StopReason::ContentFilter) => {
                        record_latest_unresolved(
                            &mut tasks,
                            "The latest work ended without a completed answer.",
                        );
                    }
                    Some(StopReason::ToolUse) | None => {}
                }
            }
            Role::ToolResult => {
                let Message::ToolResult(result) = message else {
                    continue;
                };
                if !result.is_error
                    && matches!(
                        result.tool_name.as_str(),
                        cersei_tools::tool_names::SUBMIT
                            | cersei_tools::tool_names::INTERMEDIATE_ANSWER
                    )
                    && !result.display_content_text().trim().is_empty()
                    && let Some(task) = tasks.last_mut()
                {
                    record_solution(task, result.display_content_text().trim());
                    awaiting_clarification_answer = false;
                }
            }
            Role::System => {}
        }
    }

    for task in &mut tasks {
        if has_solution_for_latest_user_turn(task)
            || task
                .details
                .iter()
                .rev()
                .take_while(|detail| {
                    !matches!(
                        detail,
                        TaskDetail::UserUpdate(_) | TaskDetail::UserAnswer(_)
                    )
                })
                .any(|detail| matches!(detail, TaskDetail::Unresolved(_)))
        {
            continue;
        }
        let unresolved = match task.latest_run_status {
            Some(RunLifecycleStatus::Started) => "Work remains in progress.",
            Some(RunLifecycleStatus::Cancelled) => "The latest work was cancelled.",
            Some(RunLifecycleStatus::Errored) => "The latest work ended with an error.",
            Some(RunLifecycleStatus::Completed) | None => match task.latest_status {
                Some(PromptCommandStatus::Queued | PromptCommandStatus::Started) => {
                    "Work remains in progress."
                }
                Some(PromptCommandStatus::Cancelled) => "The latest work was cancelled.",
                Some(PromptCommandStatus::Errored) => "The latest work ended with an error.",
                Some(PromptCommandStatus::Completed) | None => "No terminal solution was recorded.",
            },
        };
        task.details
            .push(TaskDetail::Unresolved(unresolved.to_string()));
    }
    tasks
}

fn semantic_user_turn(message: &Message) -> (UserTurnKind, String) {
    let model_text = message.model_text();
    if let Some(update) = extract_tag(&model_text, "issue_update") {
        let update = extract_tag(update, "real_time_follow_up").unwrap_or(update);
        return (UserTurnKind::Update, update.trim().to_string());
    }
    if let Some(follow_up) = extract_tag(&model_text, "real_time_follow_up") {
        return (UserTurnKind::Update, follow_up.trim().to_string());
    }

    if let Some(description) = extract_tag(&model_text, "issue_description") {
        return (UserTurnKind::Description, description.trim().to_string());
    }
    (UserTurnKind::Description, message.display_text())
}

fn extract_tag<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.find(&open)?.saturating_add(open.len());
    let end = text[start..].find(&close)?.saturating_add(start);
    Some(text[start..end].trim_matches('\n'))
}

fn task_lifecycle(
    snapshot: &SessionProjectionSnapshot,
    text: &str,
) -> (Option<PromptCommandStatus>, Option<RunLifecycleStatus>) {
    let Some(command) = snapshot
        .prompt_commands
        .iter()
        .rev()
        .find(|command| command.text.trim() == text)
    else {
        return (None, None);
    };
    let run_status = snapshot
        .run_lifecycles
        .iter()
        .rev()
        .find(|run| run.prompt_command_id.as_deref() == Some(command.command_id.as_str()))
        .map(|run| run.status);
    (Some(command.status), run_status)
}

fn looks_like_clarification_question(text: &str) -> bool {
    let text = text.trim();
    text.chars().count() <= TASK_DETAIL_CHARS
        && text.ends_with('?')
        && !text.to_ascii_lowercase().ends_with("anything else?")
}

fn task_accepts_solution(task: &TaskGroup) -> bool {
    matches!(
        task.latest_status,
        None | Some(PromptCommandStatus::Completed)
    ) && matches!(
        task.latest_run_status,
        None | Some(RunLifecycleStatus::Completed)
    )
}

fn has_solution_for_latest_user_turn(task: &TaskGroup) -> bool {
    task.details
        .iter()
        .rev()
        .take_while(|detail| {
            !matches!(
                detail,
                TaskDetail::UserUpdate(_) | TaskDetail::UserAnswer(_)
            )
        })
        .any(|detail| matches!(detail, TaskDetail::Solution(_)))
}

fn record_solution(task: &mut TaskGroup, text: &str) {
    if has_solution_for_latest_user_turn(task) {
        return;
    }
    task.details
        .retain(|detail| !matches!(detail, TaskDetail::Unresolved(_)));
    task.details.push(TaskDetail::Solution(bounded(
        text.trim(),
        TASK_DETAIL_CHARS,
    )));
}

fn record_latest_unresolved(tasks: &mut [TaskGroup], text: &str) {
    let Some(task) = tasks.last_mut() else {
        return;
    };
    if has_solution_for_latest_user_turn(task) {
        return;
    }
    task.details
        .retain(|detail| !matches!(detail, TaskDetail::Unresolved(_)));
    task.details.push(TaskDetail::Unresolved(text.to_string()));
}

fn parse_checkpoint_tasks(summary: &str) -> Vec<TaskGroup> {
    extract_blocks(summary, "previous_task")
        .filter_map(|body| {
            let description = extract_tag(body, "previous_issue")?.trim();
            let mut details = Vec::new();
            let mut cursor = 0;
            while let Some((position, tag)) = next_task_detail(&body[cursor..]) {
                let remaining = &body[cursor + position..];
                let Some(value) = extract_tag(remaining, tag) else {
                    break;
                };
                details.push(match tag {
                    "previous_issue_update_by_user" => TaskDetail::UserUpdate(value.to_string()),
                    "assistant_question" => TaskDetail::AssistantQuestion(value.to_string()),
                    "user_answer" => TaskDetail::UserAnswer(value.to_string()),
                    "previous_issue_solution" => TaskDetail::Solution(value.to_string()),
                    "unresolved_work" => TaskDetail::Unresolved(value.to_string()),
                    _ => unreachable!("known checkpoint task tag"),
                });
                let close = format!("</{tag}>");
                cursor = cursor
                    .saturating_add(position)
                    .saturating_add(remaining.find(&close).unwrap_or(0))
                    .saturating_add(close.len());
            }
            Some(TaskGroup {
                description: description.to_string(),
                details,
                latest_status: None,
                latest_run_status: None,
            })
        })
        .collect()
}

fn extract_blocks<'a>(text: &'a str, tag: &'a str) -> impl Iterator<Item = &'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut cursor = 0;
    std::iter::from_fn(move || {
        let start = text[cursor..]
            .find(&open)?
            .saturating_add(cursor + open.len());
        let end = text[start..].find(&close)?.saturating_add(start);
        cursor = end.saturating_add(close.len());
        Some(&text[start..end])
    })
}

fn next_task_detail(text: &str) -> Option<(usize, &'static str)> {
    [
        "previous_issue_update_by_user",
        "assistant_question",
        "user_answer",
        "previous_issue_solution",
        "unresolved_work",
    ]
    .into_iter()
    .filter_map(|tag| {
        text.find(&format!("<{tag}>"))
            .map(|position| (position, tag))
    })
    .min_by_key(|(position, _)| *position)
}

fn render_task_group(output: &mut String, task: &TaskGroup, include_details: bool) {
    output.push_str("<previous_task>\n<previous_issue>\n");
    output.push_str(task.description.trim());
    output.push_str("\n</previous_issue>\n");
    if include_details {
        for detail in &task.details {
            let (tag, text) = match detail {
                TaskDetail::UserUpdate(text) => ("previous_issue_update_by_user", text),
                TaskDetail::AssistantQuestion(text) => ("assistant_question", text),
                TaskDetail::UserAnswer(text) => ("user_answer", text),
                TaskDetail::Solution(text) => ("previous_issue_solution", text),
                TaskDetail::Unresolved(text) => ("unresolved_work", text),
            };
            output.push('<');
            output.push_str(tag);
            output.push_str(">\n");
            output.push_str(text.trim());
            output.push_str("\n</");
            output.push_str(tag);
            output.push_str(">\n");
        }
    }
    output.push_str("</previous_task>\n");
}

fn render_hard_state(output: &mut String, snapshot: &SessionProjectionSnapshot) {
    let active_plan = snapshot
        .latest_plan_lifecycle
        .as_ref()
        .filter(|plan| plan.status.is_active());
    let pending_tasks = snapshot
        .prompt_commands
        .iter()
        .filter(|command| {
            matches!(
                command.status,
                PromptCommandStatus::Queued | PromptCommandStatus::Started
            )
        })
        .rev()
        .take(HARD_PENDING_TASKS)
        .collect::<Vec<_>>();
    if active_plan.is_none() && pending_tasks.is_empty() {
        return;
    }

    output.push_str("\n## ACTIVE TYPED STATE\n");
    if let Some(plan) = active_plan {
        output.push_str(&format!(
            "Plan {:?}: {} at {}.\n",
            plan.status,
            plan.artifact.display_name,
            plan.artifact.path.display()
        ));
    }
    for command in pending_tasks.into_iter().rev() {
        output.push_str(&format!(
            "Pending task {:?}: {}\n",
            command.status,
            bounded(&command.text, TASK_DESCRIPTION_CHARS).trim()
        ));
    }
}

fn count_compacted_tool_results(
    entries: &[&ProjectedSessionEntry],
    retention: &mut SessionOutputRetentionCounts,
) {
    retention.tool_results = entries
        .iter()
        .filter(|entry| matches!(entry.message(), Message::ToolResult(_)))
        .count();
}

fn append_rendered_section(
    output: &mut String,
    max_chars: usize,
    render: impl FnOnce(&mut String),
) {
    let mut section = String::new();
    render(&mut section);
    output.push_str(&bounded(&section, max_chars));
}

#[derive(Debug)]
struct ToolSectionRow {
    text: String,
    summary_id: Option<String>,
}

#[derive(Debug)]
struct ToolSection {
    heading: &'static str,
    max_chars: usize,
    rows: Vec<ToolSectionRow>,
}

impl ToolSection {
    const fn new(heading: &'static str, max_chars: usize) -> Self {
        Self {
            heading,
            max_chars,
            rows: Vec::new(),
        }
    }

    fn push(&mut self, text: String, summary_id: Option<String>) {
        self.rows.push(ToolSectionRow { text, summary_id });
    }

    fn append_to(&self, output: &mut String, rendered_summary_ids: &mut HashSet<String>) {
        if self.rows.is_empty() {
            return;
        }

        let heading = format!("\n## {}\n", self.heading);
        let mut section_chars = heading.chars().count();
        let mut accepted_rows = Vec::new();
        for row in &self.rows {
            let row_chars = row.text.chars().count();
            if section_chars.saturating_add(row_chars) > self.max_chars {
                continue;
            }
            section_chars = section_chars.saturating_add(row_chars);
            accepted_rows.push(row);
        }
        if accepted_rows.is_empty() {
            return;
        }

        output.push_str(&heading);
        for row in accepted_rows {
            output.push_str(&row.text);
            if let Some(summary_id) = &row.summary_id {
                rendered_summary_ids.insert(summary_id.clone());
            }
        }
    }
}

#[derive(Debug)]
struct ToolSections {
    commands: ToolSection,
    other_results: ToolSection,
    viewed_code: ToolSection,
    changes: ToolSection,
    artifacts: ToolSection,
}

impl ToolSections {
    const fn new() -> Self {
        Self {
            commands: ToolSection::new("COMMANDS AND RESULTS", COMMAND_SECTION_CHARS),
            other_results: ToolSection::new("TOOL RESULTS", TOOL_RESULT_SECTION_CHARS),
            viewed_code: ToolSection::new("VIEWED CODE", VIEWED_CODE_SECTION_CHARS),
            changes: ToolSection::new("CHANGES", CHANGES_SECTION_CHARS),
            artifacts: ToolSection::new("RAW ARTIFACTS", ARTIFACT_SECTION_CHARS),
        }
    }

    fn append_to(&self, output: &mut String, rendered_summary_ids: &mut HashSet<String>) {
        self.commands.append_to(output, rendered_summary_ids);
        self.viewed_code.append_to(output, rendered_summary_ids);
        self.changes.append_to(output, rendered_summary_ids);
        self.artifacts.append_to(output, rendered_summary_ids);
        self.other_results.append_to(output, rendered_summary_ids);
    }
}

fn render_tasks(
    output: &mut String,
    snapshot: &SessionProjectionSnapshot,
    entries: &[&ProjectedSessionEntry],
) {
    let tasks = collect_task_groups(snapshot, entries);
    if tasks.is_empty() {
        return;
    }
    output.push_str("\n## PREVIOUS TASKS\n");
    output.push_str("The current request may continue these task groups. User updates and clarification answers remain attached to their issue.\n");
    if tasks.len() <= NORMAL_KEEP_LAST_TASKS + 1 {
        for task in &tasks {
            render_task_group(output, task, true);
        }
        return;
    }
    render_task_group(output, &tasks[0], true);
    output.push_str(
        "...\n[Some tasks were omitted; the first and latest task groups are preserved.]\n",
    );
    for task in &tasks[tasks.len() - NORMAL_KEEP_LAST_TASKS..] {
        render_task_group(output, task, true);
    }
}

fn render_durable_state(output: &mut String, snapshot: &SessionProjectionSnapshot) {
    let active_plan = snapshot
        .latest_plan_lifecycle
        .as_ref()
        .filter(|plan| plan.status.is_active());
    let pending = snapshot
        .prompt_commands
        .iter()
        .filter(|command| {
            matches!(
                command.status,
                PromptCommandStatus::Queued | PromptCommandStatus::Started
            )
        })
        .rev()
        .take(HARD_PENDING_TASKS)
        .collect::<Vec<_>>();
    if active_plan.is_none() && pending.is_empty() {
        return;
    }

    output.push_str("\n## ACTIVE SESSION STATE\n");
    if let Some(plan) = active_plan {
        output.push_str(&bounded(
            &format!(
                "Plan: {} at {} is {:?}.\n",
                plan.artifact.display_name,
                plan.artifact.path.display(),
                plan.status
            ),
            PLAN_STATE_CHARS,
        ));
    }
    let mut prompt_state = String::new();
    for command in pending.into_iter().rev() {
        prompt_state.push_str(&format!(
            "Pending user request ({:?}): {}\n",
            command.status,
            bounded(&command.text, PROMPT_COMMAND_TEXT_CHARS)
        ));
        for reference in &command.references {
            prompt_state.push_str(&format!(
                "  Referenced path: {}\n",
                reference.path.display()
            ));
        }
    }
    output.push_str(&bounded(&prompt_state, PROMPT_STATE_CHARS));
}

fn render_subagents(output: &mut String, snapshot: &SessionProjectionSnapshot) {
    let all_completions = snapshot
        .prompt_commands
        .iter()
        .flat_map(|command| &command.subagent_completions)
        .collect::<Vec<_>>();
    if all_completions.is_empty() {
        return;
    }
    let start = all_completions.len().saturating_sub(SUBAGENTS);

    output.push_str("\n## SUBAGENT OUTCOMES\n");
    output.push_str("Delegated tasks and their terminal results are retained below; use them instead of repeating completed work.\n");
    if start > 0 {
        output.push_str("...\n[Earlier subagent runs were omitted by history compression.]\n");
    }
    for completion in &all_completions[start..] {
        output.push_str("<subagent_run>\n<subagent_task>\n");
        push_structured_text(output, completion.description().trim());
        output.push_str("\n</subagent_task>\n<subagent_result status=\"");
        output.push_str(completion.status().as_str());
        output.push_str("\">\n");
        push_structured_text(
            output,
            bounded(completion.result_preview().trim(), FIELD_CHARS).trim(),
        );
        output.push_str("\n</subagent_result>\n<changed_files>");
        for path in completion.changed_files() {
            output.push_str("\n<file>");
            push_structured_text(output, bounded(path, ARTIFACT_PATH_CHARS).trim());
            output.push_str("</file>");
        }
        output.push_str("\n</changed_files>\n<omitted_changed_files>");
        output.push_str(&completion.omitted_changed_files().to_string());
        output.push_str("</omitted_changed_files>\n<result_truncated>");
        output.push_str(if completion.result_truncated() {
            "true"
        } else {
            "false"
        });
        output.push_str("</result_truncated>\n");
        if completion.result_truncated() {
            output.push_str("<retrieval_guidance>The preview is truncated; retrieve the full retained subagent result only if the missing detail is needed.</retrieval_guidance>\n");
        }
        output.push_str("</subagent_run>\n");
    }
}

fn push_structured_text(output: &mut String, text: &str) {
    for character in text.chars() {
        match character {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '"' => output.push_str("&quot;"),
            '\'' => output.push_str("&apos;"),
            _ => output.push(character),
        }
    }
}

#[derive(Debug, Clone)]
struct ToolFact {
    id: String,
    name: String,
    text: String,
    projection: Option<ToolOutputProjection>,
}

#[derive(Debug, Clone)]
pub(crate) struct SummaryCandidate {
    pub(crate) tool_call_id: String,
    pub(crate) tool_name: String,
    pub(crate) projection: ToolOutputProjection,
}

#[derive(Debug, Clone)]
pub(crate) struct NormalCheckpointSelection {
    tools: Vec<ToolFact>,
    retained_shells: Vec<usize>,
    exact_shell_start: usize,
    changes: Vec<(usize, usize)>,
    semantic_results: Vec<usize>,
    summary_candidates: Vec<SummaryCandidate>,
}

impl NormalCheckpointSelection {
    fn from_entries(entries: &[&ProjectedSessionEntry]) -> Self {
        let tools = entries
            .iter()
            .filter_map(|entry| {
                let Message::ToolResult(result) = entry.message() else {
                    return None;
                };
                Some(ToolFact {
                    id: result.tool_call_id.clone(),
                    name: result.tool_name.clone(),
                    text: result.display_content_text(),
                    projection: ToolOutputProjection::from_details(
                        &result.details,
                        result.display_content_text(),
                    ),
                })
            })
            .collect::<Vec<_>>();

        let shell_indices = tools
            .iter()
            .enumerate()
            .filter_map(|(index, tool)| {
                tool.projection
                    .as_ref()?
                    .retention
                    .shell
                    .as_ref()
                    .map(|_| index)
            })
            .collect::<Vec<_>>();
        let retained_shells =
            shell_indices[shell_indices.len().saturating_sub(COMMANDS)..].to_vec();
        let exact_shell_start = retained_shells
            .len()
            .saturating_sub(LATEST_COMMANDS_GUARANTEED);

        let mut changes = Vec::new();
        let mut change_lines = 0usize;
        let mut change_chars = "\n## CHANGES\n".chars().count();
        let mut changed_paths = HashSet::new();
        for (tool_index, tool) in tools.iter().enumerate().rev() {
            let Some(projection) = tool.projection.as_ref() else {
                continue;
            };
            for (change_index, change) in projection.retention.file_changes.iter().enumerate().rev()
            {
                if changes.len() >= CHANGE_BLOCKS || !changed_paths.insert(change.path.clone()) {
                    continue;
                }
                let text = "x".repeat(TOOL_SUMMARY_CHARS);
                let block = change_block(change, &text);
                let lines = block
                    .lines()
                    .count()
                    .min(CHANGE_LINES.saturating_sub(change_lines));
                let chars = block.chars().count();
                if lines == 0 || change_chars.saturating_add(chars) > CHANGE_CHARS {
                    continue;
                }
                change_lines = change_lines.saturating_add(lines);
                change_chars = change_chars.saturating_add(chars);
                changes.push((tool_index, change_index));
            }
        }

        let mut semantic_candidates = tools
            .iter()
            .enumerate()
            .filter(|(_, tool)| is_standalone_semantic_candidate(tool))
            .collect::<Vec<_>>();
        semantic_candidates.sort_by(|(left_index, left), (right_index, right)| {
            let left_projection = left
                .projection
                .as_ref()
                .expect("filtered tool has projection");
            let right_projection = right
                .projection
                .as_ref()
                .expect("filtered tool has projection");
            right_projection
                .retention
                .failure
                .is_error
                .cmp(&left_projection.retention.failure.is_error)
                .then_with(|| {
                    right_projection
                        .retention
                        .retrieval
                        .is_some()
                        .cmp(&left_projection.retention.retrieval.is_some())
                })
                .then_with(|| right_index.cmp(left_index))
        });
        let mut semantic_results = Vec::new();
        let mut semantic_chars = "\n## TOOL RESULTS\n".chars().count();
        let maximum_summary = "x".repeat(TOOL_SUMMARY_CHARS);
        for (tool_index, tool) in semantic_candidates.into_iter().take(TOOL_RESULT_ROWS) {
            let (row, _) = semantic_tool_row(tool, Some(&maximum_summary));
            let row_chars = row.chars().count();
            if semantic_chars.saturating_add(row_chars) > TOOL_RESULT_SECTION_CHARS {
                continue;
            }
            semantic_chars = semantic_chars.saturating_add(row_chars);
            semantic_results.push(tool_index);
        }

        let mut selected_summary_ids = HashSet::new();
        let mut summary_candidates = Vec::new();
        let summary_tool_indices = retained_shells[..exact_shell_start]
            .iter()
            .copied()
            .chain(changes.iter().map(|(tool_index, _)| *tool_index))
            .chain(semantic_results.iter().copied());
        for tool_index in summary_tool_indices {
            let tool = &tools[tool_index];
            let Some(projection) = tool.projection.as_ref() else {
                continue;
            };
            if projection.summary_candidate().is_none()
                || !selected_summary_ids.insert(tool.id.clone())
            {
                continue;
            }
            summary_candidates.push(SummaryCandidate {
                tool_call_id: tool.id.clone(),
                tool_name: tool.name.clone(),
                projection: projection.clone(),
            });
        }

        Self {
            tools,
            retained_shells,
            exact_shell_start,
            changes,
            semantic_results,
            summary_candidates,
        }
    }

    pub(crate) fn summary_candidates(&self) -> &[SummaryCandidate] {
        &self.summary_candidates
    }

    pub(crate) fn compacted_tool_result_ids(&self) -> Vec<String> {
        self.tools.iter().map(|tool| tool.id.clone()).collect()
    }
}

pub(crate) fn select_normal_checkpoint(
    snapshot: &SessionProjectionSnapshot,
) -> NormalCheckpointSelection {
    let entries = snapshot.projected_entries.iter().collect::<Vec<_>>();
    NormalCheckpointSelection::from_entries(&entries)
}

fn is_standalone_semantic_candidate(tool: &ToolFact) -> bool {
    tool.projection.as_ref().is_some_and(|projection| {
        matches!(
            projection.retention.summary_eligibility,
            crate::ToolSummaryEligibility::Eligible
        ) && projection.retention.shell.is_none()
            && projection.retention.file_changes.is_empty()
            && projection.retention.source_reads.is_empty()
    })
}

fn render_tool_facts(
    selection: &NormalCheckpointSelection,
    tool_summaries: &HashMap<String, String>,
    retention_counts: &mut SessionOutputRetentionCounts,
) -> ToolSections {
    let tools = &selection.tools;
    let mut sections = ToolSections::new();
    retention_counts.tool_results = tools.len();
    retention_counts.shell_commands = tools
        .iter()
        .filter(|tool| {
            tool.projection
                .as_ref()
                .and_then(|projection| projection.retention.shell.as_ref())
                .is_some()
        })
        .count();
    retention_counts.failed_commands = tools
        .iter()
        .filter(|tool| {
            tool.projection.as_ref().is_some_and(|projection| {
                projection.retention.shell.is_some() && projection.retention.failure.is_error
            })
        })
        .count();

    for (position, tool_index) in selection.retained_shells.iter().enumerate() {
        let tool = &tools[*tool_index];
        let projection = tool
            .projection
            .as_ref()
            .expect("selected shell has projection");
        let shell = projection
            .retention
            .shell
            .as_ref()
            .expect("selected shell has facts");
        let exact = position >= selection.exact_shell_start;
        if !exact && let Some(summary) = tool_summaries.get(&tool.id) {
            let summary = bounded(summary.trim(), TOOL_SUMMARY_CHARS);
            let summary_id = (!summary.is_empty()).then(|| tool.id.clone());
            let row = format!("- Earlier command summary: {summary}\n");
            sections.commands.push(row, summary_id);
            continue;
        }
        let mut row = format!(
            "- `{}` => exit={:?}, timeout={}, cwd={:?}, duration={}ms\n",
            bounded(&shell.command, COMMAND_TEXT_CHARS),
            shell.exit_code,
            shell.timed_out,
            shell.cwd,
            shell.duration_ms
        );
        for line in projection
            .retention
            .failure
            .critical_lines
            .iter()
            .take(FAILURE_LINES)
        {
            row.push_str("  Failure: ");
            row.push_str(&bounded(line, FAILURE_LINE_CHARS));
            row.push('\n');
        }
        sections.commands.push(row, None);
    }

    let mut seen_reads = HashSet::new();
    let mut read_lines = 0u64;
    let mut read_chars = 0usize;
    let mut read_rows = Vec::new();
    for tool in tools.iter().rev() {
        let Some(projection) = tool.projection.as_ref() else {
            continue;
        };
        for read in projection.retention.source_reads.iter().rev() {
            if read_rows.len() >= VIEWED_FILES || !seen_reads.insert(read.path.clone()) {
                continue;
            }
            let lines = read
                .total_lines
                .min(VIEWED_LINES.saturating_sub(read_lines));
            let row = format!(
                "- {} lines {:?}-{:?} ({} lines, anchored={})\n",
                read.path, read.start_line, read.end_line, lines, read.include_anchors
            );
            if lines == 0 || read_chars.saturating_add(row.len()) > VIEWED_CHARS {
                continue;
            }
            read_lines = read_lines.saturating_add(lines);
            read_chars = read_chars.saturating_add(row.len());
            read_rows.push(row);
        }
    }
    retention_counts.source_reads = read_rows.len();
    for row in read_rows.into_iter().rev() {
        sections.viewed_code.push(row, None);
    }

    retention_counts.changed_files = selection.changes.len();
    for (tool_index, change_index) in selection.changes.iter().rev() {
        let tool = &tools[*tool_index];
        let projection = tool
            .projection
            .as_ref()
            .expect("selected change has projection");
        let change = &projection.retention.file_changes[*change_index];
        let ready_summary = tool_summaries.get(&tool.id);
        let text = bounded(
            ready_summary
                .map(String::as_str)
                .unwrap_or(tool.text.as_str())
                .trim(),
            TOOL_SUMMARY_CHARS,
        );
        let summary_id = (ready_summary.is_some() && !text.is_empty()).then(|| tool.id.clone());
        sections
            .changes
            .push(change_block(change, &text), summary_id);
    }

    retention_counts.raw_artifacts = tools
        .iter()
        .filter(|tool| {
            tool.projection
                .as_ref()
                .and_then(|projection| projection.raw_artifact.as_ref())
                .is_some()
        })
        .count();
    let mut artifacts = tools
        .iter()
        .filter_map(|tool| tool.projection.as_ref()?.raw_artifact.as_ref())
        .map(|artifact| artifact.path.as_str())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    artifacts.sort_unstable();
    for path in artifacts.into_iter().take(ARTIFACTS) {
        sections
            .artifacts
            .push(format!("- {}\n", bounded(path, ARTIFACT_PATH_CHARS)), None);
    }

    for tool_index in &selection.semantic_results {
        let tool = &tools[*tool_index];
        let ready_summary = tool_summaries.get(&tool.id);
        let (row, summary_rendered) = semantic_tool_row(tool, ready_summary.map(String::as_str));
        sections.other_results.push(
            row,
            (ready_summary.is_some() && summary_rendered).then(|| tool.id.clone()),
        );
    }
    sections
}

fn change_block(change: &crate::RetainedFileChange, text: &str) -> String {
    format!(
        "- {} {:?} +{}/-{} replacements={:?}\n{}\n",
        bounded(&change.path, FIELD_CHARS),
        change.status,
        change.additions,
        change.deletions,
        change.replacements,
        text
    )
}

fn semantic_tool_row(tool: &ToolFact, summary: Option<&str>) -> (String, bool) {
    let projection = tool
        .projection
        .as_ref()
        .expect("semantic tool has projection");
    let mut row = format!(
        "- Tool: {} (failed={})\n",
        bounded(&tool.name, COMMAND_TEXT_CHARS),
        projection.retention.failure.is_error
    );
    if let Some(retrieval) = projection.retention.retrieval.as_ref() {
        let shown = match (retrieval.shown, retrieval.total) {
            (Some(shown), Some(total)) => format!("{shown}/{total}"),
            (Some(shown), None) => shown.to_string(),
            (None, Some(total)) => format!("unknown/{total}"),
            (None, None) => "unknown".to_string(),
        };
        row.push_str(&format!(
            "  Retrieval: subject={}; shown={shown}; anchors={}\n",
            bounded(retrieval.subject.trim(), FIELD_CHARS),
            retrieval.anchors.len()
        ));
    }
    row.push_str(if summary.is_some() {
        "  Summary: "
    } else {
        "  Fallback: "
    });
    let summary_text = bounded(
        summary.unwrap_or(projection.model_text.as_str()).trim(),
        TOOL_SUMMARY_CHARS,
    );
    let summary_start = row.chars().count();
    row.push_str(&summary_text);
    row.push('\n');
    for line in projection
        .retention
        .failure
        .critical_lines
        .iter()
        .take(FAILURE_LINES)
    {
        row.push_str("  Failure: ");
        row.push_str(&bounded(line, FAILURE_LINE_CHARS));
        row.push('\n');
    }

    let row_chars = row.chars().count();
    let retained_content_chars = if row_chars <= TOOL_RESULT_ROW_CHARS {
        row_chars
    } else {
        TOOL_RESULT_ROW_CHARS.saturating_sub(TRUNCATION_MARKER.chars().count())
    };
    let summary_rendered =
        summary.is_some() && !summary_text.is_empty() && summary_start < retained_content_chars;
    (bounded(&row, TOOL_RESULT_ROW_CHARS), summary_rendered)
}

fn render_recent_observations(output: &mut String, entries: &[&ProjectedSessionEntry]) {
    let observations = entries
        .iter()
        .rev()
        .filter_map(|entry| {
            let message = entry.message();
            (is_working_observation(&message) && !message.display_text().trim().is_empty())
                .then(|| bounded(&message.display_text(), FIELD_CHARS))
        })
        .take(RECENT_OBSERVATIONS)
        .collect::<Vec<_>>();
    if observations.is_empty() {
        return;
    }
    output.push_str("\n## RECENT OBSERVATIONS\n");
    for observation in observations.into_iter().rev() {
        output.push_str("- ");
        output.push_str(observation.trim());
        output.push('\n');
    }
}

fn is_working_observation(message: &Message) -> bool {
    let Some(MessageContent::Blocks(blocks)) = message.content() else {
        return false;
    };
    blocks.iter().any(|block| match block {
        ContentBlock::ToolCall { .. } => true,
        ContentBlock::Text {
            provider_metadata, ..
        } => provider_metadata
            .openai_responses
            .as_ref()
            .is_some_and(|metadata| metadata.phase == Some(OpenAiResponsesPhase::Commentary)),
        ContentBlock::DisplayText { .. }
        | ContentBlock::ModelContext { .. }
        | ContentBlock::Image { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::Unknown { .. } => false,
    })
}
fn bounded(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let marker_chars = TRUNCATION_MARKER.chars().count();
    if max_chars <= marker_chars {
        return TRUNCATION_MARKER.chars().take(max_chars).collect();
    }
    let kept = text
        .chars()
        .take(max_chars.saturating_sub(marker_chars))
        .collect::<String>();
    format!("{kept}{TRUNCATION_MARKER}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_memory::{
        InMemorySessionStore, SessionAppendItem, SessionAppendParent, SessionStore,
    };

    fn assistant_with_stop(text: impl Into<String>, stop_reason: StopReason) -> Message {
        Message::assistant_with_metadata(
            MessageContent::Text(text.into()),
            cersei_types::MessageMetadata {
                stop_reason: Some(stop_reason),
                ..Default::default()
            },
        )
    }

    async fn task_snapshot() -> std::sync::Arc<SessionProjectionSnapshot> {
        let memory = InMemorySessionStore::new();
        let mut entries = Vec::new();
        for index in 0..12 {
            entries.push(SessionAppendItem::Message(Message::user(format!(
                "task-{index} {}",
                "requirements ".repeat(20)
            ))));
            entries.push(SessionAppendItem::Message(assistant_with_stop(
                format!("outcome-{index} {}", "details ".repeat(20)),
                StopReason::EndTurn,
            )));
        }
        memory
            .append_entries("policy", SessionAppendParent::Active, &entries)
            .await
            .expect("task history should append");
        let target = memory
            .active_leaf_target("policy")
            .await
            .expect("active leaf should load");
        memory
            .project_session("policy", target)
            .await
            .expect("projection should load")
    }

    fn projected_tool_result(
        id: &str,
        tool_name: &str,
        model_text: &str,
        retention: crate::ToolRetentionFacts,
    ) -> Message {
        let projection = ToolOutputProjection {
            display: crate::ToolDisplayProjection {
                text: model_text.to_string(),
                availability: crate::ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: model_text.to_string(),
            raw_artifact: None,
            reductions: Vec::new(),
            retention,
        };
        let mut details = serde_json::json!({});
        projection.write_to_details(&mut details);
        Message::tool_result_with_details(
            id,
            tool_name,
            cersei_types::ToolResultContent::Text(model_text.to_string()),
            projection.retention.failure.is_error,
            details,
        )
    }

    fn generic_retention(is_error: bool) -> crate::ToolRetentionFacts {
        crate::ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: crate::ToolFailureFacts {
                is_error,
                retry_policy: if is_error { "do_not_retry" } else { "none" }.to_string(),
                critical_lines: is_error
                    .then(|| vec!["typed generic failure".to_string()])
                    .unwrap_or_default(),
            },
            summary_eligibility: crate::ToolSummaryEligibility::Eligible,
        }
    }

    async fn tool_snapshot(messages: Vec<Message>) -> std::sync::Arc<SessionProjectionSnapshot> {
        let memory = InMemorySessionStore::new();
        let mut entries = vec![SessionAppendItem::Message(Message::user(
            "large completed task ".repeat(2_000),
        ))];
        entries.extend(messages.into_iter().map(SessionAppendItem::Message));
        memory
            .append_entries("tool-policy", SessionAppendParent::Active, &entries)
            .await
            .expect("tool history should append");
        let target = memory
            .active_leaf_target("tool-policy")
            .await
            .expect("active leaf should load");
        memory
            .project_session("tool-policy", target)
            .await
            .expect("tool history should project")
    }

    #[tokio::test]
    async fn normal_checkpoint_renders_retrieval_and_generic_semantics_exactly_once() {
        let mut retrieval = generic_retention(false);
        retrieval.retrieval = Some(cersei_tools::RetrievalProfile {
            subject: "Rust checkpoint design".to_string(),
            total: Some(12),
            shown: Some(5),
            anchors: Vec::new(),
        });
        let mut shell = generic_retention(false);
        shell.shell = Some(crate::RetainedShellFacts {
            command: "cargo test -p cersei-agent policy".to_string(),
            exit_code: Some(0),
            timed_out: false,
            timeout_seconds: None,
            cwd: Some("/repo".to_string()),
            new_cwd: None,
            duration_ms: 10,
            background: false,
        });
        let mut file_change = generic_retention(false);
        file_change.file_changes = vec![crate::RetainedFileChange {
            path: "src/lib.rs".to_string(),
            status: cersei_tools::FileChangeStatus::Updated,
            additions: 2,
            deletions: 1,
            replacements: Some(1),
        }];
        let mut source_read = generic_retention(false);
        source_read.summary_eligibility = crate::ToolSummaryEligibility::SourcePreserving;
        source_read.source_reads = vec![crate::RetainedSourceRead {
            path: "src/source.rs".to_string(),
            include_anchors: true,
            start_line: Some(1),
            end_line: Some(20),
            total_lines: 20,
            content_fingerprint: "fingerprint".to_string(),
        }];
        let snapshot = tool_snapshot(vec![
            projected_tool_result("web", "web_search", "raw web output", retrieval),
            projected_tool_result(
                "generic",
                "custom_tool",
                "deterministic generic fallback",
                generic_retention(true),
            ),
            projected_tool_result("shell", "shell", "raw shell output", shell),
            projected_tool_result("edit", "edit_file", "raw edit output", file_change),
            projected_tool_result("read", "read_file", "source body", source_read),
        ])
        .await;
        let summaries = HashMap::from([
            ("web".to_string(), "semantic web result".to_string()),
            ("shell".to_string(), "semantic shell result".to_string()),
            ("edit".to_string(), "semantic edit result".to_string()),
            ("read".to_string(), "semantic source result".to_string()),
        ]);

        let prepared = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &summaries,
        );

        assert_eq!(prepared.summary.matches("semantic web result").count(), 1);
        assert!(prepared.summary.contains("Tool: web_search"));
        assert!(prepared.summary.contains("subject=Rust checkpoint design"));
        assert!(prepared.summary.contains("shown=5/12"));
        assert!(prepared.summary.contains("deterministic generic fallback"));
        assert!(prepared.summary.contains("typed generic failure"));
        assert_eq!(prepared.summary.matches("semantic shell result").count(), 0);
        assert_eq!(prepared.summary.matches("semantic edit result").count(), 1);
        assert!(!prepared.summary.contains("semantic source result"));
        for noise in ["id=web", "id=generic", "fingerprint="] {
            assert!(
                !prepared.summary.contains(noise),
                "checkpoint leaked {noise}"
            );
        }

        assert_eq!(prepared.rendered_tool_summary_ids, ["edit", "web"]);
        assert_eq!(
            prepared.compacted_tool_result_ids,
            ["web", "generic", "shell", "edit", "read"]
        );
    }

    #[tokio::test]
    async fn tool_summaries_preserve_adversarial_markdown_as_opaque_rows() {
        let command_summary = "command bytes\n## Findings\nfirst\n## More Findings\n```rust\nfn main() {}\n```\n<result>command</result>";
        let change_summary = "change bytes\n## Findings\nsecond\n## Details\n```text\nchanged\n```\n<change id=\"1\">kept</change>";
        let result_summary = "result bytes\n## Findings\nthird\n## Final\n```json\n{\"ok\":true}\n```\n<tool-result>kept</tool-result>";
        let mut messages = Vec::new();
        let mut summaries = HashMap::new();
        for index in 0..=LATEST_COMMANDS_GUARANTEED {
            let id = format!("shell-{index}");
            let mut retention = generic_retention(false);
            retention.shell = Some(crate::RetainedShellFacts {
                command: format!("cargo test --case {index}"),
                exit_code: Some(0),
                timed_out: false,
                timeout_seconds: None,
                cwd: Some("/repo".to_string()),
                new_cwd: None,
                duration_ms: 10,
                background: false,
            });
            messages.push(projected_tool_result(
                &id,
                "shell",
                "shell output",
                retention,
            ));
        }
        summaries.insert("shell-0".to_string(), command_summary.to_string());

        let mut change = generic_retention(false);
        change.file_changes = vec![crate::RetainedFileChange {
            path: "src/adversarial.rs".to_string(),
            status: cersei_tools::FileChangeStatus::Updated,
            additions: 1,
            deletions: 0,
            replacements: Some(1),
        }];
        messages.push(projected_tool_result(
            "change",
            "edit_file",
            "changed",
            change,
        ));
        summaries.insert("change".to_string(), change_summary.to_string());
        messages.push(projected_tool_result(
            "other",
            "custom_tool",
            "other output",
            generic_retention(false),
        ));
        summaries.insert("other".to_string(), result_summary.to_string());

        let snapshot = tool_snapshot(messages).await;
        let first = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &summaries,
        );
        let second = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &summaries,
        );

        assert_eq!(first.summary.as_bytes(), second.summary.as_bytes());
        for summary in [command_summary, change_summary, result_summary] {
            assert!(
                first
                    .summary
                    .as_bytes()
                    .windows(summary.len())
                    .any(|bytes| bytes == summary.as_bytes()),
                "adversarial summary bytes were not preserved"
            );
        }
        assert_eq!(
            first.rendered_tool_summary_ids,
            ["change", "other", "shell-0"]
        );
        assert!(first.summary.chars().count() <= SUMMARY_CHARS);
    }

    #[test]
    fn structured_tool_section_accounts_only_for_rows_within_its_cap() {
        let accepted_summary = "accepted\n## Findings\n```text\nopaque\n```\n<row>kept</row>";
        let rejected_summary = "rejected\n## Findings\n```text\nopaque\n```\n<row>dropped</row>";
        let accepted_row = format!("- Summary: {accepted_summary}\n");
        let heading_chars = "\n## TOOL RESULTS\n".chars().count();
        let mut section =
            ToolSection::new("TOOL RESULTS", heading_chars + accepted_row.chars().count());
        section.push(accepted_row, Some("accepted".to_string()));
        section.push(
            format!("- Summary: {rejected_summary}\n"),
            Some("rejected".to_string()),
        );

        let mut first = String::new();
        let mut first_ids = HashSet::new();
        section.append_to(&mut first, &mut first_ids);
        let mut second = String::new();
        let mut second_ids = HashSet::new();
        section.append_to(&mut second, &mut second_ids);

        assert_eq!(first.as_bytes(), second.as_bytes());
        assert_eq!(first.chars().count(), section.max_chars);
        assert!(
            first
                .as_bytes()
                .windows(accepted_summary.len())
                .any(|bytes| bytes == accepted_summary.as_bytes())
        );
        assert!(!first.contains(rejected_summary));
        assert_eq!(first_ids, HashSet::from(["accepted".to_string()]));
        assert_eq!(first_ids, second_ids);
    }

    #[tokio::test]
    async fn normal_selection_bounds_shell_changes_and_other_results() {
        let mut messages = Vec::new();
        let mut summaries = HashMap::new();
        for index in 0..31 {
            let id = format!("shell-{index}");
            let mut retention = generic_retention(false);
            retention.shell = Some(crate::RetainedShellFacts {
                command: format!("cargo test --case {index}"),
                exit_code: Some(0),
                timed_out: false,
                timeout_seconds: None,
                cwd: Some("/repo".to_string()),
                new_cwd: None,
                duration_ms: 10,
                background: false,
            });
            messages.push(projected_tool_result(
                &id,
                "shell",
                "shell output",
                retention,
            ));
            summaries.insert(id.clone(), format!("summary-{id}"));
        }
        for index in 0..6 {
            let id = format!("change-{index}");
            let mut retention = generic_retention(false);
            retention.file_changes = vec![crate::RetainedFileChange {
                path: format!("src/change-{index}.rs"),
                status: cersei_tools::FileChangeStatus::Updated,
                additions: 1,
                deletions: 0,
                replacements: Some(1),
            }];
            messages.push(projected_tool_result(
                &id,
                "edit_file",
                "changed",
                retention,
            ));
            summaries.insert(id.clone(), format!("summary-{id}"));
        }
        for index in 0..9 {
            let id = format!("other-{index}");
            messages.push(projected_tool_result(
                &id,
                "custom_tool",
                "other output",
                generic_retention(false),
            ));
            summaries.insert(id.clone(), format!("summary-{id}"));
        }
        let snapshot = tool_snapshot(messages).await;
        let selection = select_normal_checkpoint(&snapshot);
        let mut selected_ids = selection
            .summary_candidates()
            .iter()
            .map(|candidate| candidate.tool_call_id.clone())
            .collect::<Vec<_>>();
        selected_ids.sort();
        let prepared = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &summaries,
        );

        assert_eq!(selection.retained_shells.len(), COMMANDS);
        assert_eq!(
            selection.exact_shell_start,
            COMMANDS - LATEST_COMMANDS_GUARANTEED
        );
        assert_eq!(selection.changes.len(), CHANGE_BLOCKS);
        assert!(selection.semantic_results.len() <= TOOL_RESULT_ROWS);
        assert_eq!(prepared.rendered_tool_summary_ids, selected_ids);
        assert_eq!(prepared.compacted_tool_result_ids.len(), 31 + 6 + 9);
        assert!(!prepared.summary.contains("cargo test --case 0"));
        assert!(prepared.summary.contains("summary-shell-1"));
        assert!(!prepared.summary.contains("summary-shell-21"));
        assert!(prepared.summary.contains("cargo test --case 21"));
        assert!(prepared.summary.chars().count() <= SUMMARY_CHARS);
    }

    #[tokio::test]
    async fn semantic_tool_results_are_deterministic_and_bounded() {
        let mut messages = (0..TOOL_RESULT_ROWS + 5)
            .map(|index| {
                projected_tool_result(
                    &format!("generic-{index}"),
                    "custom_tool",
                    &format!("fallback-{index} {}", "large ".repeat(1_000)),
                    generic_retention(false),
                )
            })
            .collect::<Vec<_>>();
        messages.insert(
            0,
            projected_tool_result(
                "old-failure",
                "custom_tool",
                "high-value old failure",
                generic_retention(true),
            ),
        );
        let snapshot = tool_snapshot(messages).await;

        let first = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &HashMap::new(),
        );
        let second = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &HashMap::new(),
        );

        assert_eq!(first.summary, second.summary);
        assert!(first.summary.matches("- Tool:").count() <= TOOL_RESULT_ROWS);
        assert!(first.summary.contains("high-value old failure"));
        assert!(
            first
                .summary
                .contains(&format!("fallback-{}", TOOL_RESULT_ROWS + 4))
        );
        assert!(first.summary.chars().count() <= SUMMARY_CHARS);
    }

    fn semantic_user(visible: &str, tag: &str) -> Message {
        Message::user_blocks(vec![
            cersei_types::ContentBlock::DisplayText {
                text: visible.to_string(),
            },
            cersei_types::ContentBlock::ModelContext {
                text: format!("<{tag}>\n{visible}\n</{tag}>"),
            },
        ])
    }

    fn prompt_command(
        id: &str,
        text: &str,
        status: PromptCommandStatus,
        prompt_intent: cersei_types::PromptIntent,
    ) -> cersei_memory::SessionPromptCommand {
        cersei_memory::SessionPromptCommand {
            command_id: id.to_string(),
            status,
            text: text.to_string(),
            references: Vec::new(),
            skills: Vec::new(),
            subagents: Vec::new(),
            subagent_completions: Vec::new(),
            images: Vec::new(),
            prompt_intent,
            task_intent: cersei_types::TaskIntent::AutoRoute,
        }
    }

    async fn normal_checkpoint(
        session_id: &str,
        entries: &[SessionAppendItem],
    ) -> PreparedCheckpoint {
        let memory = InMemorySessionStore::new();
        memory
            .append_entries(session_id, SessionAppendParent::Active, entries)
            .await
            .expect("history should append");
        let snapshot = memory
            .project_session(session_id, cersei_memory::SessionLeafTarget::Default)
            .await
            .expect("history should project");
        prepare_checkpoint(
            &snapshot,
            "source-run-private".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &HashMap::new(),
        )
    }

    #[tokio::test]
    async fn tool_use_progress_is_not_promoted_before_end_turn_answer() {
        let prepared = normal_checkpoint(
            "tool-use-answer",
            &[
                SessionAppendItem::Message(semantic_user(
                    "Implement the parser",
                    "issue_description",
                )),
                SessionAppendItem::PromptCommand(prompt_command(
                    "prompt-private",
                    "Implement the parser",
                    PromptCommandStatus::Completed,
                    cersei_types::PromptIntent::Fresh,
                )),
                SessionAppendItem::Message(assistant_with_stop(
                    "I am inspecting parser call sites.",
                    StopReason::ToolUse,
                )),
                SessionAppendItem::Message(Message::tool_result(
                    "tool-private",
                    "read_file",
                    "parser source",
                    false,
                )),
                SessionAppendItem::Message(assistant_with_stop(
                    "Implemented the parser and its tests pass.",
                    StopReason::EndTurn,
                )),
            ],
        )
        .await;

        assert!(
            prepared
                .summary
                .contains("<previous_issue_solution>\nImplemented the parser and its tests pass.")
        );
        assert!(
            !prepared
                .summary
                .contains("<previous_issue_solution>\nI am inspecting")
        );
    }

    #[tokio::test]
    async fn clarification_answer_and_follow_ups_remain_in_one_task_group() {
        let prepared = normal_checkpoint(
            "clarification",
            &[
                SessionAppendItem::Message(semantic_user(
                    "Implement the parser",
                    "issue_description",
                )),
                SessionAppendItem::Message(assistant_with_stop(
                    "Which input format should be accepted?",
                    StopReason::EndTurn,
                )),
                SessionAppendItem::Message(semantic_user("JSON only", "issue_description")),
                SessionAppendItem::Message(assistant_with_stop(
                    "Implemented JSON parsing.",
                    StopReason::EndTurn,
                )),
                SessionAppendItem::Message(semantic_user("Also preserve comments", "issue_update")),
                SessionAppendItem::Message(semantic_user(
                    "Preserve trailing comments too",
                    "real_time_follow_up",
                )),
                SessionAppendItem::Message(assistant_with_stop(
                    "Preserved all comments.",
                    StopReason::StopSequence,
                )),
            ],
        )
        .await;
        let summary = &prepared.summary;

        assert_eq!(summary.matches("<previous_task>").count(), 1);
        for expected in [
            "<assistant_question>\nWhich input format should be accepted?",
            "<user_answer>\nJSON only",
            "<previous_issue_update_by_user>\nAlso preserve comments",
            "<previous_issue_update_by_user>\nPreserve trailing comments too",
            "<previous_issue_solution>\nPreserved all comments.",
        ] {
            assert!(summary.contains(expected), "missing {expected}\n{summary}");
        }
    }

    #[tokio::test]
    async fn terminal_tools_win_over_final_acknowledgements_without_duplicates() {
        let prepared = normal_checkpoint(
            "terminal-tools",
            &[
                SessionAppendItem::Message(semantic_user("Prepare a plan", "issue_description")),
                SessionAppendItem::Message(assistant_with_stop(
                    "Submitting the plan.",
                    StopReason::ToolUse,
                )),
                SessionAppendItem::Message(Message::tool_result(
                    "submit-private",
                    cersei_tools::tool_names::SUBMIT,
                    "Plan submitted: parser-plan",
                    false,
                )),
                SessionAppendItem::Message(assistant_with_stop(
                    "The plan is ready for review.",
                    StopReason::EndTurn,
                )),
                SessionAppendItem::Message(semantic_user(
                    "Does it preserve the API?",
                    "issue_description",
                )),
                SessionAppendItem::Message(assistant_with_stop(
                    "Answering from the saved plan.",
                    StopReason::ToolUse,
                )),
                SessionAppendItem::Message(Message::tool_result(
                    "answer-private",
                    cersei_tools::tool_names::INTERMEDIATE_ANSWER,
                    "Yes, the public API is preserved.",
                    false,
                )),
                SessionAppendItem::Message(assistant_with_stop(
                    "Answered above.",
                    StopReason::EndTurn,
                )),
            ],
        )
        .await;
        let summary = &prepared.summary;

        assert_eq!(summary.matches("<previous_issue_solution>").count(), 2);
        assert_eq!(summary.matches("Plan submitted: parser-plan").count(), 1);
        assert_eq!(
            summary.matches("Yes, the public API is preserved.").count(),
            1
        );
        assert!(!summary.contains("The plan is ready for review."));
        assert!(!summary.contains("Answered above."));
    }

    #[tokio::test]
    async fn interrupted_terminal_reasons_remain_unresolved() {
        let prepared = normal_checkpoint(
            "interrupted-outcomes",
            &[
                SessionAppendItem::Message(semantic_user("Cancelled task", "issue_description")),
                SessionAppendItem::PromptCommand(prompt_command(
                    "cancelled-prompt-private",
                    "Cancelled task",
                    PromptCommandStatus::Cancelled,
                    cersei_types::PromptIntent::Fresh,
                )),
                SessionAppendItem::RunLifecycle(cersei_memory::SessionRunLifecycle {
                    run_id: "cancelled-run-private".to_string(),
                    status: RunLifecycleStatus::Cancelled,
                    prompt_command_id: Some("cancelled-prompt-private".to_string()),
                    started_at: None,
                    cancelled_at: None,
                    completed_at: None,
                }),
                SessionAppendItem::Message(assistant_with_stop(
                    "This cancelled work must not become a solution.",
                    StopReason::EndTurn,
                )),
                SessionAppendItem::Message(semantic_user("Errored task", "issue_description")),
                SessionAppendItem::PromptCommand(prompt_command(
                    "errored-prompt-private",
                    "Errored task",
                    PromptCommandStatus::Errored,
                    cersei_types::PromptIntent::Fresh,
                )),
                SessionAppendItem::RunLifecycle(cersei_memory::SessionRunLifecycle {
                    run_id: "errored-run-private".to_string(),
                    status: RunLifecycleStatus::Errored,
                    prompt_command_id: Some("errored-prompt-private".to_string()),
                    started_at: None,
                    cancelled_at: None,
                    completed_at: None,
                }),
                SessionAppendItem::Message(assistant_with_stop(
                    "This errored work must not become a solution.",
                    StopReason::EndTurn,
                )),
                SessionAppendItem::Message(semantic_user("Token task", "issue_description")),
                SessionAppendItem::Message(assistant_with_stop(
                    "partial token-limited answer",
                    StopReason::MaxTokens,
                )),
                SessionAppendItem::Message(semantic_user("Turn task", "issue_description")),
                SessionAppendItem::Message(assistant_with_stop(
                    "partial turn-limited answer",
                    StopReason::MaxTurns,
                )),
            ],
        )
        .await;
        let summary = &prepared.summary;

        assert_eq!(summary.matches("<previous_issue_solution>").count(), 0);
        for expected in [
            "The latest work was cancelled.",
            "The latest work ended with an error.",
            "The latest answer was truncated at the model token limit.",
            "The latest work reached the maximum turn limit.",
        ] {
            assert!(summary.contains(expected), "missing {expected}\n{summary}");
        }
    }

    #[tokio::test]
    async fn user_update_after_solution_starts_a_new_outcome_within_the_task() {
        let prepared = normal_checkpoint(
            "solution-update",
            &[
                SessionAppendItem::Message(semantic_user("Implement parser", "issue_description")),
                SessionAppendItem::Message(assistant_with_stop(
                    "Implemented JSON parsing.",
                    StopReason::EndTurn,
                )),
                SessionAppendItem::Message(semantic_user("Add TOML support", "issue_update")),
                SessionAppendItem::Message(assistant_with_stop(
                    "Added TOML support while preserving JSON parsing.",
                    StopReason::EndTurn,
                )),
            ],
        )
        .await;
        let summary = &prepared.summary;

        assert_eq!(summary.matches("<previous_task>").count(), 1);
        assert_eq!(summary.matches("<previous_issue_solution>").count(), 2);
        assert!(summary.contains("<previous_issue_update_by_user>\nAdd TOML support"));
    }

    #[tokio::test]
    async fn subagent_outcomes_render_structured_bounded_fields_without_id_noise() {
        let mut command = prompt_command(
            "prompt-private",
            "Use delegated findings",
            PromptCommandStatus::Completed,
            cersei_types::PromptIntent::Fresh,
        );
        command.subagent_completions.push(
            cersei_types::PromptCommandSubagentCompletion::new(
                "opaque-agent-id",
                "explore",
                "Trace <parser> callers",
                cersei_types::SubagentRunStatus::Completed,
                "Found parser call sites and tests.",
            )
            .with_changed_files(
                ["src/parser.rs".to_string(), "tests/parser.rs".to_string()],
                3,
            )
            .with_result_truncated(true),
        );
        command
            .subagent_completions
            .push(cersei_types::PromptCommandSubagentCompletion::new(
                "opaque-run-id",
                "review",
                "Review parser changes",
                cersei_types::SubagentRunStatus::Failed,
                "Found one unresolved edge case.",
            ));
        let prepared = normal_checkpoint(
            "subagent-outcomes",
            &[
                SessionAppendItem::Message(semantic_user(
                    "Use delegated findings",
                    "issue_description",
                )),
                SessionAppendItem::PromptCommand(command),
            ],
        )
        .await;
        let summary = &prepared.summary;

        for expected in [
            "<subagent_task>\nTrace &lt;parser&gt; callers",
            "<subagent_result status=\"completed\">\nFound parser call sites and tests.",
            "<file>src/parser.rs</file>",
            "<file>tests/parser.rs</file>",
            "<omitted_changed_files>3</omitted_changed_files>",
            "<result_truncated>true</result_truncated>",
            "<retrieval_guidance>The preview is truncated;",
            "<subagent_result status=\"failed\">",
        ] {
            assert!(summary.contains(expected), "missing {expected}\n{summary}");
        }
        for noise in [
            "opaque-agent-id",
            "opaque-run-id",
            "turns=",
            "tokens=",
            "model=",
        ] {
            assert!(!summary.contains(noise), "checkpoint leaked {noise}");
        }
    }

    #[tokio::test]
    async fn repeated_checkpoint_reuses_terminal_task_groups_without_checkpoint_nesting() {
        let memory = InMemorySessionStore::new();
        memory
            .append_entries(
                "repeat-groups",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(semantic_user(
                        "Implement parser",
                        "issue_description",
                    )),
                    SessionAppendItem::Message(assistant_with_stop(
                        "Implemented the parser.",
                        StopReason::EndTurn,
                    )),
                ],
            )
            .await
            .expect("initial history should append");
        let initial = memory
            .project_session("repeat-groups", cersei_memory::SessionLeafTarget::Default)
            .await
            .expect("initial history should project");
        let first = prepare_checkpoint(
            &initial,
            "run-1".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &HashMap::new(),
        );
        memory
            .append_entries(
                "repeat-groups",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Compaction(cersei_memory::SessionCompaction {
                        summary: first.summary,
                        first_kept_entry_id: None,
                        tokens_before: first.tokens_before,
                        details: None,
                    }),
                    SessionAppendItem::Message(semantic_user("Add TOML support", "issue_update")),
                    SessionAppendItem::Message(assistant_with_stop(
                        "Added TOML support while preserving JSON parsing.",
                        StopReason::EndTurn,
                    )),
                ],
            )
            .await
            .expect("checkpoint continuation should append");
        let repeated = memory
            .project_session("repeat-groups", cersei_memory::SessionLeafTarget::Default)
            .await
            .expect("checkpoint continuation should project");
        let second = prepare_checkpoint(
            &repeated,
            "run-2".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &HashMap::new(),
        );

        assert_eq!(second.summary.matches("<previous_task>").count(), 1);
        assert_eq!(
            second.summary.matches("<previous_issue_solution>").count(),
            2
        );
        assert!(second.summary.contains("Implement parser"));
        assert!(second.summary.contains("Add TOML support"));
        assert!(
            second
                .summary
                .contains("Added TOML support while preserving JSON")
        );
        assert_eq!(
            second.summary.matches("[CONTINUATION_CHECKPOINT]").count(),
            1
        );
    }

    #[tokio::test]
    async fn hard_policy_keeps_ten_descriptions_and_full_latest_five() {
        let snapshot = task_snapshot().await;
        let prepared = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Hard,
            fingerprint("provider", "model", CompressionPolicy::Hard),
            &HashMap::new(),
        );

        assert!(!prepared.summary.contains("task-0 "));
        assert!(!prepared.summary.contains("task-1 "));
        assert!(prepared.summary.contains("task-2 "));
        assert!(!prepared.summary.contains("outcome-6 "));
        assert!(prepared.summary.contains("outcome-7 "));
        assert!(prepared.summary.contains("outcome-11 "));
    }

    #[tokio::test]
    async fn normal_and_overflow_policies_use_distinct_boundaries() {
        let snapshot = task_snapshot().await;
        let normal = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &HashMap::new(),
        );
        let overflow = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Overflow,
            fingerprint("provider", "model", CompressionPolicy::Overflow),
            &HashMap::new(),
        );

        assert!(normal.summary.contains("task-0 "));
        assert!(normal.first_kept_entry_id.is_none());
        assert_eq!(
            overflow.first_kept_entry_id.as_deref(),
            snapshot
                .projected_entries
                .iter()
                .rev()
                .filter(|entry| entry.message().role() == Role::Assistant)
                .nth(1)
                .map(|entry| entry.entry_id())
        );
        assert!(!overflow.summary.contains("task-11 "));
    }

    #[tokio::test]
    async fn long_normal_checkpoint_is_bounded_deterministic_and_keeps_latest_task() {
        let memory = InMemorySessionStore::new();
        let mut entries = Vec::new();
        for index in 0..100 {
            entries.push(SessionAppendItem::Message(Message::user(format!(
                "task-{index} decision-{index} {}",
                "constraint ".repeat(1_000)
            ))));
            entries.push(SessionAppendItem::Message(assistant_with_stop(
                format!("outcome-{index} {}", "observation ".repeat(1_000)),
                StopReason::EndTurn,
            )));
        }
        memory
            .append_entries("long-policy", SessionAppendParent::Active, &entries)
            .await
            .expect("long history should append");
        let target = memory
            .active_leaf_target("long-policy")
            .await
            .expect("active leaf should load");
        let snapshot = memory
            .project_session("long-policy", target)
            .await
            .expect("projection should load");

        let first = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &HashMap::new(),
        );
        let second = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &HashMap::new(),
        );

        assert_eq!(first.summary, second.summary);
        assert!(first.summary.chars().count() <= SUMMARY_CHARS);
        assert!(first.summary.contains("task-99 decision-99"));
        assert!(first.summary.contains("outcome-99"));
        assert!(first.summary.contains("task-0 decision-0"));
        assert!(!first.summary.contains("task-50 decision-50"));
        assert!(first.summary.contains("## UNRESOLVED WORK"));
    }

    #[tokio::test]
    async fn hard_ignores_ready_summaries_while_normal_remains_eligible() {
        use crate::runner::tool_output::{
            RetainedShellFacts, ToolDisplayAvailability, ToolDisplayProjection, ToolFailureFacts,
            ToolRetentionFacts, ToolSummaryEligibility,
        };

        let memory = InMemorySessionStore::new();
        let projection = ToolOutputProjection {
            display: ToolDisplayProjection {
                text: "command output".to_string(),
                availability: ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: "command output".to_string(),
            raw_artifact: None,
            reductions: Vec::new(),
            retention: ToolRetentionFacts {
                shell: Some(RetainedShellFacts {
                    command: "cargo test".to_string(),
                    exit_code: Some(0),
                    timed_out: false,
                    timeout_seconds: None,
                    cwd: Some("/repo".to_string()),
                    new_cwd: None,
                    duration_ms: 1,
                    background: false,
                }),
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: ToolFailureFacts {
                    is_error: false,
                    retry_policy: "none".to_string(),
                    critical_lines: Vec::new(),
                },
                summary_eligibility: ToolSummaryEligibility::Eligible,
            },
        };
        let mut details = serde_json::json!({});
        projection.write_to_details(&mut details);
        memory
            .append_entries(
                "summary-ids",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("task ".repeat(2_000))),
                    SessionAppendItem::Message(Message::tool_result_with_details(
                        "matched",
                        "shell",
                        cersei_types::ToolResultContent::Text("command output".to_string()),
                        false,
                        details,
                    )),
                ],
            )
            .await
            .expect("history should append");
        let target = memory
            .active_leaf_target("summary-ids")
            .await
            .expect("active leaf should load");
        let snapshot = memory
            .project_session("summary-ids", target)
            .await
            .expect("projection should load");
        let summaries = HashMap::from([
            (
                "matched".to_string(),
                "semantic command summary".to_string(),
            ),
            (
                "unmatched".to_string(),
                "racing unrelated summary".to_string(),
            ),
        ]);

        let hard = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Hard,
            fingerprint("provider", "model", CompressionPolicy::Hard),
            &summaries,
        );
        let normal = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Normal,
            fingerprint("provider", "model", CompressionPolicy::Normal),
            &summaries,
        );

        assert!(hard.rendered_tool_summary_ids.is_empty());
        assert_eq!(hard.compacted_tool_result_ids, ["matched"]);
        assert!(!hard.summary.contains("semantic command summary"));
        assert!(!hard.summary.contains("racing unrelated summary"));
        assert!(normal.rendered_tool_summary_ids.is_empty());
        assert!(!normal.summary.contains("semantic command summary"));
        assert!(!normal.summary.contains("racing unrelated summary"));
    }

    #[tokio::test]
    async fn hard_output_excludes_normal_sections_and_keeps_only_essential_typed_state() {
        use crate::runner::tool_output::{
            RawOutputArtifact, RetainedFileChange, RetainedShellFacts, ToolDisplayAvailability,
            ToolDisplayProjection, ToolFailureFacts, ToolRetentionFacts, ToolSummaryEligibility,
        };

        let memory = InMemorySessionStore::new();
        let mut entries = Vec::new();
        for index in 0..100 {
            entries.push(SessionAppendItem::Message(Message::user(format!(
                "task-{index} {}",
                "maximal-prose ".repeat(2_000)
            ))));
            entries.push(SessionAppendItem::Message(Message::assistant(format!(
                "state-{index} {}",
                "maximal-state ".repeat(2_000)
            ))));
        }
        for index in 0..PROMPT_COMMANDS {
            let is_latest = index + 1 == PROMPT_COMMANDS;
            let command_id = if is_latest {
                "required-prompt".to_string()
            } else {
                format!("prompt-{index}")
            };
            let text = if is_latest {
                "required current prompt state".to_string()
            } else {
                format!("prompt-state-{index} {}", "filled-state ".repeat(1_000))
            };
            entries.push(SessionAppendItem::PromptCommand(
                cersei_memory::SessionPromptCommand {
                    command_id: command_id.clone(),
                    status: cersei_memory::PromptCommandStatus::Queued,
                    text,
                    references: Vec::new(),
                    skills: Vec::new(),
                    subagents: Vec::new(),
                    subagent_completions: Vec::new(),
                    images: Vec::new(),
                    prompt_intent: cersei_types::PromptIntent::Fresh,
                    task_intent: cersei_types::TaskIntent::AutoRoute,
                },
            ));
            entries.push(SessionAppendItem::RunLifecycle(
                cersei_memory::SessionRunLifecycle {
                    run_id: if is_latest {
                        "required-current-run".to_string()
                    } else {
                        format!("run-{index}")
                    },
                    status: cersei_memory::RunLifecycleStatus::Started,
                    prompt_command_id: Some(command_id),
                    started_at: Some("2026-07-10T00:00:00.000Z".to_string()),
                    cancelled_at: None,
                    completed_at: None,
                },
            ));
        }
        entries.push(SessionAppendItem::PlanLifecycle(
            cersei_memory::SessionPlanLifecycle {
                artifact: crate::PlanArtifactRef::new(
                    "required-plan",
                    "/repo/required-plan.md",
                    "required-plan",
                    "Required current plan",
                ),
                status: cersei_memory::PlanLifecycleStatus::ReviewPending,
                source_tool_id: None,
            },
        ));
        let projection = ToolOutputProjection {
            display: ToolDisplayProjection {
                text: "tail tool output".to_string(),
                availability: ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: "tail tool output".to_string(),
            raw_artifact: Some(RawOutputArtifact {
                path: "artifacts/tool-output/required-tail.log".to_string(),
                sha256: "abc123".to_string(),
                bytes: 42,
                publication_id: String::new(),
            }),
            reductions: Vec::new(),
            retention: ToolRetentionFacts {
                shell: Some(RetainedShellFacts {
                    command: "cargo test --required-tail".to_string(),
                    exit_code: Some(101),
                    timed_out: false,
                    timeout_seconds: None,
                    cwd: Some("/repo".to_string()),
                    new_cwd: None,
                    duration_ms: 7,
                    background: false,
                }),
                source_reads: Vec::new(),
                file_changes: vec![RetainedFileChange {
                    path: "src/required_tail.rs".to_string(),
                    status: cersei_tools::FileChangeStatus::Updated,
                    additions: 3,
                    deletions: 1,
                    replacements: Some(1),
                }],
                retrieval: None,
                failure: ToolFailureFacts {
                    is_error: true,
                    retry_policy: "do_not_retry".to_string(),
                    critical_lines: vec!["required typed failure".to_string()],
                },
                summary_eligibility: ToolSummaryEligibility::Eligible,
            },
        };
        let mut details = serde_json::json!({});
        projection.write_to_details(&mut details);
        for index in 0..COMMANDS {
            let id = if index + 1 == COMMANDS {
                "tail-tool".to_string()
            } else {
                format!("shell-{index}")
            };
            entries.push(SessionAppendItem::Message(
                Message::tool_result_with_details(
                    id,
                    "shell",
                    cersei_types::ToolResultContent::Text(format!(
                        "command-output-{index} {}",
                        "filled-command ".repeat(1_000)
                    )),
                    true,
                    details.clone(),
                ),
            ));
        }
        entries.push(SessionAppendItem::Message(Message::assistant(
            "required recent observation",
        )));
        memory
            .append_entries("adversarial", SessionAppendParent::Active, &entries)
            .await
            .expect("history should append");
        let target = memory
            .active_leaf_target("adversarial")
            .await
            .expect("active leaf should load");
        let snapshot = memory
            .project_session("adversarial", target)
            .await
            .expect("projection should load");
        let summaries = HashMap::from([(
            "tail-tool".to_string(),
            "required changed-path summary".to_string(),
        )]);

        let first = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Hard,
            fingerprint("provider", "model", CompressionPolicy::Hard),
            &summaries,
        );
        let second = prepare_checkpoint(
            &snapshot,
            "run".to_string(),
            CompressionPolicy::Hard,
            fingerprint("provider", "model", CompressionPolicy::Hard),
            &summaries,
        );

        assert_eq!(first.summary.as_bytes(), second.summary.as_bytes());
        assert!(first.summary.chars().count() <= SUMMARY_CHARS);
        for required in [
            "task-99",
            "required current prompt state",
            "Required current plan",
            "/repo/required-plan.md",
            "## PREVIOUS TASKS",
            "## ACTIVE TYPED STATE",
        ] {
            assert!(
                first.summary.contains(required),
                "missing required hard checkpoint fact: {required}"
            );
        }
        for excluded in [
            "cargo test --required-tail",
            "required typed failure",
            "src/required_tail.rs",
            "required changed-path summary",
            "artifacts/tool-output/required-tail.log",
            "required-current-run",
            "## PRIOR CHECKPOINTS",
            "## TYPED SESSION STATE",
            "## SUBAGENT OUTCOMES",
            "## COMMANDS AND RESULTS",
            "## VIEWED CODE",
            "## CHANGES",
            "## RAW ARTIFACTS",
            "## RECENT OBSERVATIONS",
            "## UNRESOLVED WORK",
        ] {
            assert!(
                !first.summary.contains(excluded),
                "hard checkpoint leaked normal section or content: {excluded}"
            );
        }
    }
}
