//! Session-memory orchestration for lifecycle summaries.
//!
//! This module coordinates dirty marking after completed runs and lifecycle-driven
//! best-effort summary drains.

use std::{collections::HashSet, fmt::Write as _, time::Duration};

use cersei_memory::{
    PendingSummaryJob, ProjectIdentity, ProjectedSessionEntry, SessionAppendOutcome,
    SessionLeafTarget, SessionStore, SummaryJobInput, SummarySource,
};
use cersei_provider::CompletionRequest;
use cersei_types::{Message, Result, Role};

use crate::Agent;

/// Maximum time allowed for the lifecycle memory summary provider call.
const SUMMARY_TIMEOUT: Duration = Duration::from_mins(2);
const SUMMARY_MAX_ENTRIES: usize = 40;
const SUMMARY_MAX_INPUT_BYTES: usize = 24 * 1024;
const SUMMARY_MAX_OUTPUT_TOKENS: u32 = 1_200;

const SUMMARY_MAX_ENTRY_BYTES: usize = 1_200;

pub(crate) async fn mark_run_completion_dirty(agent: &Agent, outcome: &SessionAppendOutcome) {
    if let Err(error) = try_mark_run_completion_dirty(agent, outcome).await {
        tracing::warn!(
            name: "memory.summary.mark_dirty_failed",
            error = %error,
            "memory summary dirty marking failed: {error}",
        );
    }
}
async fn try_mark_run_completion_dirty(
    agent: &Agent,
    outcome: &SessionAppendOutcome,
) -> Result<()> {
    if outcome.entry_ids.is_empty() {
        return Ok(());
    }
    let Some(mimir_memory) = &agent.integrations.mimir_memory else {
        return Ok(());
    };
    let Some(session_store) = &agent.integrations.memory else {
        return Ok(());
    };
    let Some(session_id) = agent.conversation.session_id.as_deref() else {
        return Ok(());
    };

    let active_leaf = session_store.active_leaf_target(session_id).await?;
    let projection = session_store
        .project_session(session_id, active_leaf.clone())
        .await?;
    let projected_entry_ids = projected_entry_ids(&projection.projected_entries);
    mimir_memory.mark_summary_dirty(
        session_id,
        active_leaf_id(&projection.active_leaf).as_deref(),
        &projected_entry_ids,
    )?;
    Ok(())
}
/// Enqueues the current session projection for background memory summary.
///
/// # Errors
/// Returns an error if session projection or summary state cannot be loaded or saved.
pub async fn enqueue_summary(
    agent: &Agent,
    source: SummarySource,
    min_new_user_messages: usize,
) -> Result<cersei_memory::SummaryJobRecord> {
    enqueue_current_projection(agent, source, min_new_user_messages).await
}

/// Processes a previously claimed memory summary job.
///
/// # Errors
/// Returns an error if required integrations are missing, transcript projection fails,
/// provider completion fails, or summary writes cannot be persisted.
pub async fn process_claimed_summary_job(agent: &Agent, job: &PendingSummaryJob) -> Result<()> {
    let Some(mimir_memory) = &agent.integrations.mimir_memory else {
        return Err(cersei_types::CerseiError::Config(
            "Mimir memory is not attached".to_string(),
        ));
    };
    let Some(session_store) = &agent.integrations.memory else {
        let error = cersei_types::CerseiError::Config("Session store is not attached".to_string());
        let _ = mimir_memory.fail_summary(&job.job_id, &error.to_string());
        return Err(error);
    };

    match process_claimed_summary(agent, session_store.as_ref(), mimir_memory, job).await {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = mimir_memory.fail_summary(&job.job_id, &error.to_string());
            Err(error)
        }
    }
}
async fn enqueue_current_projection(
    agent: &Agent,
    source: SummarySource,
    min_new_user_messages: usize,
) -> Result<cersei_memory::SummaryJobRecord> {
    let Some(mimir_memory) = &agent.integrations.mimir_memory else {
        return Ok(empty_record("skipped_no_memory"));
    };
    let Some(session_store) = &agent.integrations.memory else {
        return Ok(empty_record("skipped_no_session_store"));
    };
    let Some(session_id) = agent.conversation.session_id.as_deref() else {
        return Ok(empty_record("skipped_no_session"));
    };

    let active_leaf = session_store.active_leaf_target(session_id).await?;
    let projection = session_store
        .project_session(session_id, active_leaf.clone())
        .await?;
    let projected_entry_ids = projected_entry_ids(&projection.projected_entries);
    if projected_entry_ids.is_empty() {
        return Ok(empty_record("skipped_empty_projection"));
    }
    let user_message_entry_ids = user_message_entry_ids(&projection.projected_entries);
    let request_id = format!("{:?}-{}", source, projected_entry_ids.len());
    let project = ProjectIdentity::for_cwd(&agent.runtime.working_dir);
    mimir_memory.enqueue_summary(SummaryJobInput {
        session_id: session_id.to_string(),
        project: Some(project),
        project_trusted: agent.runtime.project_trusted,
        active_leaf_id: active_leaf_id(&projection.active_leaf),
        projected_entry_ids,
        user_message_entry_ids,
        min_new_user_messages,
        request_id,
        source,
    })
}

async fn process_claimed_summary(
    agent: &Agent,
    session_store: &dyn SessionStore,
    mimir_memory: &cersei_memory::MimirMemory,
    job: &PendingSummaryJob,
) -> Result<()> {
    let active_leaf = job
        .active_leaf_id
        .as_ref()
        .map_or(SessionLeafTarget::Default, |id| {
            SessionLeafTarget::Entry(id.clone())
        });
    let projection = session_store
        .project_session(&job.session_id, active_leaf)
        .await?;
    let current_memory = mimir_memory.summary_context(job.project.as_ref(), job.trusted_project)?;
    let input = render_summary_input(job, &projection.projected_entries, &current_memory);
    if input.trim().is_empty() {
        mimir_memory.complete_summary(job, 0)?;
        return Ok(());
    }

    let model = agent
        .model
        .model
        .clone()
        .unwrap_or_else(|| "claude-sonnet-4-6".to_string());
    let mut request = CompletionRequest::new(model);
    request.system = Some(cersei_memory::summary_system_prompt().to_string());
    request.messages = vec![Message::user(input)];
    request.max_tokens = SUMMARY_MAX_OUTPUT_TOKENS;
    request.temperature = Some(0.0);

    let response = match tokio::time::timeout(
        SUMMARY_TIMEOUT,
        agent.provider.complete_blocking(request),
    )
    .await
    {
        Ok(Ok(response)) => response,
        Ok(Err(error)) => return Err(error),
        Err(_) => {
            return Err(cersei_types::CerseiError::Config(
                "summary timed out".to_string(),
            ));
        }
    };

    let output = response.message.model_text();
    let summary = output.trim();
    if !looks_like_markdown_summary(summary) {
        return Err(cersei_types::CerseiError::Config(
            "memory summary missing required Markdown headings".to_string(),
        ));
    }
    let writes = mimir_memory.append_session_summary(
        &job.session_id,
        summary,
        job.project.as_ref(),
        job.trusted_project,
    )?;
    mimir_memory.complete_summary(job, writes)?;
    Ok(())
}
fn looks_like_markdown_summary(text: &str) -> bool {
    let required = [
        "### Decisions",
        "### Project Patterns",
        "### Notes",
        "### Follow-ups",
    ];
    let trimmed = text.trim();
    !trimmed.is_empty() && required.iter().all(|heading| trimmed.contains(heading))
}

fn projected_entry_ids(entries: &[cersei_memory::ProjectedSessionEntry]) -> Vec<String> {
    entries
        .iter()
        .map(|entry| entry.entry_id().to_string())
        .collect()
}

fn user_message_entry_ids(entries: &[cersei_memory::ProjectedSessionEntry]) -> Vec<String> {
    entries
        .iter()
        .filter_map(|entry| {
            let ProjectedSessionEntry::Message(message) = entry else {
                return None;
            };
            (message.message.role() == Role::User).then(|| message.entry_id.clone())
        })
        .collect()
}

fn empty_record(status: &str) -> cersei_memory::SummaryJobRecord {
    cersei_memory::SummaryJobRecord {
        job_id: String::new(),
        status: status.to_string(),
        coalesced: false,
    }
}

fn render_summary_input(
    job: &PendingSummaryJob,
    entries: &[cersei_memory::ProjectedSessionEntry],
    current_memory: &str,
) -> String {
    let selected_ids = job
        .high_water_entry_ids
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let mut selected = entries
        .iter()
        .filter(|entry| selected_ids.contains(entry.entry_id()))
        .collect::<Vec<_>>();
    if selected.len() > SUMMARY_MAX_ENTRIES {
        selected = selected[selected.len() - SUMMARY_MAX_ENTRIES..].to_vec();
    }

    let mut text = String::new();
    let _ = writeln!(
        text,
        "Write a durable Markdown memory summary from this sanitized Mimir session delta. session_id={} request_id={} source={:?}",
        job.session_id, job.request_id, job.source
    );
    if !current_memory.trim().is_empty() {
        text.push('\n');
        text.push_str(current_memory.trim());
        text.push('\n');
    }
    for entry in selected {
        let message = entry.message();
        let Some(body) = sanitized_message_text(&message) else {
            continue;
        };
        let remaining = SUMMARY_MAX_INPUT_BYTES.saturating_sub(text.len());
        if remaining == 0 {
            break;
        }
        let body = truncate_at_char_boundary(&body, remaining.min(body.len()));
        let _ = writeln!(
            text,
            "\n<entry id=\"{}\" role=\"{:?}\">\n{}\n</entry>",
            entry.entry_id(),
            message.role(),
            body
        );
        if text.len() >= SUMMARY_MAX_INPUT_BYTES {
            break;
        }
    }
    text
}

fn sanitized_message_text(message: &Message) -> Option<String> {
    if is_memory_echo(message) || message.as_tool_result().is_some() {
        return None;
    }
    if !matches!(message.role(), Role::User | Role::Assistant) {
        return None;
    }
    let text = message.model_text();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut sanitized = String::new();
    let mut in_code_fence = false;
    for line in trimmed.lines() {
        let line = line.trim_end();
        if line.trim_start().starts_with("```") {
            in_code_fence = !in_code_fence;
            continue;
        }
        if in_code_fence || line.len() > 500 || looks_sensitive(line) {
            continue;
        }
        if !sanitized.is_empty() {
            sanitized.push('\n');
        }
        sanitized.push_str(line);
        if sanitized.len() >= SUMMARY_MAX_ENTRY_BYTES {
            break;
        }
    }
    let sanitized = truncate_at_char_boundary(&sanitized, SUMMARY_MAX_ENTRY_BYTES)
        .trim()
        .to_string();
    (!sanitized.is_empty()).then_some(sanitized)
}

fn looks_sensitive(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("api_key")
        || lower.contains("apikey")
        || lower.contains("secret")
        || lower.contains("password")
        || lower.contains("authorization:")
        || lower.contains("bearer ")
        || lower.contains("token=")
        || lower.contains("private key")
}

fn is_memory_echo(message: &Message) -> bool {
    let text = message.model_text();
    text.contains("<memory>") || text.contains("### MEMORY")
}

fn truncate_at_char_boundary(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn active_leaf_id(active_leaf: &SessionLeafTarget) -> Option<String> {
    match active_leaf {
        SessionLeafTarget::Entry(id) if !id.trim().is_empty() => Some(id.clone()),
        SessionLeafTarget::Default | SessionLeafTarget::Root | SessionLeafTarget::Entry(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_memory::{
        InMemorySessionStore, MemoryScope, ProjectedMessage, ProjectedSessionEntry,
        SessionAppendItem, SessionAppendParent,
    };
    use cersei_provider::{CompletionStream, Provider, ProviderCapabilities};
    use cersei_types::{StopReason, StreamEvent, Usage};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio::sync::mpsc;

    #[derive(Clone)]
    struct SummaryProvider {
        output: &'static str,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Provider for SummaryProvider {
        fn name(&self) -> &'static str {
            "summary-writer"
        }

        fn context_window(&self, _model: &str) -> u64 {
            128_000
        }

        fn capabilities(&self, _model: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(streaming_text(self.output))
        }
    }

    #[tokio::test]
    async fn run_completion_marks_dirty_without_provider_call() {
        let temp = tempfile::tempdir().expect("tempdir");
        let session_store = InMemorySessionStore::default();
        let outcome = session_store
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user(
                    "I prefer helix for Rust projects.",
                ))],
            )
            .await
            .expect("append succeeds");
        let memory = cersei_memory::MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        let provider = SummaryProvider {
            output: "unused summary output",
            calls: Arc::new(AtomicUsize::new(0)),
        };
        let calls = provider.calls.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("test-model")
            .working_dir(temp.path())
            .session_id("session-a")
            .memory(session_store)
            .mimir_memory(memory.clone())
            .build_sync()
            .expect("agent builds");

        mark_run_completion_dirty(&agent, &outcome).await;

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(memory.stats().expect("stats").pending_jobs, 0);
        assert!(memory.search("helix", 10, None, true).unwrap().is_empty());
    }

    #[tokio::test]
    async fn lifecycle_drain_processes_after_user_message_gate() {
        let temp = tempfile::tempdir().expect("tempdir");
        let session_store = InMemorySessionStore::default();
        let outcome = session_store
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("I prefer helix.")),
                    SessionAppendItem::Message(Message::user("Rust projects use cargo test.")),
                    SessionAppendItem::Message(Message::user("Keep final answers concise.")),
                ],
            )
            .await
            .expect("append succeeds");
        let memory = cersei_memory::MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        let provider = SummaryProvider {
            output: "### Decisions\n- None.\n### Project Patterns\n- None.\n### Notes\n- User prefers helix for Rust projects.\n### Follow-ups\n- None.",
            calls: Arc::new(AtomicUsize::new(0)),
        };
        let calls = provider.calls.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("test-model")
            .working_dir(temp.path())
            .session_id("session-a")
            .memory(session_store)
            .mimir_memory(memory.clone())
            .build_sync()
            .expect("agent builds");

        mark_run_completion_dirty(&agent, &outcome).await;
        let record = enqueue_and_process(&agent, SummarySource::SessionDrain, 3)
            .await
            .expect("drain succeeds");

        assert_eq!(record.status, "completed");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(memory.stats().expect("stats").pending_jobs, 0);

        let project = ProjectIdentity::for_cwd(temp.path());
        let hits = memory
            .search("helix", 10, Some(&project), true)
            .expect("search succeeds");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].scope, MemoryScope::Project);
    }

    #[tokio::test]
    async fn lifecycle_drain_targets_just_enqueued_session_job() {
        let temp = tempfile::tempdir().expect("tempdir");
        let session_store = InMemorySessionStore::default();
        session_store
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("current preference one")),
                    SessionAppendItem::Message(Message::user("current preference two")),
                    SessionAppendItem::Message(Message::user("current preference three")),
                ],
            )
            .await
            .expect("append succeeds");
        let memory = cersei_memory::MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        let old = memory
            .enqueue_summary(cersei_memory::SummaryJobInput {
                session_id: "older-session".to_string(),
                project: None,
                project_trusted: true,
                active_leaf_id: None,
                projected_entry_ids: vec![
                    "old-1".to_string(),
                    "old-2".to_string(),
                    "old-3".to_string(),
                ],
                user_message_entry_ids: vec![
                    "old-1".to_string(),
                    "old-2".to_string(),
                    "old-3".to_string(),
                ],
                min_new_user_messages: 3,
                request_id: "old-drain".to_string(),
                source: SummarySource::SessionDrain,
            })
            .expect("old job queues");
        let provider = SummaryProvider {
            output: "### Decisions\n- None.\n### Project Patterns\n- None.\n### Notes\n- None.\n### Follow-ups\n- None.",
            calls: Arc::new(AtomicUsize::new(0)),
        };
        let calls = provider.calls.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("test-model")
            .working_dir(temp.path())
            .session_id("session-a")
            .memory(session_store)
            .mimir_memory(memory.clone())
            .build_sync()
            .expect("agent builds");

        let record = enqueue_and_process(&agent, SummarySource::SessionDrain, 3)
            .await
            .expect("drain succeeds");

        assert_eq!(record.status, "completed");
        assert_ne!(record.job_id, old.job_id);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            memory
                .claim_summary_job(&old.job_id)
                .expect("old job claim checks")
                .is_some(),
            "older pending job should not be drained by the current session"
        );
    }

    #[test]
    fn user_message_gate_ignores_generated_projection_entries() {
        let entries = vec![
            ProjectedSessionEntry::BranchSummary(ProjectedMessage {
                entry_id: "summary-1".to_string(),
                message: Message::user("generated branch summary"),
            }),
            ProjectedSessionEntry::Message(ProjectedMessage {
                entry_id: "user-1".to_string(),
                message: Message::user("real user message"),
            }),
            ProjectedSessionEntry::Message(ProjectedMessage {
                entry_id: "assistant-1".to_string(),
                message: Message::assistant("assistant"),
            }),
        ];

        assert_eq!(user_message_entry_ids(&entries), vec!["user-1"]);
    }

    #[tokio::test]
    async fn malformed_summary_output_fails_without_advancing_high_water() {
        let temp = tempfile::tempdir().expect("tempdir");
        let session_store = InMemorySessionStore::default();
        session_store
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("remember nothing")),
                    SessionAppendItem::Message(Message::user("still remember nothing")),
                ],
            )
            .await
            .expect("append succeeds");
        let memory = cersei_memory::MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        let provider = SummaryProvider {
            output: "not markdown",
            calls: Arc::new(AtomicUsize::new(0)),
        };
        let calls = provider.calls.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("test-model")
            .working_dir(temp.path())
            .session_id("session-a")
            .memory(session_store)
            .mimir_memory(memory.clone())
            .build_sync()
            .expect("agent builds");

        let error = enqueue_and_process(&agent, SummarySource::Manual, 2)
            .await
            .expect_err("malformed summary output should fail drain");
        assert!(
            error
                .to_string()
                .contains("missing required Markdown headings")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(memory.stats().expect("stats").pending_jobs, 0);
        let retry = enqueue_summary(&agent, SummarySource::Manual, 2)
            .await
            .expect("failed extraction should leave delta retryable");
        assert_eq!(retry.status, "pending");
        assert!(!retry.job_id.is_empty());
        assert!(
            memory
                .search("remember", 10, None, true)
                .unwrap()
                .is_empty()
        );
    }

    fn streaming_text(text: &'static str) -> CompletionStream {
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: "message-1".to_string(),
                    model: "summary-writer".to_string(),
                })
                .await;
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            let _ = tx
                .send(StreamEvent::TextDelta {
                    index: 0,
                    text: text.to_string(),
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
            let _ = tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage::default()),
                })
                .await;
            let _ = tx.send(StreamEvent::MessageStop).await;
        });
        CompletionStream::new(rx)
    }

    async fn enqueue_and_process(
        agent: &Agent,
        source: SummarySource,
        min_new_user_messages: usize,
    ) -> Result<cersei_memory::SummaryJobRecord> {
        let mut record = enqueue_summary(agent, source, min_new_user_messages).await?;
        if !record.job_id.is_empty() {
            let memory = agent
                .integrations
                .mimir_memory
                .as_ref()
                .expect("test agent should have Mimir memory");
            let job = memory
                .claim_summary_job(&record.job_id)?
                .expect("summary job should be pending");
            process_claimed_summary_job(agent, &job).await?;
            record.status = "completed".to_string();
        }
        Ok(record)
    }
}
