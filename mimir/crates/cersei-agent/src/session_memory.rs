//! Session-memory daily handoff helpers.
//!
//! Lifecycle memory writes are deterministic local Markdown appends. They do not
//! call a model provider, enqueue background summary jobs, or couple to context
//! compaction.

use std::fmt::Write as _;

use cersei_memory::{DailyLogRequest, ProjectIdentity, ProjectedSessionEntry};
use cersei_types::{Message, Result, Role};

use crate::Agent;

const HANDOFF_MAX_ENTRIES: usize = 24;
const HANDOFF_MAX_BYTES: usize = 12 * 1024;
const HANDOFF_MAX_ENTRY_BYTES: usize = 800;

/// Why a daily handoff is being appended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DailyHandoffReason {
    SessionExit,
    SessionSwitch,
    HeadlessCompletion,
    Manual,
}

impl DailyHandoffReason {
    /// Returns a stable reason label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionExit => "session_exit",
            Self::SessionSwitch => "session_switch",
            Self::HeadlessCompletion => "headless_completion",
            Self::Manual => "manual",
        }
    }
}

/// Status returned by a daily handoff attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DailyHandoffStatus {
    Written,
    SkippedUntrustedProject,
    SkippedNoMemory,
    SkippedNoSessionStore,
    SkippedNoSession,
    SkippedEmptyProjection,
}

impl DailyHandoffStatus {
    /// Returns a stable status label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Written => "written",
            Self::SkippedUntrustedProject => "skipped_untrusted_project",
            Self::SkippedNoMemory => "skipped_no_memory",
            Self::SkippedNoSessionStore => "skipped_no_session_store",
            Self::SkippedNoSession => "skipped_no_session",
            Self::SkippedEmptyProjection => "skipped_empty_projection",
        }
    }
}

/// Result of a lifecycle daily handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DailyHandoffOutcome {
    pub status: DailyHandoffStatus,
    pub entries_written: usize,
}

impl DailyHandoffOutcome {
    const fn skipped(status: DailyHandoffStatus) -> Self {
        Self {
            status,
            entries_written: 0,
        }
    }

    const fn written(entries_written: usize) -> Self {
        Self {
            status: DailyHandoffStatus::Written,
            entries_written,
        }
    }
}

/// Appends a deterministic daily handoff for the agent's active session.
///
/// # Errors
/// Returns an error when session projection or Markdown persistence fails.
pub async fn append_daily_handoff(
    agent: &Agent,
    reason: DailyHandoffReason,
) -> Result<DailyHandoffOutcome> {
    if !agent.runtime.project_trusted {
        return Ok(DailyHandoffOutcome::skipped(
            DailyHandoffStatus::SkippedUntrustedProject,
        ));
    }
    let Some(mimir_memory) = &agent.integrations.mimir_memory else {
        return Ok(DailyHandoffOutcome::skipped(
            DailyHandoffStatus::SkippedNoMemory,
        ));
    };
    let Some(session_store) = &agent.integrations.memory else {
        return Ok(DailyHandoffOutcome::skipped(
            DailyHandoffStatus::SkippedNoSessionStore,
        ));
    };
    let Some(session_id) = agent.conversation.session_id.as_deref() else {
        return Ok(DailyHandoffOutcome::skipped(
            DailyHandoffStatus::SkippedNoSession,
        ));
    };

    let active_leaf = session_store.active_leaf_target(session_id).await?;
    let projection = session_store
        .project_session(session_id, active_leaf.clone())
        .await?;
    let Some(content) = render_daily_handoff(
        session_id,
        active_leaf_id(&active_leaf),
        reason,
        &projection.projected_entries,
    ) else {
        return Ok(DailyHandoffOutcome::skipped(
            DailyHandoffStatus::SkippedEmptyProjection,
        ));
    };

    let project = ProjectIdentity::for_cwd(&agent.runtime.working_dir);
    let entries_written = mimir_memory.append_daily_log(
        DailyLogRequest::lifecycle(content, Some(project), Some(session_id.to_string())),
        agent.runtime.project_trusted,
    )?;
    Ok(DailyHandoffOutcome::written(entries_written))
}

fn render_daily_handoff(
    session_id: &str,
    active_leaf_id: Option<&str>,
    reason: DailyHandoffReason,
    entries: &[ProjectedSessionEntry],
) -> Option<String> {
    let mut snippets = entries
        .iter()
        .filter_map(handoff_snippet)
        .collect::<Vec<_>>();
    if snippets.is_empty() {
        return None;
    }
    if snippets.len() > HANDOFF_MAX_ENTRIES {
        snippets = snippets[snippets.len() - HANDOFF_MAX_ENTRIES..].to_vec();
    }

    let mut text = String::new();
    let _ = writeln!(text, "# Session handoff");
    let _ = writeln!(text, "- reason: {}", reason.as_str());
    let _ = writeln!(text, "- session_id: `{session_id}`");
    if let Some(active_leaf_id) = active_leaf_id {
        let _ = writeln!(text, "- active_leaf_id: `{active_leaf_id}`");
    }
    let _ = writeln!(text, "- sanitized_entries: {}", snippets.len());
    text.push_str("\n## Recent sanitized context\n");

    for snippet in snippets {
        let _ = write!(
            text,
            "\n### {} `{}`\n{}\n",
            role_label(snippet.role),
            snippet.entry_id,
            snippet.body
        );
        if text.len() >= HANDOFF_MAX_BYTES {
            text = truncate_owned(&text, HANDOFF_MAX_BYTES);
            break;
        }
    }

    Some(text.trim().to_string())
}

#[derive(Debug, Clone)]
struct HandoffSnippet {
    entry_id: String,
    role: Role,
    body: String,
}

fn handoff_snippet(entry: &ProjectedSessionEntry) -> Option<HandoffSnippet> {
    let ProjectedSessionEntry::Message(projected) = entry else {
        return None;
    };
    let body = sanitized_message_text(&projected.message)?;
    Some(HandoffSnippet {
        entry_id: projected.entry_id.clone(),
        role: projected.message.role(),
        body,
    })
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
        if sanitized.len() >= HANDOFF_MAX_ENTRY_BYTES {
            break;
        }
    }
    let sanitized = truncate_owned(&sanitized, HANDOFF_MAX_ENTRY_BYTES)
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
    text.contains("<memory>") || text.contains("## Memory") || text.contains("### MEMORY")
}

fn truncate_owned(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn active_leaf_id(active_leaf: &cersei_memory::SessionLeafTarget) -> Option<&str> {
    match active_leaf {
        cersei_memory::SessionLeafTarget::Entry(id) if !id.trim().is_empty() => Some(id.as_str()),
        cersei_memory::SessionLeafTarget::Default
        | cersei_memory::SessionLeafTarget::Root
        | cersei_memory::SessionLeafTarget::Entry(_) => None,
    }
}

const fn role_label(role: Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::System => "system",
        Role::ToolResult => "tool_result",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_memory::{
        InMemorySessionStore, MemoryScope, ProjectedMessage, SessionAppendItem,
        SessionAppendParent, SessionStore,
    };
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Clone)]
    struct CountingProvider {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Provider for CountingProvider {
        fn name(&self) -> &'static str {
            "counting-provider"
        }

        fn context_window(&self, _model: &str) -> u64 {
            128_000
        }

        fn capabilities(&self, _model: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let (_tx, rx) = tokio::sync::mpsc::channel(1);
            Ok(CompletionStream::new(rx))
        }
    }

    #[tokio::test]
    async fn daily_handoff_writes_sanitized_log_without_provider_call() {
        let temp = tempfile::tempdir().expect("tempdir");
        let session_store = InMemorySessionStore::default();
        session_store
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user(
                        "I prefer helix for Rust projects.\napi_key=super-secret",
                    )),
                    SessionAppendItem::Message(Message::assistant(
                        "Acknowledged. I will use focused Rust tests.",
                    )),
                ],
            )
            .await
            .expect("append succeeds");
        let memory = cersei_memory::MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        let provider = CountingProvider {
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

        let outcome = append_daily_handoff(&agent, DailyHandoffReason::SessionExit)
            .await
            .expect("handoff succeeds");

        assert_eq!(outcome.status, DailyHandoffStatus::Written);
        assert_eq!(outcome.entries_written, 1);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let project = ProjectIdentity::for_cwd(temp.path());
        let daily = memory
            .read_daily_log(None, Some(&project), true)
            .expect("daily read succeeds")
            .expect("daily log exists");
        assert!(daily.contains("session_exit"));
        assert!(daily.contains("I prefer helix"));
        assert!(daily.contains("focused Rust tests"));
        assert!(!daily.contains("super-secret"));
        let hits = memory
            .search("helix", 10, Some(&project), true)
            .expect("search succeeds");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].scope, MemoryScope::Project);
    }

    #[tokio::test]
    async fn daily_handoff_skips_untrusted_projects() {
        let temp = tempfile::tempdir().expect("tempdir");
        let session_store = InMemorySessionStore::default();
        session_store
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user(
                    "remember nothing",
                ))],
            )
            .await
            .expect("append succeeds");
        let memory = cersei_memory::MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        let agent = Agent::builder()
            .provider(CountingProvider {
                calls: Arc::new(AtomicUsize::new(0)),
            })
            .working_dir(temp.path())
            .session_id("session-a")
            .memory(session_store)
            .mimir_memory(memory.clone())
            .project_trusted(false)
            .build_sync()
            .expect("agent builds");

        let outcome = append_daily_handoff(&agent, DailyHandoffReason::SessionSwitch)
            .await
            .expect("handoff skips cleanly");

        assert_eq!(outcome.status, DailyHandoffStatus::SkippedUntrustedProject);
        let project = ProjectIdentity::for_cwd(temp.path());
        assert!(
            memory
                .read_daily_log(None, Some(&project), true)
                .expect("daily read succeeds")
                .is_none()
        );
    }

    #[test]
    fn handoff_render_ignores_generated_entries_and_memory_echoes() {
        let entries = vec![
            ProjectedSessionEntry::BranchSummary(ProjectedMessage {
                entry_id: "summary-1".to_string(),
                message: Message::user("generated branch summary"),
            }),
            ProjectedSessionEntry::Message(ProjectedMessage {
                entry_id: "memory-1".to_string(),
                message: Message::assistant("## Memory\nold snapshot"),
            }),
            ProjectedSessionEntry::Message(ProjectedMessage {
                entry_id: "user-1".to_string(),
                message: Message::user("real user preference"),
            }),
        ];

        let handoff = render_daily_handoff("session-a", None, DailyHandoffReason::Manual, &entries)
            .expect("handoff renders");

        assert!(handoff.contains("real user preference"));
        assert!(!handoff.contains("generated branch summary"));
        assert!(!handoff.contains("old snapshot"));
    }
}
