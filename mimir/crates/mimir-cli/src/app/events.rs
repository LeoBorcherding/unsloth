use color_eyre::eyre::OptionExt;
use ratatui::termina::{Event as TerminalEvent, EventReader};
use std::{fmt, io, path::PathBuf, sync::Arc, time::Duration};
use tokio::sync::mpsc;

use crate::llm::connection::Connection;
use crate::oauth::chatgpt::DeviceCodeInfo;
use crate::session::{SessionListItem, SessionListResult};
use crate::ui::clipboard::ClipboardImage;

use crate::state::SubmittedPrompt;
use cersei_provider::registry::ProviderCredential;

const TERMINAL_EVENT_POLL_TIMEOUT: Duration = Duration::from_millis(100);

#[derive(Debug)]
pub enum Event {
    Terminal(TerminalEvent),
    App(AppEvent),
}

#[derive(Debug, Default)]
pub struct ShellOutputBuffer {
    text: String,
    event_queued: bool,
}

impl ShellOutputBuffer {
    pub(crate) fn push(&mut self, delta: &str) -> bool {
        const MAX_PENDING_BYTES: usize = 64 * 1024;
        let available = MAX_PENDING_BYTES.saturating_sub(self.text.len());
        let mut end = delta.len().min(available);
        while end > 0 && !delta.is_char_boundary(end) {
            end -= 1;
        }
        self.text.push_str(&delta[..end]);
        if self.event_queued || self.text.is_empty() {
            return false;
        }
        self.event_queued = true;
        true
    }

    pub(crate) fn drain(&mut self) -> String {
        self.event_queued = false;
        std::mem::take(&mut self.text)
    }
}

#[derive(Debug)]
pub enum AppEvent {
    SubmitInput(SubmittedPrompt),

    ClipboardPasteFinished {
        request_id: u64,
        result: Result<ClipboardImage, String>,
    },
    ShellCommandOutput {
        request_id: u64,
        buffer: Arc<std::sync::Mutex<ShellOutputBuffer>>,
    },

    ShellCommandFinished {
        request_id: u64,
        result: Box<Result<cersei_agent::FinishedTool, String>>,
    },
    PlanArtifactChanged {
        generation: u64,
        path: PathBuf,
    },
    PlanArtifactWatchFailed {
        generation: u64,
        path: PathBuf,
        message: String,
    },
    GitBranchResolved {
        branch: Option<String>,
    },

    MentionSearchUpdated,
    SessionsLoaded {
        request_id: u64,
        result: Result<SessionListResult, String>,
    },
    FollowUpPromptPersisted {
        request_id: u64,
        session_id: String,
        command_id: String,
        agent: FollowUpPromptAgent,
        result: Result<String, String>,
    },
    CompressionFinished {
        request_id: u64,
        session_id: String,
        result: Result<cersei_agent::HistoryCompressionOutcome, String>,
    },

    FollowUpPromptStatusPersisted {
        request_id: u64,
        session_id: String,
        command_id: String,
        result: Result<(), String>,
    },
    SessionResumed {
        request_id: u64,
        session: SessionListItem,
        result: Box<Result<Arc<cersei_memory::SessionProjectionSnapshot>, String>>,
    },
    LoginModelsFetched {
        request_id: u64,
        result: Result<Vec<String>, String>,
    },
    ProviderModelsRefreshed {
        request_id: u64,
        results: Vec<(String, Result<Vec<String>, String>)>,
    },

    ModelsDevCatalogRefreshed {
        result: Result<Option<crate::config::ModelsDevCatalogSnapshot>, String>,
    },

    McpCommandFinished {
        request_id: u64,
        session_id: String,
        action: &'static str,
        reload_catalog: bool,
        warnings: Vec<String>,
        result: Result<Vec<crate::mcp::McpServerStatus>, String>,
    },

    ChatGptOAuthDeviceCodeStarted {
        request_id: u64,
        info: DeviceCodeInfo,
    },
    ChatGptOAuthFinished {
        request_id: u64,
        result: Result<ProviderCredential, String>,
    },
    ProviderReachabilityResolved {
        provider_id: String,
        reachable: bool,
    },
    AgentRebuildRequested {
        request_id: u64,
    },
    AgentRebuilt {
        request_id: u64,
        result: Box<Result<RebuiltAgent, String>>,
    },
    SessionAgentAttached {
        request_id: u64,
        session_id: String,
        result: Box<Result<RebuiltAgent, String>>,
    },
    SubagentCompleted {
        session_id: String,
        run_id: String,
    },
    StartSubagentFollowUp,

    TreeSnapshotLoaded {
        request_id: u64,
        session_id: String,
        result: Result<Arc<cersei_memory::SessionTreeSnapshot>, String>,
    },
    TreeForkFinished {
        request_id: u64,
        source_session_id: String,
        result: Box<Result<TreeForkResult, String>>,
    },
    NewSession,
    OpenTree,
    Cancel,
    Quit,
}

#[derive(Debug)]
pub struct TreeForkResult {
    pub target_session_id: String,
    pub projection: Arc<cersei_memory::SessionProjectionSnapshot>,
    pub editor_text: Option<String>,
    pub copied_plan_path: Option<PathBuf>,
}

#[derive(Clone)]
pub struct FollowUpPromptAgent(pub Arc<cersei_agent::Agent>);

impl fmt::Debug for FollowUpPromptAgent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("FollowUpPromptAgent")
            .field(&"<agent>")
            .finish()
    }
}
pub struct RebuiltAgent {
    pub agent: Arc<cersei_agent::Agent>,
    pub connection: Connection,
    pub supports_thinking: bool,
    pub subagent_warnings: Vec<String>,
}

impl fmt::Debug for RebuiltAgent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RebuiltAgent")
            .field("connection", &self.connection)
            .field("supports_thinking", &self.supports_thinking)
            .field("subagent_warnings", &self.subagent_warnings)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub struct EventHandler {
    sender: mpsc::UnboundedSender<Event>,
    receiver: mpsc::UnboundedReceiver<Event>,
}

impl EventHandler {
    pub fn new(reader: EventReader) -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        let task_sender = sender.clone();
        tokio::spawn(async move {
            let reader_sender = task_sender.clone();
            let reader_handle = tokio::task::spawn_blocking(move || {
                read_terminal_events(&reader, &reader_sender);
            });
            task_sender.closed().await;
            let _ = reader_handle.await;
        });
        Self { sender, receiver }
    }

    #[cfg(test)]
    pub fn new_for_test() -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self { sender, receiver }
    }

    pub async fn next(&mut self) -> color_eyre::Result<Event> {
        self.receiver
            .recv()
            .await
            .ok_or_eyre("Failed to receive event")
    }

    pub fn sender(&self) -> mpsc::UnboundedSender<Event> {
        self.sender.clone()
    }

    pub fn send(&mut self, app_event: AppEvent) {
        let _ = self.sender.send(Event::App(app_event));
    }
}

#[cfg(test)]
impl Default for EventHandler {
    fn default() -> Self {
        Self::new_for_test()
    }
}

fn read_terminal_events(reader: &EventReader, sender: &mpsc::UnboundedSender<Event>) {
    while !sender.is_closed() {
        match reader.poll(Some(TERMINAL_EVENT_POLL_TIMEOUT), |_| true) {
            Ok(true) => match reader.read(|_| true) {
                Ok(event) => {
                    if sender.send(Event::Terminal(event)).is_err() {
                        break;
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            },
            Ok(false) => {}
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
}
