use std::{collections::HashMap, sync::Arc};

use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        CreateTerminalRequest, EnvVariable, KillTerminalRequest, ReleaseTerminalRequest, SessionId,
        TerminalId, TerminalOutputRequest, WaitForTerminalExitRequest,
    },
};
use async_trait::async_trait;
use mimir_agent::{
    SessionEventEmitter,
    events::{SessionEvent, ToolEvent},
};
use mimir_tools::{
    ShellProcessAdapter, ShellProcessAdapterHandle, ShellProcessLaunch, ShellProcessOutput,
    ToolContext,
};
use tokio::sync::Mutex;

#[derive(Clone)]
pub(super) struct AcpTerminalRuntime(Arc<Inner>);

struct Inner {
    connection: ConnectionTo<Client>,
    session_id: SessionId,
    entries: Mutex<HashMap<u32, Entry>>,
    tools: Mutex<HashMap<String, ToolBinding>>,
}

#[derive(Clone)]
struct ToolBinding {
    session_id: u32,
    invocation_id: Option<String>,
}

pub(super) struct TerminalBinding {
    pub invocation_id: String,
    pub terminal_id: String,
}

struct Entry {
    terminal_id: TerminalId,
    output: String,
    running: bool,
}

impl AcpTerminalRuntime {
    pub(super) fn new(connection: ConnectionTo<Client>, session_id: SessionId) -> Self {
        Self(Arc::new(Inner {
            connection,
            session_id,
            entries: Mutex::new(HashMap::new()),
            tools: Mutex::new(HashMap::new()),
        }))
    }

    pub(super) fn extensions(&self) -> mimir_tools::Extensions {
        let extensions = mimir_tools::Extensions::default();
        let adapter: ShellProcessAdapterHandle = Arc::new(self.clone());
        extensions.insert(adapter);
        extensions.insert(self.clone());
        extensions
    }

    /// Attachment-owned handles recover a coalesced/evicted attachment event.
    /// They are never stored in the durable transcript or used by replay.
    pub(super) async fn bindings(&self) -> Vec<TerminalBinding> {
        let tools = self.0.tools.lock().await.clone();
        let entries = self.0.entries.lock().await;
        tools
            .into_values()
            .filter_map(|binding| {
                let invocation_id = binding.invocation_id?;
                let entry = entries.get(&binding.session_id)?;
                Some(TerminalBinding {
                    invocation_id,
                    terminal_id: entry.terminal_id.to_string(),
                })
            })
            .collect()
    }

    pub(super) async fn finish_tool(&self, tool_id: &str, retained: bool) {
        let Some(binding) = self.0.tools.lock().await.remove(tool_id) else {
            return;
        };
        let session_id = binding.session_id;
        if retained {
            return;
        }
        let terminal_id = {
            let entries = self.0.entries.lock().await;
            entries
                .get(&session_id)
                .filter(|entry| !entry.running)
                .map(|entry| entry.terminal_id.clone())
        };
        let Some(terminal_id) = terminal_id else {
            return;
        };
        if self.release_terminal(terminal_id).await.is_ok() {
            self.0.entries.lock().await.remove(&session_id);
        }
    }

    pub(super) async fn shutdown(&self) {
        let entries = self
            .0
            .entries
            .lock()
            .await
            .drain()
            .map(|(_, entry)| entry)
            .collect::<Vec<_>>();
        self.0.tools.lock().await.clear();
        for entry in entries {
            if entry.running {
                let _ = self.kill_terminal(entry.terminal_id.clone()).await;
            }
            let _ = self.release_terminal(entry.terminal_id).await;
        }
    }

    async fn terminal_id(&self, session_id: u32) -> Result<TerminalId, String> {
        self.0
            .entries
            .lock()
            .await
            .get(&session_id)
            .map(|entry| entry.terminal_id.clone())
            .ok_or_else(|| format!("Unknown retained session: {session_id}"))
    }

    async fn attach(&self, ctx: &ToolContext, session_id: u32, terminal_id: &TerminalId) {
        let Some(tool_id) = &ctx.tool_call_id else {
            return;
        };
        self.0.tools.lock().await.insert(
            tool_id.clone(),
            ToolBinding {
                session_id,
                invocation_id: ctx.invocation_id.clone(),
            },
        );
        if let Some(events) = ctx.extensions.get::<SessionEventEmitter>() {
            events.emit(SessionEvent::Tool(ToolEvent::TerminalAttached {
                id: tool_id.clone(),
                terminal_id: terminal_id.to_string(),
            }));
        }
    }

    async fn kill_terminal(&self, terminal_id: TerminalId) -> Result<(), String> {
        self.0
            .connection
            .send_request(KillTerminalRequest::new(
                self.0.session_id.clone(),
                terminal_id,
            ))
            .block_task()
            .await
            .map(|_| ())
            .map_err(|error| format!("ACP terminal/kill failed: {error}"))
    }

    async fn release_terminal(&self, terminal_id: TerminalId) -> Result<(), String> {
        self.0
            .connection
            .send_request(ReleaseTerminalRequest::new(
                self.0.session_id.clone(),
                terminal_id,
            ))
            .block_task()
            .await
            .map(|_| ())
            .map_err(|error| format!("ACP terminal/release failed: {error}"))
    }
}

#[async_trait]
impl ShellProcessAdapter for AcpTerminalRuntime {
    async fn start(&self, launch: ShellProcessLaunch, ctx: &ToolContext) -> Result<(), String> {
        let request = CreateTerminalRequest::new(self.0.session_id.clone(), launch.program)
            .args(launch.args)
            .env(
                launch
                    .env
                    .into_iter()
                    .map(|(name, value)| EnvVariable::new(name, value))
                    .collect(),
            )
            .cwd(launch.cwd)
            .output_byte_limit(launch.output_byte_limit);
        let response = self
            .0
            .connection
            .send_request(request)
            .block_task()
            .await
            .map_err(|error| format!("ACP terminal/create failed: {error}"))?;
        self.0.entries.lock().await.insert(
            launch.session_id,
            Entry {
                terminal_id: response.terminal_id.clone(),
                output: String::new(),
                running: true,
            },
        );
        self.attach(ctx, launch.session_id, &response.terminal_id)
            .await;
        Ok(())
    }

    async fn wait(&self, session_id: u32) -> Result<Option<i32>, String> {
        let terminal_id = self.terminal_id(session_id).await?;
        let response = self
            .0
            .connection
            .send_request(WaitForTerminalExitRequest::new(
                self.0.session_id.clone(),
                terminal_id.clone(),
            ))
            .block_task()
            .await;
        if let Some(entry) = self.0.entries.lock().await.get_mut(&session_id) {
            entry.running = false;
        }
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                let _ = self.kill_terminal(terminal_id).await;
                return Err(format!("ACP terminal/wait_for_exit failed: {error}"));
            }
        };
        Ok(response
            .exit_status
            .exit_code
            .and_then(|code| i32::try_from(code).ok()))
    }

    async fn output(&self, session_id: u32) -> Result<ShellProcessOutput, String> {
        let terminal_id = self.terminal_id(session_id).await?;
        let response = self
            .0
            .connection
            .send_request(TerminalOutputRequest::new(
                self.0.session_id.clone(),
                terminal_id,
            ))
            .block_task()
            .await
            .map_err(|error| format!("ACP terminal/output failed: {error}"))?;
        let mut entries = self.0.entries.lock().await;
        let entry = entries
            .get_mut(&session_id)
            .ok_or_else(|| format!("Unknown retained session: {session_id}"))?;
        if response.exit_status.is_some() {
            entry.running = false;
        }
        let output = if response.output == entry.output {
            String::new()
        } else if !response.truncated && response.output.starts_with(&entry.output) {
            response.output[entry.output.len()..].to_string()
        } else if response.truncated {
            format!("...[terminal output truncated]...\n{}", response.output)
        } else {
            response.output.clone()
        };
        entry.output = response.output;
        Ok(ShellProcessOutput {
            output,
            truncated: response.truncated,
        })
    }

    async fn kill(&self, session_id: u32) -> Result<(), String> {
        let terminal_id = self.terminal_id(session_id).await?;
        self.kill_terminal(terminal_id).await?;
        if let Some(entry) = self.0.entries.lock().await.get_mut(&session_id) {
            entry.running = false;
        }
        Ok(())
    }
}
