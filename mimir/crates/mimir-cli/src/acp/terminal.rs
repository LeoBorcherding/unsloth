use std::sync::{Arc, Mutex};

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
    ShellProcess, ShellProcessAdapter, ShellProcessAdapterHandle, ShellProcessHandle,
    ShellProcessLaunch, ShellProcessOutput, ToolContext,
};
use tokio::sync::Notify;

#[cfg(test)]
mod tests;

#[derive(Clone)]
pub(super) struct AcpTerminalRuntime(Arc<Inner>);

struct Inner {
    connection: ConnectionTo<Client>,
    session_id: SessionId,
    entries: Mutex<Vec<Arc<Process>>>,
    changed: Arc<Notify>,
    cleanup: tokio::sync::Mutex<()>,
}

pub(super) struct TerminalBinding {
    pub invocation_id: String,
    pub terminal_id: String,
}

/// One immutable launch. Numeric shell IDs never route frontend operations.
struct Process {
    connection: ConnectionTo<Client>,
    session_id: SessionId,
    terminal_id: TerminalId,
    invocation_id: Option<String>,
    state: Mutex<ProcessState>,
    changed: Arc<Notify>,
}

#[derive(Default)]
struct ProcessState {
    output: String,
    running: bool,
    retired: bool,
    published: bool,
    operations: usize,
}

struct Operation<'a>(&'a Process);

impl Drop for Operation<'_> {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().operations -= 1;
        self.0.changed.notify_one();
    }
}

impl AcpTerminalRuntime {
    pub(super) fn new(connection: ConnectionTo<Client>, session_id: SessionId) -> Self {
        Self(Arc::new(Inner {
            connection,
            session_id,
            entries: Mutex::new(Vec::new()),
            changed: Arc::new(Notify::new()),
            cleanup: tokio::sync::Mutex::new(()),
        }))
    }

    pub(super) fn extensions(&self) -> mimir_tools::Extensions {
        let extensions = mimir_tools::Extensions::default();
        let adapter: ShellProcessAdapterHandle = Arc::new(self.clone());
        extensions.insert(adapter);
        extensions.insert(self.clone());
        extensions
    }

    /// Wake the existing attachment projector; retirement has no separate worker.
    pub(super) async fn changed(&self) {
        self.0.changed.notified().await;
    }

    pub(super) async fn bindings(&self) -> Vec<TerminalBinding> {
        self.0
            .entries
            .lock()
            .unwrap()
            .iter()
            .filter_map(|process| {
                if process.state.lock().unwrap().published {
                    return None;
                }
                Some(TerminalBinding {
                    invocation_id: process.invocation_id.clone()?,
                    terminal_id: process.terminal_id.to_string(),
                })
            })
            .collect()
    }

    /// Called only after ordered local publication, including recovered cards.
    pub(super) async fn finish_tool(&self, invocation_id: &str) {
        for process in self.0.entries.lock().unwrap().iter() {
            if process.invocation_id.as_deref() == Some(invocation_id) {
                process.state.lock().unwrap().published = true;
            }
        }
        // Unsuccessful cleanup remains in entries for the next drain/teardown.
        let _ = self.cleanup_retired().await;
    }

    pub(super) async fn cleanup_retired(&self) -> Result<(), String> {
        let _cleanup = self.0.cleanup.lock().await;
        self.release_retired().await
    }

    async fn release_retired(&self) -> Result<(), String> {
        let entries = self.0.entries.lock().unwrap().clone();
        for process in entries {
            let eligible = {
                let state = process.state.lock().unwrap();
                state.retired && state.published && state.operations == 0
            };
            if !eligible {
                continue;
            }
            if process.state.lock().unwrap().running {
                process.kill_terminal().await?;
            }
            process
                .connection
                .send_request(ReleaseTerminalRequest::new(
                    process.session_id.clone(),
                    process.terminal_id.clone(),
                ))
                .block_task()
                .await
                .map_err(|error| format!("ACP terminal/release failed: {error}"))?;
            self.0
                .entries
                .lock()
                .unwrap()
                .retain(|entry| !Arc::ptr_eq(entry, &process));
        }
        Ok(())
    }

    /// Delivery is definitively closed, but only runtime retirement ends retention.
    /// Failed RPCs retain ownership, so another teardown attempt can retry.
    pub(super) async fn shutdown(&self) -> Result<(), String> {
        let _cleanup = self.0.cleanup.lock().await;
        let entries = self.0.entries.lock().unwrap().clone();
        for process in entries {
            let kill = {
                let mut state = process.state.lock().unwrap();
                state.published = true;
                state.retired && state.running
            };
            if kill {
                process.kill_terminal().await?;
            }
        }
        loop {
            let changed = self.0.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            self.release_retired().await?;
            {
                let entries = self.0.entries.lock().unwrap();
                if entries.is_empty() {
                    return Ok(());
                }
                if entries
                    .iter()
                    .any(|process| !process.state.lock().unwrap().retired)
                {
                    return Err("ACP terminal cleanup is pending runtime retention ending".into());
                }
            }
            changed.await;
        }
    }
}

impl Process {
    fn operation(&self) -> Result<Operation<'_>, String> {
        let mut state = self.state.lock().unwrap();
        if state.retired {
            return Err("ACP terminal launch has retired".into());
        }
        state.operations += 1;
        Ok(Operation(self))
    }

    async fn kill_terminal(&self) -> Result<(), String> {
        self.connection
            .send_request(KillTerminalRequest::new(
                self.session_id.clone(),
                self.terminal_id.clone(),
            ))
            .block_task()
            .await
            .map_err(|error| format!("ACP terminal/kill failed: {error}"))?;
        self.state.lock().unwrap().running = false;
        Ok(())
    }
}

#[async_trait]
impl ShellProcessAdapter for AcpTerminalRuntime {
    async fn start(
        &self,
        launch: ShellProcessLaunch,
        ctx: &ToolContext,
    ) -> Result<ShellProcessHandle, String> {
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
        let process = Arc::new(Process {
            connection: self.0.connection.clone(),
            session_id: self.0.session_id.clone(),
            terminal_id: response.terminal_id,
            invocation_id: ctx.invocation_id.clone(),
            state: Mutex::new(ProcessState {
                running: true,
                ..ProcessState::default()
            }),
            changed: self.0.changed.clone(),
        });
        self.0.entries.lock().unwrap().push(process.clone());
        if let (Some(tool_id), Some(_)) = (&ctx.tool_call_id, &ctx.invocation_id)
            && let Some(events) = ctx.extensions.get::<SessionEventEmitter>()
        {
            events.emit(SessionEvent::Tool(ToolEvent::TerminalAttached {
                id: tool_id.clone(),
                terminal_id: process.terminal_id.to_string(),
            }));
        }
        Ok(process)
    }
}

#[async_trait]
impl ShellProcess for Process {
    async fn wait(&self) -> Result<Option<i32>, String> {
        let _operation = self.operation()?;
        let response = self
            .connection
            .send_request(WaitForTerminalExitRequest::new(
                self.session_id.clone(),
                self.terminal_id.clone(),
            ))
            .block_task()
            .await;
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                let _ = self.kill_terminal().await;
                return Err(format!("ACP terminal/wait_for_exit failed: {error}"));
            }
        };
        self.state.lock().unwrap().running = false;
        Ok(response
            .exit_status
            .exit_code
            .and_then(|code| i32::try_from(code).ok()))
    }

    async fn output(&self) -> Result<ShellProcessOutput, String> {
        let _operation = self.operation()?;
        let response = self
            .connection
            .send_request(TerminalOutputRequest::new(
                self.session_id.clone(),
                self.terminal_id.clone(),
            ))
            .block_task()
            .await
            .map_err(|error| format!("ACP terminal/output failed: {error}"))?;
        let mut state = self.state.lock().unwrap();
        if response.exit_status.is_some() {
            state.running = false;
        }
        let output = if response.output == state.output {
            String::new()
        } else if !response.truncated && response.output.starts_with(&state.output) {
            response.output[state.output.len()..].to_string()
        } else if response.truncated {
            format!("...[terminal output truncated]...\n{}", response.output)
        } else {
            response.output.clone()
        };
        state.output = response.output;
        Ok(ShellProcessOutput {
            output,
            truncated: response.truncated,
        })
    }

    async fn kill(&self) -> Result<(), String> {
        let _operation = self.operation()?;
        self.kill_terminal().await
    }

    fn retire(&self) {
        self.state.lock().unwrap().retired = true;
        self.changed.notify_one();
    }
}
