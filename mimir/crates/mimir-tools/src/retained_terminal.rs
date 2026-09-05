//! Retained shell-session lifecycle and server-owned unread-output state.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::runtime_observation::{RuntimeObservation, RuntimeObservationKind};

use crate::runtime_state::{ToolRuntimeState, unix_time_millis};
use crate::tool_primitives::process_control;

const MAX_RETAINED_TERMINALS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetainedTerminalStatus {
    Running,
    Completed,
    Failed,
    Terminated,
}

impl RetainedTerminalStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Terminated => "terminated",
        }
    }

    #[must_use]
    #[expect(
        clippy::should_implement_trait,
        reason = "this existing parsing API returns Option for unrecognized wire values; preserve its public contract"
    )]
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "running" => Some(Self::Running),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "terminated" => Some(Self::Terminated),
            _ => None,
        }
    }
}

/// Shell-state changes observed when a retained command completes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RetainedShellState {
    pub new_cwd: Option<String>,
    pub env_changed_keys: Vec<String>,
    pub env_removed: Vec<String>,
}

/// Retained shell process and server-owned unread-output position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RetainedTerminal {
    pub session_id: u32,
    pub started_at_ms: u64,
    pub pid: Option<u32>,
    pub cwd: String,
    pub command: String,
    pub log_path: PathBuf,
    pub read_offset: u64,
    pub status: RetainedTerminalStatus,
    pub exit_code: Option<i32>,
    pub duration_ms: Option<u64>,
    pub shell_state: RetainedShellState,
    pub termination_reason: Option<String>,
    pub timeout: RetainedTerminalTimeout,
}

/// Lifetime policy retained with one shell process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RetainedTerminalTimeout {
    pub requested_seconds: u64,
    pub granted_ms: u64,
    pub deadline_limited: bool,
}

impl RetainedTerminalTimeout {
    #[must_use]
    pub fn granted_duration(self) -> std::time::Duration {
        std::time::Duration::from_millis(self.granted_ms)
    }
}

/// Prompt-facing retained-terminal state without runtime-private paths or offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetainedTerminalSnapshot {
    pub session_id: u32,
    pub cwd: String,
    pub command: String,
    pub status: RetainedTerminalStatus,
    pub exit_code: Option<i32>,
    pub duration_ms: u64,
    pub termination_reason: Option<String>,
    pub has_unread_output: bool,
}

struct RetainedTerminalEntry {
    terminal: RetainedTerminal,
    output_changed: Arc<tokio::sync::Notify>,
    drain_lock: Arc<tokio::sync::Mutex<()>>,
}

#[derive(Default)]
struct RetainedTerminalRegistry {
    entries: Vec<RetainedTerminalEntry>,
    reserved_ids: HashSet<u32>,
}

#[derive(Default)]
pub(crate) struct RetainedTerminalStore {
    registry: parking_lot::Mutex<RetainedTerminalRegistry>,
}

impl ToolRuntimeState {
    /// Reserves a short process session ID that is unique among retained entries.
    pub(crate) fn allocate_terminal_session_id(&self) -> Option<u32> {
        use rand::Rng as _;

        let mut registry = self.retained_terminals.registry.lock();
        while registry.entries.len() + registry.reserved_ids.len() >= MAX_RETAINED_TERMINALS {
            let index = registry
                .entries
                .iter()
                .position(|entry| entry.terminal.status != RetainedTerminalStatus::Running)?;
            let removed = registry.entries.remove(index).terminal;
            let _ = std::fs::remove_file(removed.log_path);
        }
        loop {
            let candidate = rand::rng().random_range(1_000..100_000);
            let in_use = registry
                .entries
                .iter()
                .any(|entry| entry.terminal.session_id == candidate);
            if !in_use && registry.reserved_ids.insert(candidate) {
                return Some(candidate);
            }
        }
    }

    /// Releases an ID reserved for a command that failed before registration.
    pub(crate) fn release_terminal_session_id(&self, session_id: u32) {
        self.retained_terminals
            .registry
            .lock()
            .reserved_ids
            .remove(&session_id);
    }

    /// Tracks a retained shell process using a previously reserved session ID.
    pub(crate) fn track_retained_terminal(&self, terminal: RetainedTerminal) -> bool {
        let mut registry = self.retained_terminals.registry.lock();
        if !registry.reserved_ids.remove(&terminal.session_id)
            || registry
                .entries
                .iter()
                .any(|entry| entry.terminal.session_id == terminal.session_id)
        {
            return false;
        }
        registry.entries.push(RetainedTerminalEntry {
            terminal,
            output_changed: Arc::new(tokio::sync::Notify::new()),
            drain_lock: Arc::new(tokio::sync::Mutex::new(())),
        });
        true
    }

    /// Returns the per-session signal used by output-aware long polls.
    pub(crate) fn terminal_output_signal(
        &self,
        session_id: u32,
    ) -> Option<Arc<tokio::sync::Notify>> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.session_id == session_id)
            .map(|entry| Arc::clone(&entry.output_changed))
    }

    /// Returns the per-session lock that serializes unread-output drains.
    pub(crate) fn terminal_drain_lock(
        &self,
        session_id: u32,
    ) -> Option<Arc<tokio::sync::Mutex<()>>> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.session_id == session_id)
            .map(|entry| Arc::clone(&entry.drain_lock))
    }

    /// Wakes an inspection waiting for output or a state transition.
    pub(crate) fn notify_terminal_output(&self, session_id: u32) {
        if let Some(signal) = self.terminal_output_signal(session_id) {
            signal.notify_one();
        }
    }

    /// Records the shell-state changes produced by a completed process.
    pub(crate) fn update_retained_terminal_shell_state(
        &self,
        session_id: u32,
        shell_state: RetainedShellState,
    ) {
        let mut registry = self.retained_terminals.registry.lock();
        let Some(entry) = registry
            .entries
            .iter_mut()
            .find(|entry| entry.terminal.session_id == session_id)
        else {
            return;
        };
        entry.terminal.shell_state = shell_state;
    }

    /// Records a retained process terminal state while preserving it for inspection.
    pub(crate) fn finish_retained_terminal(
        &self,
        session_id: u32,
        status: RetainedTerminalStatus,
        exit_code: Option<i32>,
        duration_ms: u64,
        reason: &str,
    ) {
        let (signal, command) = {
            let mut registry = self.retained_terminals.registry.lock();
            let Some(entry) = registry
                .entries
                .iter_mut()
                .find(|entry| entry.terminal.session_id == session_id)
            else {
                return;
            };
            entry.terminal.status = status;
            entry.terminal.exit_code = exit_code;
            entry.terminal.duration_ms = Some(duration_ms);
            entry.terminal.termination_reason = Some(reason.to_string());
            (
                Arc::clone(&entry.output_changed),
                entry.terminal.command.clone(),
            )
        };
        signal.notify_one();

        self.record_runtime_observation(
            RuntimeObservation::new(
                RuntimeObservationKind::Shell,
                "shell",
                format!("shell {}: {command}", status.as_str()),
            )
            .with_error(status != RetainedTerminalStatus::Completed || exit_code != Some(0))
            .with_duration_millis(duration_ms)
            .with_shell_session_id(session_id),
        );
    }

    /// Returns the next unread output range without advancing it.
    pub(crate) fn terminal_output_window(
        &self,
        session_id: u32,
        log_len: u64,
        max_bytes: u64,
    ) -> Option<(RetainedTerminal, u64, u64)> {
        let registry = self.retained_terminals.registry.lock();
        let terminal = &registry
            .entries
            .iter()
            .find(|entry| entry.terminal.session_id == session_id)?
            .terminal;
        let start = terminal.read_offset.min(log_len);
        let len = log_len.saturating_sub(start).min(max_bytes);
        Some((terminal.clone(), start, len))
    }

    /// Advances the unread position exactly once after a successful drain.
    pub(crate) fn advance_terminal_output(
        &self,
        session_id: u32,
        expected_start: u64,
        consumed: u64,
    ) -> bool {
        let mut registry = self.retained_terminals.registry.lock();
        let Some(entry) = registry
            .entries
            .iter_mut()
            .find(|entry| entry.terminal.session_id == session_id)
        else {
            return false;
        };
        if entry.terminal.read_offset != expected_start {
            return false;
        }
        entry.terminal.read_offset = expected_start.saturating_add(consumed);
        true
    }

    /// Removes one terminal record and its retained log.
    pub(crate) fn remove_retained_terminal(&self, session_id: u32) -> Option<RetainedTerminal> {
        let terminal = {
            let mut registry = self.retained_terminals.registry.lock();
            let index = registry
                .entries
                .iter()
                .position(|entry| entry.terminal.session_id == session_id)?;
            registry.entries.remove(index).terminal
        };
        let _ = std::fs::remove_file(&terminal.log_path);
        Some(terminal)
    }

    /// Terminates retained shell processes during explicit session cleanup.
    pub async fn terminate_shell_processes(&self, extensions: &crate::Extensions) {
        let running = self
            .retained_terminals()
            .into_iter()
            .filter(|terminal| terminal.status == RetainedTerminalStatus::Running)
            .collect::<Vec<_>>();
        let adapter = extensions
            .get::<crate::ShellProcessAdapterHandle>()
            .map(|adapter| std::sync::Arc::clone(adapter.as_ref()));
        let mut terminations = tokio::task::JoinSet::new();
        for terminal in &running {
            let adapter = adapter.clone();
            let pid = terminal.pid;
            let session_id = terminal.session_id;
            terminations.spawn(async move {
                if let Some(pid) = pid {
                    process_control::terminate_process_tree(pid).await;
                } else if let Some(adapter) = adapter {
                    let _ = adapter.kill(session_id).await;
                }
            });
        }
        while terminations.join_next().await.is_some() {}
        for terminal in running {
            self.finish_retained_terminal(
                terminal.session_id,
                RetainedTerminalStatus::Terminated,
                None,
                unix_time_millis().saturating_sub(terminal.started_at_ms),
                "session_terminated",
            );
        }
    }

    /// Returns retained shell sessions started by this runtime.
    #[must_use]
    pub(crate) fn retained_terminals(&self) -> Vec<RetainedTerminal> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .map(|entry| entry.terminal.clone())
            .collect()
    }

    /// Returns bounded prompt-facing terminal snapshots, prioritizing live sessions.
    #[must_use]
    pub fn retained_terminal_snapshots(&self, limit: usize) -> Vec<RetainedTerminalSnapshot> {
        let now = unix_time_millis();
        let registry = self.retained_terminals.registry.lock();
        registry
            .entries
            .iter()
            .rev()
            .filter(|entry| entry.terminal.status == RetainedTerminalStatus::Running)
            .chain(
                registry
                    .entries
                    .iter()
                    .rev()
                    .filter(|entry| entry.terminal.status != RetainedTerminalStatus::Running),
            )
            .take(limit)
            .map(|entry| {
                let terminal = &entry.terminal;
                let log_len = std::fs::metadata(&terminal.log_path)
                    .map(|metadata| metadata.len())
                    .unwrap_or(0);
                RetainedTerminalSnapshot {
                    session_id: terminal.session_id,
                    cwd: terminal.cwd.clone(),
                    command: terminal.command.clone(),
                    status: terminal.status,
                    exit_code: terminal.exit_code,
                    duration_ms: terminal
                        .duration_ms
                        .unwrap_or_else(|| now.saturating_sub(terminal.started_at_ms)),
                    termination_reason: terminal.termination_reason.clone(),
                    has_unread_output: log_len > terminal.read_offset,
                }
            })
            .collect()
    }

    /// Returns one retained shell session by its numeric identifier.
    #[must_use]
    pub(crate) fn retained_terminal(&self, session_id: u32) -> Option<RetainedTerminal> {
        self.retained_terminals
            .registry
            .lock()
            .entries
            .iter()
            .find(|entry| entry.terminal.session_id == session_id)
            .map(|entry| entry.terminal.clone())
    }

    pub(crate) fn clear_retained_terminals(&self) {
        let mut registry = self.retained_terminals.registry.lock();
        for entry in &registry.entries {
            let terminal = &entry.terminal;
            if terminal.status == RetainedTerminalStatus::Running
                && let Some(pid) = terminal.pid
            {
                process_control::terminate_process_tree_blocking(pid);
            }
            let _ = std::fs::remove_file(&terminal.log_path);
        }
        registry.entries.clear();
        registry.reserved_ids.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_ids_are_reserved_until_capacity_or_release() {
        let state = ToolRuntimeState::new();
        let ids = (0..MAX_RETAINED_TERMINALS)
            .map(|_| state.allocate_terminal_session_id().expect("reserved ID"))
            .collect::<HashSet<_>>();
        assert_eq!(ids.len(), MAX_RETAINED_TERMINALS);
        assert!(ids.iter().all(|id| (1_000..100_000).contains(id)));
        assert!(state.allocate_terminal_session_id().is_none());

        let released = *ids.iter().next().unwrap();
        state.release_terminal_session_id(released);
        assert!(state.allocate_terminal_session_id().is_some());
    }

    #[test]
    fn terminal_snapshots_prioritize_live_sessions() {
        let state = ToolRuntimeState::new();
        let tempdir = tempfile::tempdir().expect("terminal logs");
        for index in 0..6 {
            let session_id = state.allocate_terminal_session_id().expect("terminal ID");
            let log_path = tempdir.path().join(format!("completed-{index}.log"));
            std::fs::write(&log_path, []).expect("completed log");
            assert!(state.track_retained_terminal(RetainedTerminal {
                session_id,
                started_at_ms: index,
                pid: None,
                cwd: "/repo".to_string(),
                command: format!("completed {index}"),
                log_path,
                read_offset: 0,
                status: RetainedTerminalStatus::Completed,
                exit_code: Some(0),
                duration_ms: Some(1),
                shell_state: RetainedShellState::default(),
                termination_reason: Some("completed".to_string()),
                timeout: RetainedTerminalTimeout {
                    requested_seconds: 120,
                    granted_ms: 120_000,
                    deadline_limited: false,
                },
            }));
        }
        let live_id = state
            .allocate_terminal_session_id()
            .expect("live terminal ID");
        let live_log = tempdir.path().join("live.log");
        std::fs::write(&live_log, b"pending").expect("live log");
        assert!(state.track_retained_terminal(RetainedTerminal {
            session_id: live_id,
            started_at_ms: 99,
            pid: None,
            cwd: "/repo".to_string(),
            command: "cargo test --workspace".to_string(),
            log_path: live_log,
            read_offset: 0,
            status: RetainedTerminalStatus::Running,
            exit_code: None,
            duration_ms: None,
            shell_state: RetainedShellState::default(),
            termination_reason: None,
            timeout: RetainedTerminalTimeout {
                requested_seconds: 120,
                granted_ms: 120_000,
                deadline_limited: false,
            },
        }));

        let snapshots = state.retained_terminal_snapshots(4);
        assert_eq!(snapshots.len(), 4);
        assert_eq!(snapshots[0].session_id, live_id);
        assert_eq!(snapshots[0].status, RetainedTerminalStatus::Running);

        state.finish_retained_terminal(
            live_id,
            RetainedTerminalStatus::Completed,
            Some(0),
            1,
            "completed",
        );
    }
}
