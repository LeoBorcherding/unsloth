//! Async command execution primitives.
//!
//! Stateless — no persistent cwd or env. Each call is independent.
//! Shell state persistence (for coding agents) is a higher-level concern.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::ToolRuntimeState;
use crate::runtime_state::ActiveShellProcess;
use crate::tool_primitives::process_control;
use crate::tool_primitives::shell::{DetectedShell, default_shell};

// Shells can exit while grandchildren keep stdout/stderr pipes open. Keep this short so
// foreground commands return promptly, then terminate the process tree and abort stuck readers.
const OUTPUT_DRAIN_GRACE: Duration = Duration::from_millis(100);

/// Result of executing a command.
#[derive(Debug, Clone)]
pub struct ExecOutput {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub timed_out: bool,
}

/// Registration data for shell-runtime-owned cancellation cleanup.
#[derive(Clone)]
pub struct ActiveProcessRegistration {
    pub runtime: ToolRuntimeState,
    pub command: String,
    pub cwd: PathBuf,
}

/// Options for command execution.
#[derive(Clone)]
pub struct ExecOptions {
    pub cwd: Option<PathBuf>,
    pub env: HashMap<String, String>,
    pub env_remove: Vec<String>,
    pub timeout: Option<Duration>,
    pub shell: DetectedShell,
    pub cancel_token: CancellationToken,
    pub active_process: Option<ActiveProcessRegistration>,
}

impl Default for ExecOptions {
    fn default() -> Self {
        Self {
            cwd: None,
            env: HashMap::new(),
            env_remove: Vec::new(),
            timeout: Some(Duration::from_secs(120)),
            shell: default_shell(),
            cancel_token: CancellationToken::new(),
            active_process: None,
        }
    }
}

/// A line of output from a streaming command.
#[derive(Debug, Clone)]
pub enum OutputLine {
    Stdout(String),
    Stderr(String),
}

/// Execute a command through a shell. Returns when the command completes or times out.
pub async fn exec(command: &str, opts: ExecOptions) -> Result<ExecOutput, std::io::Error> {
    let mut cmd = command_for_shell(command, &opts);
    let mut child = cmd.spawn()?;
    let pid = register_active_process(&opts, child.id());

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let timeout = opts.timeout.unwrap_or(Duration::from_secs(120));
    let cancel_token = opts.cancel_token.clone();

    let stdout_task = tokio::spawn(async move {
        let mut collected = Vec::new();
        if let Some(mut stdout) = stdout {
            let _ = stdout.read_to_end(&mut collected).await;
        }
        collected
    });
    let stderr_task = tokio::spawn(async move {
        let mut collected = Vec::new();
        if let Some(mut stderr) = stderr {
            let _ = stderr.read_to_end(&mut collected).await;
        }
        collected
    });

    let mut timed_out = false;
    let mut cancelled = false;
    let status_result = tokio::select! {
        result = child.wait() => result,
        () = tokio::time::sleep(timeout) => {
            timed_out = true;
            if let Some(pid) = pid {
                process_control::terminate_process_tree(pid).await;
            } else {
                let _ = child.kill().await;
            }
            child.wait().await
        }
        () = cancel_token.cancelled() => {
            cancelled = true;
            if let Some(pid) = pid {
                process_control::terminate_process_tree(pid).await;
            } else {
                let _ = child.kill().await;
            }
            child.wait().await
        }
    };
    unregister_active_process(&opts, pid);

    let (stdout, stderr, output_stalled) =
        collect_output_tasks(stdout_task, stderr_task, pid).await;
    let mut stderr = String::from_utf8_lossy(&stderr).to_string();
    if timed_out && stderr.is_empty() {
        stderr = format!("Command timed out after {}s", timeout.as_secs());
    } else if output_stalled && stderr.is_empty() {
        stderr = "Command output stream stayed open after shell exit; terminated lingering child processes".to_string();
    } else if cancelled && stderr.is_empty() {
        stderr = "Command cancelled".to_string();
    }

    let status = status_result?;
    Ok(ExecOutput {
        stdout: String::from_utf8_lossy(&stdout).to_string(),
        stderr,
        exit_code: status.code().unwrap_or(-1),
        timed_out,
    })
}

/// Execute a command and stream output lines through a channel.
///
/// Returns a receiver for output lines and a join handle that resolves
/// to the final `ExecOutput` when the command completes.
pub fn exec_streaming(
    command: &str,
    opts: ExecOptions,
) -> Result<
    (
        mpsc::Receiver<OutputLine>,
        tokio::task::JoinHandle<ExecOutput>,
    ),
    std::io::Error,
> {
    let mut cmd = command_for_shell(command, &opts);
    let mut child = cmd.spawn()?;
    let pid = register_active_process(&opts, child.id());
    let (tx, rx) = mpsc::channel(256);

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let timeout = opts.timeout.unwrap_or(Duration::from_secs(120));
    let cancel_token = opts.cancel_token.clone();

    let handle = tokio::spawn(async move {
        let tx_out = tx.clone();
        let stdout_task = tokio::spawn(async move {
            let mut collected = String::new();
            if let Some(stdout) = stdout {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    collected.push_str(&line);
                    collected.push('\n');
                    let _ = tx_out.send(OutputLine::Stdout(line)).await;
                }
            }
            collected
        });

        let tx_err = tx;
        let stderr_task = tokio::spawn(async move {
            let mut collected = String::new();
            if let Some(stderr) = stderr {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    collected.push_str(&line);
                    collected.push('\n');
                    let _ = tx_err.send(OutputLine::Stderr(line)).await;
                }
            }
            collected
        });

        let mut timed_out = false;
        let mut cancelled = false;
        let status = tokio::select! {
            result = child.wait() => result,
            () = tokio::time::sleep(timeout) => {
                timed_out = true;
                if let Some(pid) = pid {
                    process_control::terminate_process_tree(pid).await;
                } else {
                    let _ = child.kill().await;
                }
                child.wait().await
            }
            () = cancel_token.cancelled() => {
                cancelled = true;
                if let Some(pid) = pid {
                    process_control::terminate_process_tree(pid).await;
                } else {
                    let _ = child.kill().await;
                }
                child.wait().await
            }
        };

        unregister_active_process(&opts, pid);
        let (full_stdout, mut full_stderr, output_stalled) =
            collect_output_tasks(stdout_task, stderr_task, pid).await;

        match status {
            Ok(status) => {
                if output_stalled && full_stderr.is_empty() {
                    full_stderr = "Command output stream stayed open after shell exit; terminated lingering child processes".to_string();
                }
                ExecOutput {
                    stdout: full_stdout,
                    stderr: if cancelled && full_stderr.is_empty() {
                        "Command cancelled".to_string()
                    } else {
                        full_stderr
                    },
                    exit_code: status.code().unwrap_or(-1),
                    timed_out,
                }
            }
            _ => ExecOutput {
                stdout: full_stdout,
                stderr: full_stderr,
                exit_code: -1,
                timed_out: true,
            },
        }
    });

    Ok((rx, handle))
}
async fn collect_output_tasks<T: Default>(
    stdout_task: tokio::task::JoinHandle<T>,
    stderr_task: tokio::task::JoinHandle<T>,
    pid: Option<u32>,
) -> (T, T, bool) {
    let mut output_stalled = false;
    if !stdout_task.is_finished() || !stderr_task.is_finished() {
        tokio::time::sleep(OUTPUT_DRAIN_GRACE).await;
    }
    if !stdout_task.is_finished() || !stderr_task.is_finished() {
        output_stalled = true;
        if let Some(pid) = pid {
            process_control::terminate_process_tree(pid).await;
        }
        tokio::time::sleep(OUTPUT_DRAIN_GRACE).await;
    }
    if !stdout_task.is_finished() {
        stdout_task.abort();
    }
    if !stderr_task.is_finished() {
        stderr_task.abort();
    }
    (
        stdout_task.await.unwrap_or_default(),
        stderr_task.await.unwrap_or_default(),
        output_stalled,
    )
}

fn command_for_shell(command: &str, opts: &ExecOptions) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(&opts.shell.path);
    cmd.args(opts.shell.command_args(command))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());

    process_control::configure_shell_command(&mut cmd);

    if let Some(cwd) = &opts.cwd {
        cmd.current_dir(cwd);
    }

    for key in &opts.env_remove {
        cmd.env_remove(key);
    }
    for (key, value) in &opts.env {
        cmd.env(key, value);
    }

    cmd
}

fn register_active_process(opts: &ExecOptions, pid: Option<u32>) -> Option<u32> {
    let pid = pid?;
    if let Some(registration) = &opts.active_process {
        registration
            .runtime
            .track_active_shell_process(ActiveShellProcess {
                pid,
                cwd: registration.cwd.display().to_string(),
                command: registration.command.clone(),
            });
    }
    Some(pid)
}

fn unregister_active_process(opts: &ExecOptions, pid: Option<u32>) {
    let (Some(registration), Some(pid)) = (&opts.active_process, pid) else {
        return;
    };
    registration.runtime.untrack_active_shell_process(pid);
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_primitives::shell::{DetectedShell, ShellKind};

    fn sh_shell() -> DetectedShell {
        DetectedShell::new(ShellKind::Sh, "sh")
    }

    #[tokio::test]
    async fn test_exec_echo() {
        let out = exec(
            "echo hello",
            ExecOptions {
                shell: sh_shell(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout.trim(), "hello");
        assert!(!out.timed_out);
    }

    #[tokio::test]
    async fn test_exec_exit_code() {
        let out = exec(
            "exit 42",
            ExecOptions {
                shell: sh_shell(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(out.exit_code, 42);
    }

    #[tokio::test]
    async fn test_exec_with_cwd() {
        let out = exec(
            "pwd",
            ExecOptions {
                cwd: Some("/tmp".into()),
                shell: sh_shell(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(out.stdout.contains("tmp"));
    }

    #[tokio::test]
    async fn test_exec_with_env() {
        let mut env = HashMap::new();
        env.insert("MY_VAR".into(), "hello_world".into());
        let out = exec(
            "echo $MY_VAR",
            ExecOptions {
                env,
                shell: sh_shell(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(out.stdout.contains("hello_world"));
    }

    #[tokio::test]
    async fn test_exec_timeout() {
        let timeout = Duration::from_millis(100);
        let out = exec(
            "sleep 10",
            ExecOptions {
                timeout: Some(timeout),
                shell: sh_shell(),
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert!(out.timed_out);
        assert_eq!(out.stderr, "Command timed out after 0s");
    }

    #[tokio::test]
    async fn test_exec_cancel_diagnostic_is_distinct_from_timeout() {
        let cancel_token = CancellationToken::new();
        cancel_token.cancel();
        let out = exec(
            "sleep 10",
            ExecOptions {
                timeout: Some(Duration::from_secs(10)),
                shell: sh_shell(),
                cancel_token,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert!(!out.timed_out);
        assert_eq!(out.stderr, "Command cancelled");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn timeout_terminates_child_and_grandchild() {
        let dir = tempfile::tempdir().expect("tempdir");
        let child_pid_file = dir.path().join("child.pid");
        let grandchild_pid_file = dir.path().join("grandchild.pid");
        let command = r#"sh -c 'echo $$ > "$CHILD_PID_FILE"; sh -c "echo \$\$ > \"\$GRANDCHILD_PID_FILE\"; exec sleep 10" & wait' & wait"#;
        let out = exec(
            command,
            ExecOptions {
                env: HashMap::from([
                    (
                        "CHILD_PID_FILE".to_string(),
                        child_pid_file.display().to_string(),
                    ),
                    (
                        "GRANDCHILD_PID_FILE".to_string(),
                        grandchild_pid_file.display().to_string(),
                    ),
                ]),
                timeout: Some(Duration::from_secs(1)),
                shell: sh_shell(),
                ..Default::default()
            },
        )
        .await
        .expect("timed command should return output");

        assert!(out.timed_out);
        assert_eq!(out.stderr, "Command timed out after 1s");
        let child_pid = read_pid(&child_pid_file);
        let grandchild_pid = read_pid(&grandchild_pid_file);
        assert_ne!(child_pid, grandchild_pid);
        assert_process_stopped(child_pid).await;
        assert_process_stopped(grandchild_pid).await;
    }

    #[cfg(target_os = "linux")]
    fn read_pid(path: &std::path::Path) -> u32 {
        std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
            .trim()
            .parse()
            .unwrap_or_else(|error| panic!("parse PID from {}: {error}", path.display()))
    }

    #[cfg(target_os = "linux")]
    async fn assert_process_stopped(pid: u32) {
        tokio::time::timeout(Duration::from_secs(1), async move {
            while linux_process_is_running(pid) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("process {pid} survived process-tree termination"));
    }

    #[cfg(target_os = "linux")]
    fn linux_process_is_running(pid: u32) -> bool {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return false;
        };
        stat.rsplit_once(") ")
            .and_then(|(_, fields)| fields.chars().next())
            != Some('Z')
    }

    #[tokio::test]
    async fn exec_does_not_hang_when_background_child_inherits_output() {
        let out = tokio::time::timeout(
            Duration::from_secs(1),
            exec(
                "(sleep 5) & echo done",
                ExecOptions {
                    shell: sh_shell(),
                    ..Default::default()
                },
            ),
        )
        .await
        .expect("exec should not wait for background child pipes")
        .unwrap();

        assert_eq!(out.exit_code, 0);
        assert!(out.stdout.contains("done"));
        assert!(out.stderr.contains("output stream stayed open"));
    }

    #[tokio::test]
    async fn active_process_is_removed_after_completion() {
        let runtime = ToolRuntimeState::new();
        let cancel_token = CancellationToken::new();
        let command = "sleep 10";
        let cwd = std::env::temp_dir();
        let execution = tokio::spawn(exec(
            command,
            ExecOptions {
                shell: sh_shell(),
                cancel_token: cancel_token.clone(),
                active_process: Some(ActiveProcessRegistration {
                    runtime: runtime.clone(),
                    command: command.to_string(),
                    cwd: cwd.clone(),
                }),
                ..Default::default()
            },
        ));

        let tracked = tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let tracked = runtime.active_shell_processes_snapshot();
                if !tracked.is_empty() {
                    break tracked;
                }
                tokio::task::yield_now().await;
            }
        })
        .await;

        // Request and await cleanup before asserting so a failed assertion cannot detach
        // the spawned task and leave its process alive.
        cancel_token.cancel();
        let out = execution.await.expect("exec task").expect("exec output");

        let tracked = tracked.expect("foreground process should be registered");
        assert_eq!(tracked.len(), 1);
        assert_eq!(tracked[0].command, command);
        assert_eq!(tracked[0].cwd, cwd.display().to_string());
        assert_eq!(out.stderr, "Command cancelled");
        assert!(runtime.active_shell_processes_snapshot().is_empty());

        let out = exec(
            "echo done",
            ExecOptions {
                shell: sh_shell(),
                active_process: Some(ActiveProcessRegistration {
                    runtime: runtime.clone(),
                    command: "echo done".to_string(),
                    cwd: cwd.clone(),
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout.trim(), "done");
        assert!(runtime.active_shell_processes_snapshot().is_empty());
    }
}
