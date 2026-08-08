//! Async command execution primitives.
//!
//! Stateless — no persistent cwd or env. Each call is independent.
//! Shell state persistence (for coding agents) is a higher-level concern.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt};
use tokio_util::sync::CancellationToken;

use crate::ToolRuntimeState;
use crate::runtime_state::ActiveShellProcess;
use crate::tool_primitives::process_control;
use crate::tool_primitives::shell::{DetectedShell, default_shell};

const OUTPUT_DRAIN_GRACE: Duration = Duration::from_millis(100);
/// Maximum retained bytes for each final output stream. Pipes continue to be drained after this.
pub const RETAINED_STREAM_BYTES: usize = 2 * 1024 * 1024;
const READ_CHUNK_BYTES: usize = 8 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputStream {
    Stdout,
    Stderr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputChunk {
    pub stream: OutputStream,
    pub bytes: Vec<u8>,
}
enum OutputSinkMessage {
    Chunk(OutputChunk),
    Flush(tokio::sync::oneshot::Sender<()>),
}

/// Bounded observer for live process output. Slow consumers drop updates without blocking pipe
/// draining; [`Self::flush`] gives queued callbacks a short best-effort grace period before the
/// authoritative final result is returned.
#[derive(Clone)]
pub struct OutputSink(tokio::sync::mpsc::Sender<OutputSinkMessage>);

impl OutputSink {
    pub fn new(callback: impl Fn(OutputChunk) + Send + Sync + 'static) -> Self {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(64);
        std::thread::spawn(move || {
            while let Some(message) = receiver.blocking_recv() {
                match message {
                    OutputSinkMessage::Chunk(chunk) => callback(chunk),
                    OutputSinkMessage::Flush(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
        Self(sender)
    }

    fn send(&self, chunk: OutputChunk) {
        let _ = self.0.try_send(OutputSinkMessage::Chunk(chunk));
    }

    async fn flush(&self) {
        const FLUSH_GRACE: Duration = Duration::from_millis(100);
        let (done, received) = tokio::sync::oneshot::channel();
        if tokio::time::timeout(FLUSH_GRACE, self.0.send(OutputSinkMessage::Flush(done)))
            .await
            .is_ok_and(|result| result.is_ok())
        {
            let _ = tokio::time::timeout(FLUSH_GRACE, received).await;
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExecOutput {
    pub stdout: String,
    pub stderr: String,
    pub stdout_omitted_bytes: usize,
    pub stderr_omitted_bytes: usize,
    pub exit_code: i32,
    pub timed_out: bool,
}

#[derive(Clone)]
pub struct ActiveProcessRegistration {
    pub runtime: ToolRuntimeState,
    pub command: String,
    pub cwd: PathBuf,
}

#[derive(Clone)]
pub struct ExecOptions {
    pub cwd: Option<PathBuf>,
    pub env: HashMap<String, String>,
    pub env_remove: Vec<String>,
    pub timeout: Option<Duration>,
    pub shell: DetectedShell,
    pub cancel_token: CancellationToken,
    pub active_process: Option<ActiveProcessRegistration>,
    pub output_sink: Option<OutputSink>,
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
            output_sink: None,
        }
    }
}
#[derive(Default)]
struct CollectedOutput {
    bytes: Vec<u8>,
    omitted_bytes: usize,
}

#[derive(Default)]
struct LiveTextDecoder {
    pending_utf8: Vec<u8>,
    pending_cr: bool,
}

impl LiveTextDecoder {
    fn push(&mut self, bytes: &[u8], eof: bool) -> Vec<u8> {
        self.pending_utf8.extend_from_slice(bytes);
        let mut decoded = String::new();
        loop {
            match std::str::from_utf8(&self.pending_utf8) {
                Ok(text) => {
                    decoded.push_str(text);
                    self.pending_utf8.clear();
                    break;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    decoded
                        .push_str(std::str::from_utf8(&self.pending_utf8[..valid]).unwrap_or(""));
                    if let Some(error_len) = error.error_len() {
                        decoded.push('\u{fffd}');
                        self.pending_utf8.drain(..valid + error_len);
                    } else {
                        if eof {
                            decoded.push_str(&String::from_utf8_lossy(&self.pending_utf8[valid..]));
                            self.pending_utf8.clear();
                        } else if valid > 0 {
                            self.pending_utf8.drain(..valid);
                        }
                        break;
                    }
                }
            }
        }

        let mut normalized = String::with_capacity(decoded.len());
        for character in decoded.chars() {
            if self.pending_cr {
                normalized.push('\n');
                self.pending_cr = false;
                if character == '\n' {
                    continue;
                }
            }
            if character == '\r' {
                self.pending_cr = true;
            } else {
                normalized.push(character);
            }
        }
        if eof && self.pending_cr {
            normalized.push('\n');
            self.pending_cr = false;
        }
        normalized.into_bytes()
    }
}

pub async fn exec(command: &str, opts: ExecOptions) -> Result<ExecOutput, std::io::Error> {
    let mut cmd = command_for_shell(command, &opts);
    let mut child = cmd.spawn()?;
    let pid = register_active_process(&opts, child.id());
    let stdout_task = spawn_output_reader(
        child.stdout.take(),
        OutputStream::Stdout,
        opts.output_sink.clone(),
    );
    let stderr_task = spawn_output_reader(
        child.stderr.take(),
        OutputStream::Stderr,
        opts.output_sink.clone(),
    );
    let timeout = opts.timeout.unwrap_or(Duration::from_secs(120));
    let cancel_token = opts.cancel_token.clone();

    let mut timed_out = false;
    let mut cancelled = false;
    let status_result = tokio::select! {
        result = child.wait() => result,
        () = tokio::time::sleep(timeout) => {
            timed_out = true;
            terminate_child(&mut child, pid).await;
            child.wait().await
        }
        () = cancel_token.cancelled() => {
            cancelled = true;
            terminate_child(&mut child, pid).await;
            child.wait().await
        }
    };
    unregister_active_process(&opts, pid);

    let (stdout, stderr, output_stalled) =
        collect_output_tasks(stdout_task, stderr_task, pid).await;

    if let Some(sink) = &opts.output_sink {
        sink.flush().await;
    }
    let mut stderr_text = String::from_utf8_lossy(&stderr.bytes).to_string();
    if timed_out && stderr_text.is_empty() {
        stderr_text = format!("Command timed out after {}s", timeout.as_secs());
    } else if output_stalled && stderr_text.is_empty() {
        stderr_text = "Command output stream stayed open after shell exit; terminated lingering child processes".to_string();
    } else if cancelled && stderr_text.is_empty() {
        stderr_text = "Command cancelled".to_string();
    }

    let status = status_result?;
    Ok(ExecOutput {
        stdout: String::from_utf8_lossy(&stdout.bytes).to_string(),
        stderr: stderr_text,
        stdout_omitted_bytes: stdout.omitted_bytes,
        stderr_omitted_bytes: stderr.omitted_bytes,
        exit_code: status.code().unwrap_or(-1),
        timed_out,
    })
}

async fn terminate_child(child: &mut tokio::process::Child, pid: Option<u32>) {
    if let Some(pid) = pid {
        process_control::terminate_process_tree(pid).await;
    } else {
        let _ = child.kill().await;
    }
}

fn spawn_output_reader<R>(
    reader: Option<R>,
    stream: OutputStream,
    sink: Option<OutputSink>,
) -> tokio::task::JoinHandle<CollectedOutput>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut collected = CollectedOutput::default();
        let Some(mut reader) = reader else {
            return collected;
        };
        let mut chunk = [0_u8; READ_CHUNK_BYTES];

        let mut decoder = LiveTextDecoder::default();
        while let Ok(read) = reader.read(&mut chunk).await {
            if read == 0 {
                break;
            }
            if let Some(sink) = &sink {
                let bytes = decoder.push(&chunk[..read], false);
                if !bytes.is_empty() {
                    sink.send(OutputChunk { stream, bytes });
                }
            }
            let available = RETAINED_STREAM_BYTES.saturating_sub(collected.bytes.len());
            let retained = read.min(available);
            collected.bytes.extend_from_slice(&chunk[..retained]);
            collected.omitted_bytes += read - retained;
        }
        if let Some(sink) = &sink {
            let bytes = decoder.push(&[], true);
            if !bytes.is_empty() {
                sink.send(OutputChunk { stream, bytes });
            }
        }

        collected
    })
}

async fn collect_output_tasks(
    stdout_task: tokio::task::JoinHandle<CollectedOutput>,
    stderr_task: tokio::task::JoinHandle<CollectedOutput>,
    pid: Option<u32>,
) -> (CollectedOutput, CollectedOutput, bool) {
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

    #[test]
    fn live_decoder_preserves_split_utf8_and_normalizes_progress_returns() {
        let mut decoder = LiveTextDecoder::default();
        let snowman = "☃".as_bytes();
        assert!(decoder.push(&snowman[..2], false).is_empty());
        assert_eq!(
            String::from_utf8(decoder.push(&snowman[2..], false)).unwrap(),
            "☃"
        );
        assert_eq!(
            String::from_utf8(decoder.push(b"one\rtwo\r", false)).unwrap(),
            "one\ntwo"
        );
        assert_eq!(
            String::from_utf8(decoder.push(b"\nthree", true)).unwrap(),
            "\nthree"
        );
    }

    #[tokio::test]
    async fn output_sink_flushes_observed_chunks_before_exec_returns() {
        let observed = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
        let sink_observed = std::sync::Arc::clone(&observed);
        let output = exec(
            "printf streamed",
            ExecOptions {
                shell: sh_shell(),
                output_sink: Some(OutputSink::new(move |chunk| {
                    sink_observed.lock().extend(chunk.bytes);
                })),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(output.stdout, "streamed");
        assert_eq!(&*observed.lock(), b"streamed");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn blocking_output_callback_cannot_stall_exec() {
        let started = std::time::Instant::now();
        let output = exec(
            "printf streamed",
            ExecOptions {
                shell: sh_shell(),
                output_sink: Some(OutputSink::new(|_| {
                    std::thread::sleep(Duration::from_millis(500));
                })),
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(output.stdout, "streamed");
        assert!(started.elapsed() < Duration::from_millis(400));
    }
}
