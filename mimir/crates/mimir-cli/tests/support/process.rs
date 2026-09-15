//! Shared real-process support for CLI integration tests.

#![allow(
    dead_code,
    reason = "each integration-test crate uses a different subset of this shared process driver"
)]

use std::{
    collections::VecDeque,
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child as StdChild, ChildStdin, Command, Output, Stdio},
    sync::{
        Arc, Condvar, Mutex,
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

use portable_pty::{Child as PtyChild, CommandBuilder, MasterPty, PtySize, native_pty_system};
use serde_json::{Value, json};

pub const PROCESS_DEADLINE: Duration = Duration::from_secs(180);

/// Isolated HOME, agent directory, and working project for a real Mimir process.
pub struct ProcessSandbox {
    root: tempfile::TempDir,
    project: PathBuf,
    agent: PathBuf,
    home: PathBuf,
    binary: PathBuf,
    live_auth: Option<PathBuf>,
}

impl ProcessSandbox {
    pub fn empty() -> Self {
        let root = tempfile::tempdir().expect("create process sandbox");
        let root_path = root.path().canonicalize().expect("canonicalize sandbox");
        let project = root_path.join("project");
        let agent = root_path.join("agent");
        fs::create_dir_all(&project).expect("create sandbox project");
        Self {
            home: root_path,
            binary: PathBuf::from(env!("CARGO_BIN_EXE_mimir")),
            live_auth: None,
            root,
            project,
            agent,
        }
    }

    pub fn offline(base_url: &str) -> Self {
        Self::with_model(
            base_url,
            "process-test",
            "offline",
            "high",
            "openai-chat-completions",
        )
    }

    pub fn with_model(
        base_url: &str,
        provider: &str,
        model: &str,
        effort: &str,
        api: &str,
    ) -> Self {
        let root = tempfile::tempdir().expect("create process sandbox");
        let root_path = root.path().canonicalize().expect("canonicalize sandbox");
        let project = root_path.join("project");
        let agent = root_path.join("agent");
        fs::create_dir_all(&project).expect("create sandbox project");
        fs::create_dir_all(&agent).expect("create isolated agent directory");
        fs::write(
            agent.join("settings.json"),
            json!({
                "defaultProvider": provider,
                "defaultModel": model,
                "classifier": null,
                "model": {"thinkingEffort": effort}
            })
            .to_string(),
        )
        .expect("write isolated settings");
        fs::write(
            agent.join("models.json"),
            json!({
                "providers": {provider: {
                    "name": "Recorded Process Provider", "baseUrl": base_url,
                    "api": api, "auth": "none",
                    "models": {model: {
                        "name": model, "limit": {"context": 128_000},
                        "input": ["text"], "reasoning": true
                    }}
                }}
            })
            .to_string(),
        )
        .expect("write isolated provider metadata");
        Self {
            home: root_path,
            binary: PathBuf::from(env!("CARGO_BIN_EXE_mimir")),
            live_auth: None,
            root,
            project,
            agent,
        }
    }

    /// Build a credential-free replay sandbox from the frozen source revision.
    pub fn replay_scenario(base_url: &str, provider: &str, model: &str, effort: &str) -> Self {
        let (root, project, agent) = scenario_base();
        write_scenario_settings(&agent, provider, model, effort);
        write_scenario_catalog(&agent, base_url, provider, model, "none");
        Self {
            home: root.path().to_path_buf(),
            binary: std::env::var_os("MIMIR_SCENARIO_BINARY")
                .map_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_mimir")), PathBuf::from),
            live_auth: None,
            root,
            project,
            agent,
        }
    }

    /// Reuse the generated scenario configuration; mount live credentials read-only,
    /// never copy them into the disposable home or failure evidence.
    pub fn recording_scenario(base_url: &str, provider: &str, model: &str, effort: &str) -> Self {
        let mut sandbox = Self::replay_scenario(base_url, provider, model, effort);
        write_scenario_catalog(&sandbox.agent, base_url, provider, model, "required");
        sandbox.live_auth = Some(required_env_path("MIMIR_RECORD_AUTH_FILE"));
        sandbox
    }

    fn launch(&self) -> (PathBuf, Vec<std::ffi::OsString>) {
        let Some(auth) = &self.live_auth else {
            return (self.binary.clone(), Vec::new());
        };
        let mut args = [
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--dev-bind",
            "/dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
        ]
        .map(std::ffi::OsString::from)
        .to_vec();
        args.extend([
            self.root.path().into(),
            self.root.path().into(),
            "--ro-bind".into(),
            auth.as_os_str().into(),
            self.agent.join("auth.json").into_os_string(),
            "--".into(),
            self.binary.as_os_str().into(),
        ]);
        (PathBuf::from("bwrap"), args)
    }

    pub fn root(&self) -> &Path {
        self.root.path()
    }

    pub fn project(&self) -> &Path {
        &self.project
    }

    pub fn agent_dir(&self) -> &Path {
        &self.agent
    }

    pub fn install_invalid_plugin(&self, id: &str) {
        fs::create_dir_all(self.agent.join("plugins").join(id))
            .expect("create invalid plugin package");
    }

    pub fn command(&self) -> Command {
        let (program, args) = self.launch();
        let mut command = Command::new(program);
        command.args(args);
        self.configure_command(&mut command);
        command
    }

    pub fn run(&self, args: &[&str], stdin: Option<&str>) -> Output {
        let mut command = self.command();
        command
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if stdin.is_some() {
            command.stdin(Stdio::piped());
        }
        let mut child = command.spawn().expect("launch Mimir process");
        if let Some(input) = stdin {
            child
                .stdin
                .take()
                .expect("piped stdin")
                .write_all(input.as_bytes())
                .expect("write process stdin");
        }
        child.wait_with_output().expect("wait for Mimir process")
    }

    fn configure_command(&self, command: &mut Command) {
        command
            .current_dir(&self.project)
            .env_clear()
            .env("HOME", &self.home)
            .env("MIMIR_CODING_AGENT_DIR", &self.agent)
            .env(
                "MIMIR_MODELS_PATH",
                self.agent.join("cache/models.dev.catalog.json"),
            )
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .env("MIMIR_HYPERLINKS", "0")
            .env("MIMIR_MOUSE_CAPTURE", "0")
            .env("NO_COLOR", "1")
            .env("TERM", "xterm-256color");
        copy_inherited_tool_environment(command);
    }

    fn pty_command(&self, args: &[&str]) -> CommandBuilder {
        let (program, prefix) = self.launch();
        let mut command = CommandBuilder::new(program);
        command.args(prefix);

        command.env_clear();
        command.args(args);
        command.cwd(&self.project);
        command.env("HOME", &self.home);
        command.env("MIMIR_CODING_AGENT_DIR", &self.agent);
        command.env(
            "MIMIR_MODELS_PATH",
            self.agent.join("cache/models.dev.catalog.json"),
        );
        command.env("MIMIR_DISABLE_MODELS_FETCH", "1");
        command.env("MIMIR_HYPERLINKS", "0");
        command.env("MIMIR_MOUSE_CAPTURE", "0");
        command.env("NO_COLOR", "1");
        command.env("TERM", "xterm-256color");
        for (name, value) in tool_environment() {
            command.env(name, value);
        }

        command
    }
}

fn copy_inherited_tool_environment(command: &mut Command) {
    command.envs(tool_environment());
}

fn tool_environment() -> Vec<(&'static str, std::ffi::OsString)> {
    ["PATH", "CARGO_HOME", "RUSTUP_HOME"]
        .into_iter()
        .filter_map(|name| {
            let value = std::env::var_os(name).or_else(|| {
                let directory = match name {
                    "CARGO_HOME" => ".cargo",
                    "RUSTUP_HOME" => ".rustup",
                    _ => return None,
                };
                std::env::var_os("HOME")
                    .map(|home| PathBuf::from(home).join(directory).into_os_string())
            })?;
            Some((name, value))
        })
        .collect()
}

const SCENARIO_REVISION: &str = "4b04d50b9609b4f1a7939643bc2c39722052e057";

fn scenario_base() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let root = tempfile::tempdir().expect("create scenario sandbox");
    let project = root.path().join("repository");
    let agent = root.path().join("agent");
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let cloned = Command::new("git")
        .args(["clone", "--quiet", "--shared", "--no-checkout"])
        .arg(source)
        .arg(&project)
        .status()
        .expect("clone frozen scenario repository");
    assert!(cloned.success(), "clone frozen scenario repository failed");
    let checked_out = Command::new("git")
        .args(["checkout", "--quiet", "--detach", SCENARIO_REVISION])
        .current_dir(&project)
        .status()
        .expect("check out frozen scenario revision");
    assert!(
        checked_out.success(),
        "approved baseline revision {SCENARIO_REVISION} is unavailable"
    );
    fs::create_dir_all(&agent).expect("create scenario agent directory");
    (root, project, agent)
}

fn required_env_path(name: &str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required for live recorded scenario capture"))
}

fn write_scenario_settings(agent: &Path, provider: &str, model: &str, effort: &str) {
    let target = json!({
        "provider": provider,
        "model": model,
        "thinkingEffort": effort,
    });
    fs::write(
        agent.join("settings.json"),
        serde_json::to_vec_pretty(&json!({
            "defaultProvider": provider,
            "defaultModel": model,
            "model": {"thinkingEffort": effort},
            "classifier": target.clone(),
            "summaryModel": target,
        }))
        .expect("serialize scenario settings"),
    )
    .expect("write scenario settings");
}

fn write_scenario_catalog(
    agent: &Path,
    base_url: &str,
    provider: &str,
    model: &str,
    auth: &str,
) {
    let context = if provider == "chatgpt" {
        272_000
    } else {
        372_000
    };
    fs::write(
        agent.join("models.json"),
        serde_json::to_vec_pretty(&json!({
            "providers": {provider: {
                "baseUrl": base_url,
                "name": provider,
                "api": if provider == "chatgpt" { "chatgpt-responses" } else { "openai-chat-completions" },
                "auth": auth,
                "credential": if provider == "chatgpt" { "oauth" } else { "api_key" },
                "models": {model: {
                    "name": model,
                    "limit": {"context": context},
                    "input": ["text"],
                    "toolCall": true,
                    "reasoning": true,
                    "reasoningOptions": [{"type": "effort", "values": ["low", "high", "max"]}]
                }}
            }}
        }))
        .expect("serialize scenario catalog"),
    )
    .expect("write scenario catalog");
}

/// Real ACP stdio process used by recorded scenarios.
pub struct AcpProcess {
    child: StdChild,
    stdin: Option<ChildStdin>,
    stdout: Receiver<String>,
    pending: VecDeque<Value>,
    stdout_task: Option<thread::JoinHandle<()>>,
}

impl AcpProcess {
    pub fn spawn(sandbox: &ProcessSandbox) -> Self {
        let mut command = sandbox.command();
        let mut child = command
            .arg("acp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("launch ACP process");
        let stdin = child.stdin.take().expect("ACP stdin");
        let stdout = child.stdout.take().expect("ACP stdout");
        let (send, receive) = mpsc::channel();
        let stdout_task = thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                send.send(line.expect("read ACP stdout")).ok();
            }
        });
        Self {
            child,
            stdin: Some(stdin),
            stdout: receive,
            pending: VecDeque::new(),
            stdout_task: Some(stdout_task),
        }
    }

    pub fn send(&mut self, id: u64, method: &str, params: Value) {
        self.send_value(json!({"jsonrpc":"2.0", "id":id, "method":method, "params":params}));
    }

    pub fn notify(&mut self, method: &str, params: Value) {
        self.send_value(json!({"jsonrpc":"2.0", "method":method, "params":params}));
    }

    pub fn send_value(&mut self, value: Value) {
        let stdin = self.stdin.as_mut().expect("ACP stdin open");
        writeln!(stdin, "{value}").expect("write ACP request");
        stdin.flush().expect("flush ACP request");
    }

    pub fn recv(&mut self) -> Value {
        self.pending.pop_front().unwrap_or_else(|| self.recv_wire())
    }

    fn recv_wire(&self) -> Value {
        let line = self
            .stdout
            .recv_timeout(PROCESS_DEADLINE)
            .unwrap_or_else(|error| panic!("ACP output deadline: {error}"));
        serde_json::from_str(&line)
            .unwrap_or_else(|error| panic!("invalid ACP output {line:?}: {error}"))
    }

    pub fn matching(&mut self, predicate: impl Fn(&Value) -> bool) -> Value {
        if let Some(index) = self.pending.iter().position(&predicate) {
            return self.pending.remove(index).expect("pending ACP message");
        }
        loop {
            // Pending frames were checked above; only fresh wire frames can
            // satisfy this wait. Recycling the queue would spin forever.
            let message = self.recv_wire();
            if predicate(&message) {
                return message;
            }
            self.pending.push_back(message);
        }
    }

    pub fn response(&mut self, id: u64) -> Value {
        self.matching(|message| message.get("id").and_then(Value::as_u64) == Some(id))
    }

    pub fn collect_response(&mut self, id: u64, session_id: &str) -> (Value, Vec<Value>) {
        let mut updates = Vec::new();
        loop {
            let message = self.recv();
            if message.get("id").and_then(Value::as_u64) == Some(id) {
                return (message, updates);
            }
            assert_eq!(
                message["method"], "session/update",
                "unexpected ACP frame: {message}"
            );
            assert_eq!(
                message["params"]["sessionId"], session_id,
                "wrong ACP session"
            );
            updates.push(message["params"]["update"].clone());
        }
    }

    pub fn initialize(&mut self, forms: bool) {
        let capabilities = if forms {
            json!({"elicitation":{"form":{}}})
        } else {
            json!({})
        };
        self.send(
            1,
            "initialize",
            json!({"protocolVersion":1,"clientCapabilities":capabilities}),
        );
        assert!(self.response(1).get("result").is_some());
    }

    pub fn new_session(&mut self, cwd: &Path) -> String {
        self.send(2, "session/new", json!({"cwd":cwd,"mcpServers":[]}));
        let response = self.response(2);
        response["result"]["sessionId"]
            .as_str()
            .unwrap_or_else(|| panic!("session/new failed: {response}"))
            .to_string()
    }

    pub fn prompt(&mut self, id: u64, session_id: &str, text: &str) {
        self.send(
            id,
            "session/prompt",
            json!({"sessionId":session_id,"prompt":[{"type":"text","text":text}]}),
        );
    }

    pub fn finish(mut self) -> String {
        drop(self.stdin.take());
        let deadline = Instant::now() + PROCESS_DEADLINE;
        let status = loop {
            if let Some(status) = self.child.try_wait().expect("poll ACP process") {
                break status;
            }
            assert!(Instant::now() < deadline, "ACP process did not exit");
            thread::sleep(Duration::from_millis(10));
        };
        self.stdout_task
            .take()
            .expect("ACP stdout task")
            .join()
            .expect("join ACP stdout task");
        let mut stderr = String::new();
        self.child
            .stderr
            .take()
            .expect("ACP stderr")
            .read_to_string(&mut stderr)
            .expect("read ACP stderr");
        assert!(status.success(), "ACP exited with {status}: {stderr}");
        stderr
    }
}

impl Drop for AcpProcess {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

struct PtyOutput {
    parser: vt100::Parser,
    raw: Vec<u8>,
    closed: bool,
}

/// Real pseudo-terminal process with a parsed terminal screen and event barriers.
pub struct PtyProcess {
    child: Box<dyn PtyChild + Send + Sync>,
    master: Box<dyn MasterPty + Send>,
    writer: Box<dyn Write + Send>,
    output: Arc<(Mutex<PtyOutput>, Condvar)>,
    output_task: Option<thread::JoinHandle<()>>,
}

impl PtyProcess {
    pub fn spawn(sandbox: &ProcessSandbox, args: &[&str], rows: u16, cols: u16) -> Self {
        let pair = native_pty_system()
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .expect("open pseudo-terminal");
        let child = pair
            .slave
            .spawn_command(sandbox.pty_command(args))
            .expect("launch Mimir in pseudo-terminal");
        drop(pair.slave);
        let mut reader = pair.master.try_clone_reader().expect("clone PTY reader");
        let writer = pair.master.take_writer().expect("open PTY writer");
        let output = Arc::new((
            Mutex::new(PtyOutput {
                parser: vt100::Parser::new(rows, cols, 0),
                raw: Vec::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let task_output = Arc::clone(&output);
        let output_task = thread::spawn(move || {
            let mut buffer = [0_u8; 8192];
            loop {
                match reader.read(&mut buffer) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => {
                        let (lock, changed) = &*task_output;
                        let mut output = lock.lock().expect("lock PTY output");
                        output.parser.process(&buffer[..read]);
                        output.raw.extend_from_slice(&buffer[..read]);
                        changed.notify_all();
                    }
                }
            }
            let (lock, changed) = &*task_output;
            lock.lock().expect("lock PTY output").closed = true;
            changed.notify_all();
        });
        Self {
            child,
            master: pair.master,
            writer,
            output,
            output_task: Some(output_task),
        }
    }

    pub fn screen(&self) -> String {
        self.output
            .0
            .lock()
            .expect("lock PTY output")
            .parser
            .screen()
            .contents()
    }

    pub fn raw_output(&self) -> String {
        String::from_utf8_lossy(&self.output.0.lock().expect("lock PTY output").raw).into_owned()
    }

    pub fn wait_for_screen(&self, needle: &str) {
        self.wait_until(
            |screen| screen.contains(needle),
            &format!("screen containing {needle:?}"),
        );
    }

    pub fn wait_until(&self, predicate: impl Fn(&str) -> bool, description: &str) {
        let deadline = Instant::now() + PROCESS_DEADLINE;
        let (lock, changed) = &*self.output;
        let mut output = lock.lock().expect("lock PTY output");
        loop {
            let screen = output.parser.screen().contents();
            if predicate(&screen) {
                return;
            }
            assert!(
                !output.closed,
                "PTY closed before {description}; screen:\n{screen}"
            );
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "deadline waiting for {description}; screen:\n{screen}"
            );
            let (next, timeout) = changed
                .wait_timeout(output, remaining)
                .expect("wait for PTY output");
            output = next;
            assert!(
                !timeout.timed_out(),
                "deadline waiting for {description}; screen:\n{}",
                output.parser.screen().contents()
            );
        }
    }

    pub fn send(&mut self, bytes: &[u8]) {
        self.writer.write_all(bytes).expect("write PTY input");
        self.writer.flush().expect("flush PTY input");
    }

    pub fn type_text(&mut self, text: &str) {
        self.send(text.as_bytes());
    }

    pub fn resize(&mut self, rows: u16, cols: u16) {
        self.master
            .resize(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .expect("resize PTY");
        self.output.0.lock().expect("lock PTY output").parser = vt100::Parser::new(rows, cols, 0);
    }

    pub fn execute(&mut self, actions: &[PtyAction<'_>]) {
        for action in actions {
            match action {
                PtyAction::WaitFor(text) => self.wait_for_screen(text),
                PtyAction::Type(text) => self.type_text(text),
                PtyAction::Key(bytes) => self.send(bytes),
                PtyAction::AssertScreen(text) => {
                    let screen = self.screen();
                    assert!(screen.contains(text), "screen missing {text:?}:\n{screen}");
                }
                PtyAction::Resize { rows, cols } => self.resize(*rows, *cols),
            }
        }
    }

    pub fn finish(mut self) -> String {
        let deadline = Instant::now() + PROCESS_DEADLINE;
        let status = loop {
            if let Some(status) = self.child.try_wait().expect("poll PTY process") {
                break status;
            }
            if Instant::now() >= deadline {
                let screen = self.screen();
                let _ = self.child.kill();
                panic!("PTY process did not exit; screen:\n{screen}");
            }
            thread::sleep(Duration::from_millis(10));
        };
        self.output_task
            .take()
            .expect("PTY reader task")
            .join()
            .expect("join PTY reader");
        let raw = self.raw_output();
        assert!(
            status.success(),
            "PTY process exited with {status:?}:\n{raw}"
        );
        raw
    }
}

impl Drop for PtyProcess {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// A deliberately small action vocabulary for bounded human PTY scripts.
pub enum PtyAction<'a> {
    WaitFor(&'a str),
    Type(&'a str),
    Key(&'a [u8]),
    AssertScreen(&'a str),
    Resize { rows: u16, cols: u16 },
}

pub const ENTER: &[u8] = b"\r";

pub const DOWN: &[u8] = b"\x1b[B";
pub const SHIFT_TAB: &[u8] = b"\x1b[Z";
pub const CTRL_C: &[u8] = b"\x03";

pub fn jsonl_records(output: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(output)
        .lines()
        .map(|line| {
            serde_json::from_str(line)
                .unwrap_or_else(|error| panic!("invalid JSONL {line:?}: {error}"))
        })
        .collect()
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn acp_matching_reads_past_an_unrelated_pending_response() {
        let sandbox = ProcessSandbox::empty();
        let mut acp = AcpProcess::spawn(&sandbox);
        acp.send(99, "test/unknown", json!({}));
        let unrelated = acp.recv();
        assert_eq!(unrelated["id"], 99);
        assert!(unrelated["error"].is_object());
        acp.pending.push_back(unrelated);
        acp.initialize(false);
        assert!(acp.response(99)["error"].is_object());
        acp.finish();
    }

    #[test]
    fn live_mount_is_read_only_without_copying_and_keeps_subprocess_io() {
        let mut sandbox = ProcessSandbox::empty();
        fs::create_dir_all(sandbox.agent_dir()).unwrap();
        let destination = sandbox.agent_dir().join("auth.json");
        fs::write(&destination, "{}").unwrap();
        let mut source = tempfile::NamedTempFile::new().unwrap();
        source.write_all(b"synthetic-credential-fixture").unwrap();
        sandbox.live_auth = Some(source.path().to_path_buf());
        sandbox.binary = PathBuf::from("/usr/bin/python3");
        let output = sandbox.run(
            &[
                "-c",
                r#"
import os, pathlib, subprocess
path = pathlib.Path(os.environ['MIMIR_CODING_AGENT_DIR']) / 'auth.json'
assert path.read_text() == 'synthetic-credential-fixture'
try:
    path.write_text('must not write')
except OSError:
    pass
else:
    raise AssertionError('credential mount was writable')
subprocess.run(['/bin/sh', '-c', 'printf subprocess-ok'], stdin=subprocess.DEVNULL, check=True)
"#,
            ],
            None,
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"subprocess-ok");
        assert_eq!(fs::read_to_string(destination).unwrap(), "{}");
    }
}
