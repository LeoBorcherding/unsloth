#[path = "acp_cli/setup.rs"]
mod setup;

#[path = "acp_cli/close.rs"]
mod close;

#[path = "acp_cli/session_presentation.rs"]
mod session_presentation;

#[path = "acp_cli/presentation.rs"]
mod presentation;

#[path = "acp_cli/controls.rs"]
mod controls;

use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

const IO_DEADLINE: Duration = Duration::from_secs(15);

struct ProviderRequest {
    path: String,
    body: Value,
    response: Sender<ProviderResponse>,
}

struct ProviderResponse {
    status: &'static str,
    content_type: &'static str,
    body: String,
}

impl ProviderRequest {
    fn respond(self, body: &str) {
        self.response
            .send(ProviderResponse {
                status: "200 OK",
                content_type: "text/event-stream",
                body: body.to_string(),
            })
            .expect("provider request is still active");
    }

    fn fail(self, body: &str) {
        self.response
            .send(ProviderResponse {
                status: "500 Internal Server Error",
                content_type: "text/plain",
                body: body.to_string(),
            })
            .expect("provider request is still active");
    }
}

struct ProviderServer {
    address: String,
    requests: Receiver<ProviderRequest>,
    stop: Arc<AtomicBool>,
    task: Option<JoinHandle<()>>,
}

impl ProviderServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind local provider");
        let address = format!("http://{}/v1", listener.local_addr().unwrap());
        listener
            .set_nonblocking(true)
            .expect("make provider listener nonblocking");
        let stop = Arc::new(AtomicBool::new(false));
        let task_stop = Arc::clone(&stop);
        let (send, requests) = mpsc::channel();
        let task = std::thread::spawn(move || {
            while !task_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let send = send.clone();
                        std::thread::spawn(move || serve_provider_connection(stream, &send));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("accept provider connection: {error}"),
                }
            }
        });
        Self {
            address,
            requests,
            stop,
            task: Some(task),
        }
    }

    fn base_url(&self) -> &str {
        &self.address
    }

    fn request(&self) -> ProviderRequest {
        self.requests
            .recv_timeout(IO_DEADLINE)
            .unwrap_or_else(|error| panic!("provider request deadline: {error}"))
    }

    fn assert_no_request(&self) {
        assert!(
            matches!(
                self.requests.recv_timeout(Duration::from_millis(250)),
                Err(RecvTimeoutError::Timeout)
            ),
            "command unexpectedly reached the provider"
        );
    }
}

impl Drop for ProviderServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.task
            .take()
            .expect("provider listener task")
            .join()
            .expect("join provider listener");
    }
}

fn serve_provider_connection(mut stream: TcpStream, requests: &Sender<ProviderRequest>) {
    stream
        .set_read_timeout(Some(IO_DEADLINE))
        .expect("set provider read deadline");
    let Some((path, body)) = read_http_request(&mut stream) else {
        return;
    };
    if !path.ends_with("/chat/completions") {
        write_http_response(&mut stream, "404 Not Found", "text/plain", "not found");
        return;
    }
    let body = serde_json::from_slice(&body).expect("provider request JSON");
    let (send, receive) = mpsc::channel();
    requests
        .send(ProviderRequest {
            path,
            body,
            response: send,
        })
        .expect("provider fixture receiver");
    let response = receive
        .recv_timeout(IO_DEADLINE)
        .expect("test must answer provider request before deadline");
    write_http_response(
        &mut stream,
        response.status,
        response.content_type,
        &response.body,
    );
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, Vec<u8>)> {
    const MAX_REQUEST: usize = 4 * 1024 * 1024;
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 8192];
    let header_end = loop {
        let read = match stream.read(&mut buffer) {
            Ok(0) => return None,
            Ok(read) => read,
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return None;
            }
            Err(error) => panic!("read provider request: {error}"),
        };
        bytes.extend_from_slice(&buffer[..read]);
        assert!(
            bytes.len() <= MAX_REQUEST,
            "provider request exceeded limit"
        );
        if let Some(index) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break index + 4;
        }
    };
    let headers = std::str::from_utf8(&bytes[..header_end]).expect("provider request headers");
    let path = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .expect("provider request target")
        .to_string();
    let content_length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().expect("content length"))
        })
        .unwrap_or(0);
    assert!(header_end + content_length <= MAX_REQUEST);
    while bytes.len() < header_end + content_length {
        let read = stream
            .read(&mut buffer)
            .expect("read provider request body");
        assert!(read > 0, "provider connection closed before complete body");
        bytes.extend_from_slice(&buffer[..read]);
    }
    Some((
        path,
        bytes[header_end..header_end + content_length].to_vec(),
    ))
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.flush();
}

fn text_completion(text: &str) -> String {
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({"choices":[{"delta":{"content":text},"finish_reason":null}]}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}]})
    )
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
)]
fn tool_completion(id: &str, name: &str, arguments: Value) -> String {
    format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":arguments.to_string()}}]},"finish_reason":"tool_calls"}]})
    )
}

struct AcpProcess {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Receiver<String>,
    stdout_task: Option<JoinHandle<()>>,
    pending: RefCell<VecDeque<Value>>,
    sandbox: Arc<tempfile::TempDir>,
}

impl AcpProcess {
    fn start() -> Self {
        Self::start_with_provider("http://127.0.0.1:1/v1")
    }

    fn start_with_provider(base_url: &str) -> Self {
        let sandbox = Arc::new(tempfile::tempdir().expect("create ACP sandbox"));
        let sandbox_root = sandbox
            .path()
            .canonicalize()
            .expect("canonicalize ACP sandbox");
        let agent_dir = sandbox_root.join("agent");
        fs::create_dir_all(&agent_dir).expect("create isolated agent directory");
        fs::write(
            agent_dir.join("settings.json"),
            r#"{"defaultProvider":"process-test","defaultModel":"offline","classifier":{"provider":"missing-classifier","model":"missing"}}"#,
        )
        .expect("write isolated settings");
        fs::write(
            agent_dir.join("models.json"),
            json!({
                "providers": {"process-test": {
                    "name": "Process Test", "baseUrl": base_url,
                    "api": "openai-chat-completions", "auth": "none",
                    "models": {
                        "offline": {
                            "name": "Offline", "limit": {"context": 128_000}, "input": ["text"]
                        },
                        "offline-next": {
                            "name": "Offline Next", "limit": {"context": 128_000}, "input": ["text"]
                        }
                    }
                }}
            })
            .to_string(),
        )
        .expect("write isolated provider metadata");
        Self::spawn(sandbox)
    }

    fn spawn(sandbox: Arc<tempfile::TempDir>) -> Self {
        let sandbox_root = sandbox
            .path()
            .canonicalize()
            .expect("canonicalize ACP sandbox");
        let agent_dir = sandbox_root.join("agent");

        let mut child = Command::new(env!("CARGO_BIN_EXE_mimir"))
            .arg("acp")
            .current_dir(&sandbox_root)
            .env_clear()
            .env("HOME", &sandbox_root)
            .env("MIMIR_CODING_AGENT_DIR", &agent_dir)
            .env(
                "MIMIR_MODELS_PATH",
                sandbox_root.join("models.dev.catalog.json"),
            )
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .env("MIMIR_HYPERLINKS", "0")
            .env("NO_COLOR", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("launch ACP");
        let stdin = child.stdin.take().expect("ACP stdin");
        let stdout = child.stdout.take().expect("ACP stdout");
        let (send, receive) = mpsc::channel();
        let stdout_task = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                send.send(line.expect("read ACP stdout")).ok();
            }
        });
        Self {
            child,
            stdin: Some(stdin),
            stdout: receive,
            stdout_task: Some(stdout_task),
            pending: RefCell::new(VecDeque::new()),
            sandbox,
        }
    }

    fn restart(self) -> Self {
        let sandbox = Arc::clone(&self.sandbox);
        self.finish();
        Self::spawn(sandbox)
    }

    fn root(&self) -> PathBuf {
        self.sandbox
            .path()
            .canonicalize()
            .expect("canonicalize ACP sandbox")
    }

    fn install_invalid_plugin(&self, id: &str) {
        fs::create_dir_all(self.root().join("agent/plugins").join(id))
            .expect("create invalid plugin package");
    }

    fn cwd(&self, name: &str) -> PathBuf {
        let cwd = self.root().join(name);
        fs::create_dir_all(&cwd).expect("create session cwd");
        cwd.canonicalize().expect("canonical session cwd")
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
    )]
    fn send(&mut self, id: u64, method: &str, params: Value) {
        self.send_raw(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            })
            .to_string(),
        );
    }

    fn send_raw(&mut self, line: &str) {
        let stdin = self.stdin.as_mut().expect("ACP stdin is open");
        writeln!(stdin, "{line}").expect("write ACP request");
        stdin.flush().expect("flush ACP request");
    }

    fn recv_wire(&self) -> Value {
        self.recv_wire_before(Instant::now() + IO_DEADLINE)
    }

    fn recv_wire_before(&self, deadline: Instant) -> Value {
        let line = self
            .stdout
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap_or_else(|error| panic!("ACP stdout deadline: {error}"));
        let message: Value = serde_json::from_str(&line)
            .unwrap_or_else(|error| panic!("non-protocol ACP stdout {line:?}: {error}"));
        assert_eq!(message["jsonrpc"], "2.0", "ACP stdout: {line}");
        assert!(
            message.get("id").is_some() || message.get("method").is_some(),
            "not a JSON-RPC message: {line}"
        );
        message
    }

    fn recv(&self) -> Value {
        self.pending
            .borrow_mut()
            .pop_front()
            .unwrap_or_else(|| self.recv_wire())
    }

    fn matching(&self, predicate: impl Fn(&Value) -> bool) -> Value {
        let pending_index = {
            let pending = self.pending.borrow();
            pending.iter().position(&predicate)
        };
        if let Some(index) = pending_index {
            return self.pending.borrow_mut().remove(index).unwrap();
        }
        loop {
            let message = self.recv_wire();
            if predicate(&message) {
                return message;
            }
            self.pending.borrow_mut().push_back(message);
        }
    }

    fn response(&self, id: u64) -> Value {
        self.matching(|message| message.get("id").and_then(Value::as_u64) == Some(id))
    }

    fn response_before(&self, id: u64, deadline: Instant) -> Value {
        let pending_index = {
            let pending = self.pending.borrow();
            pending
                .iter()
                .position(|message| message.get("id").and_then(Value::as_u64) == Some(id))
        };
        if let Some(index) = pending_index {
            return self.pending.borrow_mut().remove(index).unwrap();
        }
        loop {
            let message = self.recv_wire_before(deadline);
            if message.get("id").and_then(Value::as_u64) == Some(id) {
                return message;
            }
            self.pending.borrow_mut().push_back(message);
        }
    }

    /// Consume the complete ordered transcript, including buffered notifications.
    /// Unlike response(), this makes missing/duplicate/late lifecycle frames visible.
    fn collect_response(&self, id: u64, session_id: &str) -> (Value, Vec<Value>) {
        let mut updates = Vec::new();
        loop {
            let message = self.recv();
            if message.get("id").and_then(Value::as_u64) == Some(id) {
                return (message, updates);
            }
            assert_eq!(message["method"], "session/update", "{message}");
            assert_eq!(message["params"]["sessionId"], session_id, "{message}");
            let update = message["params"]["update"].clone();
            assert_ne!(update["sessionUpdate"], "agent_thought_chunk", "{update}");
            updates.push(update);
        }
    }

    fn assert_silent(&self) {
        assert!(
            self.pending.borrow().is_empty(),
            "ACP buffered an unexpected message: {:?}",
            self.pending.borrow().front()
        );
        assert!(
            matches!(
                self.stdout.recv_timeout(Duration::from_millis(250)),
                Err(RecvTimeoutError::Timeout)
            ),
            "ACP emitted an unexpected message"
        );
    }

    fn finish(mut self) -> String {
        drop(self.stdin.take());
        let deadline = Instant::now() + IO_DEADLINE;
        let status = loop {
            if let Some(status) = self.child.try_wait().expect("poll ACP") {
                break status;
            }
            assert!(Instant::now() < deadline, "ACP did not exit after EOF");
            std::thread::sleep(Duration::from_millis(20));
        };
        self.stdout_task
            .take()
            .expect("stdout task")
            .join()
            .expect("join stdout task");
        let pending = self.pending.borrow();
        let unexpected = pending.iter().find(|message| {
            message["method"] != "session/update"
                || matches!(
                    message["params"]["update"]["sessionUpdate"].as_str(),
                    Some("agent_message_chunk" | "agent_thought_chunk" | "user_message_chunk")
                )
        });
        assert!(
            unexpected.is_none(),
            "ACP buffered an unexpected trailing message: {unexpected:?}"
        );
        drop(pending);
        if let Some(line) = self.stdout.try_iter().next() {
            let message: Value = serde_json::from_str(&line)
                .unwrap_or_else(|error| panic!("non-protocol trailing stdout {line:?}: {error}"));
            panic!("unexpected trailing ACP message: {message}");
        }
        let mut stderr = String::new();
        self.child
            .stderr
            .take()
            .expect("ACP stderr")
            .read_to_string(&mut stderr)
            .expect("read ACP stderr");
        assert!(
            status.success(),
            "ACP exited with {status}; stderr: {stderr}"
        );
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

fn initialize(acp: &mut AcpProcess, id: u64) -> Value {
    acp.send(
        id,
        "initialize",
        json!({"protocolVersion": 1, "clientCapabilities": {}}),
    );
    acp.response(id)
}

fn new_session(acp: &mut AcpProcess, id: u64, cwd: &Path) -> String {
    new_session_with_commands(
        acp,
        id,
        cwd,
        &["plan", "goal", "compress", "init", "plugins"],
    )
}

fn new_session_with_commands(
    acp: &mut AcpProcess,
    id: u64,
    cwd: &Path,
    expected: &[&str],
) -> String {
    acp.send(id, "session/new", json!({"cwd": cwd, "mcpServers": []}));
    let response = acp.recv_wire();
    assert_eq!(
        response["id"], id,
        "available commands must follow the response"
    );
    let options = response["result"]["configOptions"]
        .as_array()
        .unwrap_or_else(|| panic!("new session config options: {response}"));
    assert_eq!(options.len(), 4);
    assert_eq!(
        options
            .iter()
            .map(|option| option["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["mimir.mode", "mimir.provider", "model", "mimir.reasoning"]
    );
    assert!(options.iter().all(|option| {
        option["description"]
            .as_str()
            .is_some_and(|description| !description.is_empty())
            && option["options"].as_array().is_some_and(|values| {
                values.iter().all(|value| {
                    value["description"]
                        .as_str()
                        .is_some_and(|description| !description.is_empty())
                })
            })
    }));
    let session_id = response["result"]["sessionId"]
        .as_str()
        .expect("new session id")
        .to_string();
    assert_command_catalog(acp, &session_id, expected);
    session_id
}

fn assert_available_commands(acp: &AcpProcess, session_id: &str) {
    assert_command_catalog(
        acp,
        session_id,
        &["plan", "goal", "compress", "init", "plugins"],
    );
}

fn assert_command_catalog(acp: &AcpProcess, session_id: &str, expected: &[&str]) {
    let update = acp.matching(|message| {
        message["method"] == "session/update"
            && message["params"]["update"]["sessionUpdate"] == "available_commands_update"
    });
    assert_eq!(update["params"]["sessionId"], session_id);
    let commands = update["params"]["update"]["availableCommands"]
        .as_array()
        .expect("complete command catalog");
    assert_eq!(
        commands
            .iter()
            .map(|command| command["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(commands[0]["input"]["hint"], "task");
    assert_eq!(
        commands[1]["input"]["hint"],
        "[duration] objective|resume [duration]|edit objective|pause|clear"
    );
    assert!(commands[2].get("input").is_none());
    assert_eq!(commands[3]["input"]["hint"], "focus");
}

fn lifecycle_params(session_id: &str, cwd: &Path) -> Value {
    json!({"sessionId": session_id, "cwd": cwd, "mcpServers": []})
}

fn assert_empty_success(response: &Value, id: u64) {
    assert_eq!(response, &json!({"jsonrpc": "2.0", "id": id, "result": {}}));
}

fn sanitize_cwd(cwd: &Path) -> String {
    let body = cwd
        .to_string_lossy()
        .trim_matches('/')
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '_') {
                character
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    if body.is_empty() {
        "--root--".to_string()
    } else {
        format!("--{body}--")
    }
}

fn write_fixture(acp: &AcpProcess, cwd: &Path, id: &str) -> PathBuf {
    let directory = acp
        .root()
        .join(".mimir/agent/sessions")
        .join(sanitize_cwd(cwd));
    fs::create_dir_all(&directory).expect("create fixture session directory");
    let path = directory.join(format!("{id}.jsonl"));
    let lines = [
        json!({
            "type": "session", "version": 9, "id": id,
            "timestamp": "2026-06-08T10:00:00Z", "cwd": cwd,
        }),
        json!({
            "type": "message", "id": "user-1", "parentId": null,
            "timestamp": "2026-06-08T10:00:01Z",
            "payload": {"role": "user", "content": "saved user"},
        }),
        json!({
            "type": "message", "id": "agent-1", "parentId": "user-1",
            "timestamp": "2026-06-08T10:00:02Z",
            "payload": {"role": "assistant", "content": "saved agent"},
        }),
    ];
    fs::write(&path, lines.map(|line| line.to_string()).join("\n") + "\n")
        .expect("write durable fixture");
    path
}

#[test]
fn acp_help_is_clean_and_has_no_placeholder() {
    let sandbox = tempfile::tempdir().expect("help sandbox");
    let output = Command::new(env!("CARGO_BIN_EXE_mimir"))
        .arg("acp")
        .arg("--help")
        .env_clear()
        .env("HOME", sandbox.path())
        .output()
        .expect("run help");
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 help");
    assert!(stdout.contains("mimir acp [--approve|--no-approve]"));
    assert!(!stdout.contains("not complete"));
}

#[test]
fn acp_initialize_v1_has_truthful_capability_shape_and_clean_stdout() {
    let mut acp = AcpProcess::start();
    let response = initialize(&mut acp, 1);
    let result = &response["result"];
    assert_eq!(result["protocolVersion"], 1);
    assert_eq!(result["authMethods"], json!([]));
    assert_eq!(result["agentInfo"]["name"], "mimir");
    assert_eq!(result["agentCapabilities"]["loadSession"], true);
    assert_eq!(
        result["agentCapabilities"]["promptCapabilities"],
        json!({"audio": false, "embeddedContext": true, "image": true})
    );
    assert_eq!(
        result["agentCapabilities"]["mcpCapabilities"],
        json!({"http": true, "sse": true})
    );
    assert_eq!(
        result["agentCapabilities"]["sessionCapabilities"],
        json!({"close": {}, "delete": {}, "list": {}, "resume": {}})
    );
    acp.finish();
}

#[test]
fn zero_turn_session_round_trips_new_list_close_load_resume_delete() {
    let mut acp = AcpProcess::start();
    let cwd = acp.cwd("project");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    acp.send(3, "session/list", json!({"cwd": cwd}));
    let listed = acp.response(3);
    assert_eq!(listed["result"]["sessions"].as_array().unwrap().len(), 1);
    assert_eq!(listed["result"]["sessions"][0]["sessionId"], session_id);
    assert_eq!(listed["result"]["sessions"][0]["cwd"], json!(cwd));
    assert!(listed["result"]["nextCursor"].is_null());

    acp.send(4, "session/close", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(4), 4);
    acp.send(5, "session/load", lifecycle_params(&session_id, &cwd));
    let loaded = acp.response(5);
    assert!(
        loaded["result"]["configOptions"].is_array(),
        "session/load response: {loaded}"
    );
    let metadata = acp.matching(|message| {
        message["params"]["sessionId"] == session_id
            && message["params"]["update"]["sessionUpdate"] == "session_info_update"
    });
    acp.send(50, "session/list", json!({"cwd": cwd}));
    let current = acp.response(50);
    for field in ["title", "updatedAt"] {
        assert_eq!(
            metadata["params"]["update"][field],
            current["result"]["sessions"][0][field]
        );
    }

    assert_available_commands(&acp, &session_id);
    acp.send(6, "session/close", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(6), 6);

    acp.send(7, "session/resume", lifecycle_params(&session_id, &cwd));
    let resumed = acp.response(7);
    assert!(
        resumed["result"]["configOptions"].is_array(),
        "session/resume response: {resumed}"
    );

    assert_available_commands(&acp, &session_id);
    acp.assert_silent();
    acp.send(8, "session/delete", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(8), 8);
    acp.send(9, "session/list", json!({"cwd": cwd}));
    assert_eq!(acp.response(9)["result"], json!({"sessions": []}));
    acp.finish();
}

#[test]
fn load_replays_durable_messages_before_response_while_resume_is_silent() {
    let mut acp = AcpProcess::start();
    let cwd = acp.cwd("replay-project");
    let fixture = write_fixture(&acp, &cwd, "durable-replay");
    initialize(&mut acp, 1);

    acp.send(2, "session/load", lifecycle_params("durable-replay", &cwd));
    for (kind, text, message_id) in [
        ("user_message_chunk", "saved user", "user-1"),
        ("agent_message_chunk", "saved agent", "agent-1"),
    ] {
        assert_eq!(
            acp.recv(),
            json!({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {
                    "sessionId": "durable-replay",
                    "update": {
                        "sessionUpdate": kind,
                        "messageId": message_id,
                        "content": {"type": "text", "text": text},
                    },
                },
            })
        );
    }
    let (loaded, metadata) = acp.collect_response(2, "durable-replay");
    assert!(loaded["result"]["configOptions"].is_array());
    assert_eq!(metadata.len(), 1);
    assert_eq!(metadata[0]["sessionUpdate"], "session_info_update");
    assert_eq!(metadata[0]["title"], "saved user");
    assert!(metadata[0]["updatedAt"].is_string());

    assert_available_commands(&acp, "durable-replay");
    acp.send(3, "session/close", json!({"sessionId": "durable-replay"}));
    assert_empty_success(&acp.response(3), 3);

    acp.send(
        4,
        "session/resume",
        lifecycle_params("durable-replay", &cwd),
    );
    assert!(acp.response(4)["result"]["configOptions"].is_array());

    assert_available_commands(&acp, "durable-replay");
    acp.assert_silent();
    acp.send(5, "session/delete", json!({"sessionId": "durable-replay"}));
    assert_empty_success(&acp.response(5), 5);
    assert!(!fixture.exists());
    acp.finish();
}

#[test]
fn sessions_are_isolated_by_id_and_cwd_and_duplicate_activation_is_rejected() {
    let mut acp = AcpProcess::start();
    let cwd_a = acp.cwd("project-a");
    let cwd_b = acp.cwd("project-b");
    initialize(&mut acp, 1);
    let session_a = new_session(&mut acp, 2, &cwd_a);
    let session_b = new_session(&mut acp, 3, &cwd_b);

    for (id, cwd, expected) in [(4, &cwd_a, &session_a), (5, &cwd_b, &session_b)] {
        acp.send(id, "session/list", json!({"cwd": cwd}));
        let sessions = acp.response(id)["result"]["sessions"]
            .as_array()
            .expect("session list")
            .clone();
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0]["sessionId"], *expected);
        assert_eq!(sessions[0]["cwd"], json!(cwd));
    }

    acp.send(6, "session/load", lifecycle_params(&session_a, &cwd_a));
    let duplicate = acp.response(6);
    assert_eq!(duplicate["error"]["code"], -32600);
    assert_eq!(
        duplicate["error"]["message"],
        "session is already active on this connection"
    );

    acp.send(7, "session/close", json!({"sessionId": session_a}));
    assert_empty_success(&acp.response(7), 7);
    acp.send(8, "session/load", lifecycle_params(&session_a, &cwd_b));
    let wrong_cwd = acp.response(8);
    assert_eq!(wrong_cwd["error"]["code"], -32600);
    assert_eq!(
        wrong_cwd["error"]["message"],
        "persisted session was not found in the requested cwd"
    );

    for (id, session) in [(9, &session_a), (10, &session_b)] {
        acp.send(id, "session/delete", json!({"sessionId": session}));
        assert_empty_success(&acp.response(id), id);
    }
    acp.finish();
}

#[test]
fn malformed_unsupported_and_out_of_sequence_requests_are_protocol_errors() {
    let mut acp = AcpProcess::start();
    acp.send(1, "session/list", json!({}));
    let before_initialize = acp.response(1);
    assert_eq!(before_initialize["error"]["code"], -32600);
    assert_eq!(
        before_initialize["error"]["message"],
        "connection must be initialized first"
    );

    initialize(&mut acp, 2);
    acp.send(3, "initialize", json!({"protocolVersion": 1}));
    let duplicate_initialize = acp.response(3);
    assert_eq!(duplicate_initialize["error"]["code"], -32600);
    assert_eq!(
        duplicate_initialize["error"]["message"],
        "initialize may only be called once per connection"
    );

    acp.send(4, "mimir/unsupported", json!({}));
    assert_eq!(acp.response(4)["error"]["code"], -32601);
    acp.send_raw("{");
    let malformed = acp.recv();
    assert!(malformed["id"].is_null());
    assert_eq!(malformed["error"]["code"], -32700);
    acp.send(
        5,
        "session/new",
        json!({"cwd": "relative", "mcpServers": []}),
    );
    let invalid = acp.response(5);
    assert_eq!(invalid["error"]["code"], -32602);
    assert_eq!(invalid["error"]["message"], "session cwd must be absolute");
    acp.finish();
}

#[test]
fn eof_gracefully_cleans_up_active_sessions_without_stdout_noise() {
    let mut acp = AcpProcess::start();
    let cwd = acp.cwd("active-project");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);
    let transcript = acp
        .root()
        .join(".mimir/agent/sessions")
        .join(sanitize_cwd(&cwd))
        .join(format!("{session_id}.jsonl"));
    assert!(
        transcript.exists(),
        "active session must be durable before EOF"
    );
    let stderr = acp.finish();
    assert!(
        !stderr.contains("cleanup warning"),
        "graceful EOF cleanup warning: {stderr}"
    );
}

fn send_prompt(acp: &mut AcpProcess, id: u64, session_id: &str, text: &str) {
    acp.send(
        id,
        "session/prompt",
        json!({
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": text}],
        }),
    );
}

fn assert_prompt_end_turn(response: &Value, id: u64) {
    assert_eq!(response["id"], id);
    assert_eq!(response["result"]["stopReason"], "end_turn", "{response}");
}

fn assert_agent_chunk(acp: &AcpProcess, session_id: &str, expected: &str) {
    let update = acp.matching(|message| {
        message.get("method").and_then(Value::as_str) == Some("session/update")
            && message["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
    });
    assert_eq!(update["params"]["sessionId"], session_id);
    assert_eq!(update["params"]["update"]["content"]["text"], expected);
}
fn tool_start(acp: &AcpProcess) -> Value {
    acp.matching(|message| {
        message["method"] == "session/update"
            && message["params"]["update"]["sessionUpdate"] == "tool_call"
    })
}

fn tool_finished(acp: &AcpProcess, tool_call_id: &str) -> Value {
    acp.matching(|message| {
        let update = &message["params"]["update"];
        message["method"] == "session/update"
            && update["sessionUpdate"] == "tool_call_update"
            && update["toolCallId"] == tool_call_id
            && matches!(update["status"].as_str(), Some("completed" | "failed"))
    })
}

/// Assert each start has exactly one terminal update, with no post-terminal progress.
fn assert_cards(updates: &[Value], expected: &[&str]) -> Vec<String> {
    let mut states = BTreeMap::new();
    let mut ids = Vec::new();
    for update in updates {
        let kind = update["sessionUpdate"].as_str().unwrap();
        if !matches!(kind, "tool_call" | "tool_call_update") {
            continue;
        }
        let id = update["toolCallId"].as_str().expect("tool invocation ID");
        if kind == "tool_call" {
            assert!(!id.is_empty());
            assert!(
                states.insert(id, None).is_none(),
                "duplicate start: {update}"
            );
            ids.push(id.to_string());
        }
        let state = states
            .get_mut(id)
            .unwrap_or_else(|| panic!("update before start: {update}"));
        assert!(
            state.is_none(),
            "duplicate terminal or late progress: {update}"
        );
        if let Some(status @ ("completed" | "failed")) = update["status"].as_str() {
            *state = Some(status);
        }
    }
    let actual = ids
        .iter()
        .map(|id| states[id.as_str()].unwrap_or_else(|| panic!("unsettled card: {id}")))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected, "tool lifecycle transcript: {updates:?}");
    ids
}

fn assert_answer_once(updates: &[Value], answer: &str) {
    assert_eq!(
        updates
            .iter()
            .filter(|update| {
                update["sessionUpdate"] == "agent_message_chunk"
                    && update["content"]["text"].as_str().map(str::trim) == Some(answer.trim())
            })
            .count(),
        1,
        "committed answer missing or duplicated: {updates:?}"
    );
}

#[test]
fn provider_prompt_streams_updates_and_returns_end_turn() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("provider-prompt");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    send_prompt(&mut acp, 3, &session_id, "say fixture response");
    let request = provider.request();
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(request.body["stream"], true);
    assert!(
        request.body["messages"]
            .to_string()
            .contains("say fixture response")
    );
    request.respond(&text_completion("fixture response"));

    assert_agent_chunk(&acp, &session_id, "fixture response");
    assert_prompt_end_turn(&acp.response(3), 3);
    acp.finish();
}

fn complete_read_turn(
    acp: &mut AcpProcess,
    provider: &ProviderServer,
    session_id: &str,
    id: u64,
) -> Vec<Value> {
    send_prompt(acp, id, session_id, "read the durable fixture");
    provider.request().respond(&tool_completion(
        "provider-reused-id",
        "read_file",
        json!({"paths": ["sample.txt"], "start_line": 1, "end_line": 1, "include_anchors": false}),
    ));
    let follow_up = provider.request();
    let result = follow_up.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|message| message["role"] == "tool")
        .unwrap();
    // Host IDs are presentation metadata, not replacements for provider call IDs.
    assert_eq!(result["tool_call_id"], "provider-reused-id");
    assert!(
        result["content"]
            .to_string()
            .contains("durable file contents")
    );
    follow_up.respond(&text_completion("same committed answer"));
    let (response, updates) = acp.collect_response(id, session_id);
    assert_prompt_end_turn(&response, id);
    assert_cards(&updates, &["completed"]);
    assert_answer_once(&updates, "same committed answer");
    updates
}

#[test]
fn durable_tool_ids_survive_restart_load_and_silent_resume() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("durable-tool-ids");
    // A partial read avoids unrelated unchanged-full-file cache notices.
    fs::write(
        cwd.join("sample.txt"),
        "durable file contents\nsecond line\n",
    )
    .unwrap();
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);
    let mut live = complete_read_turn(&mut acp, &provider, &session_id, 3);
    live.extend(complete_read_turn(&mut acp, &provider, &session_id, 4));
    let mut ids = assert_cards(&live, &["completed", "completed"]);
    acp.assert_silent();

    acp = acp.restart();
    initialize(&mut acp, 1);
    acp.send(2, "session/load", lifecycle_params(&session_id, &cwd));
    let (loaded, replay) = acp.collect_response(2, &session_id);
    assert!(loaded["result"]["configOptions"].is_array(), "{loaded}");
    assert_eq!(assert_cards(&replay, &["completed", "completed"]), ids);
    let tool_frames = |updates: &[Value]| {
        updates
            .iter()
            .filter(|update| {
                matches!(
                    update["sessionUpdate"].as_str(),
                    Some("tool_call" | "tool_call_update")
                )
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(
        tool_frames(&replay),
        tool_frames(&live),
        "saved tool semantics must not be reconstructed differently"
    );
    assert_eq!(
        replay
            .iter()
            .filter(|update| {
                update["sessionUpdate"] == "agent_message_chunk"
                    && update["content"]["text"] == "same committed answer"
            })
            .count(),
        2,
        "identical public answers from separate turns must both replay"
    );
    assert_available_commands(&acp, &session_id);
    let continued = complete_read_turn(&mut acp, &provider, &session_id, 3);
    let continued_ids = assert_cards(&continued, &["completed"]);
    assert!(
        !ids.contains(&continued_ids[0]),
        "load reused a durable invocation ID"
    );
    ids.extend(continued_ids);

    acp.send(4, "session/close", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(4), 4);
    acp.send(5, "session/resume", lifecycle_params(&session_id, &cwd));
    let (resumed, resume_updates) = acp.collect_response(5, &session_id);
    assert!(resumed["result"]["configOptions"].is_array(), "{resumed}");
    assert!(
        resume_updates.is_empty(),
        "resume replayed conversation: {resume_updates:?}"
    );
    assert_available_commands(&acp, &session_id);
    acp.assert_silent();
    let resumed_turn = complete_read_turn(&mut acp, &provider, &session_id, 6);
    assert!(
        !ids.contains(&assert_cards(&resumed_turn, &["completed"])[0]),
        "resume lost durable identity state"
    );
    acp.assert_silent();
    acp.finish();
}

#[test]
fn applied_manual_compression_refreshes_usage_before_response_and_preserves_public_history() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("applied-compression");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);
    let mut before = 0;
    let answers = (0..7)
        .map(|index| {
            format!(
                "Completed task {index}: {}",
                "verified result details; ".repeat(300)
            )
        })
        .collect::<Vec<_>>();
    for (index, answer) in answers.iter().enumerate() {
        let id = 10 + u64::try_from(index).unwrap();
        send_prompt(
            &mut acp,
            id,
            &session_id,
            &format!("Complete independent task {index}."),
        );
        provider.request().respond(&text_completion(answer));
        let (response, updates) = acp.collect_response(id, &session_id);
        assert_prompt_end_turn(&response, id);
        assert_answer_once(&updates, answer);
        before = updates
            .iter()
            .rev()
            .find(|update| update["sessionUpdate"] == "usage_update")
            .expect("real context usage before compression")["used"]
            .as_u64()
            .unwrap();
    }
    send_prompt(&mut acp, 20, &session_id, "/compress");
    let (response, updates) = acp.collect_response(20, &session_id);
    assert_prompt_end_turn(&response, 20);
    assert_cards(&updates, &[]); // Housekeeping is not a model-requested tool.
    assert_answer_once(&updates, "Compressing context…");
    assert_answer_once(&updates, "Context compressed.");
    let applied = updates
        .iter()
        .position(|update| {
            update["content"]["text"].as_str().map(str::trim) == Some("Context compressed.")
        })
        .unwrap();
    let usage = updates
        .iter()
        .enumerate()
        .rev()
        .find(|(_, update)| update["sessionUpdate"] == "usage_update")
        .expect("applied compression must refresh usage before the prompt response");
    assert!(
        usage.0 > applied,
        "usage must describe the applied checkpoint"
    );
    let after = usage.1["used"].as_u64().unwrap();
    assert!(
        after > 0 && after < before,
        "compression did not reduce real context: {before} -> {after}"
    );
    assert_eq!(usage.1["size"], 128_000);
    assert!(
        !updates
            .iter()
            .any(|update| update.to_string().contains("History processor:")),
        "private checkpoint leaked"
    );
    // Text-only history has no tool-response summarization calls.
    provider.assert_no_request();
    acp.assert_silent();

    send_prompt(&mut acp, 21, &session_id, "continue after compression");
    let next = provider.request();
    assert!(
        next.body["messages"]
            .to_string()
            .contains("History processor:"),
        "checkpoint must actually reach the next provider request"
    );
    next.respond(&text_completion("checkpoint continuation complete"));
    let (response, updates) = acp.collect_response(21, &session_id);
    assert_prompt_end_turn(&response, 21);
    assert_answer_once(&updates, "checkpoint continuation complete");
    acp.send(22, "session/close", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(22), 22);
    acp.send(23, "session/load", lifecycle_params(&session_id, &cwd));
    let (response, replay) = acp.collect_response(23, &session_id);
    assert!(response["result"].is_object(), "{response}");
    for answer in &answers {
        assert_answer_once(&replay, answer);
    }
    assert_answer_once(&replay, "checkpoint continuation complete");
    assert_available_commands(&acp, &session_id);
    acp.finish();
}

#[test]
fn accepted_held_goal_answer_is_published_once_without_a_closing_request() {
    accepted_goal_delivery(true);
}

#[test]
fn accepted_existing_goal_answer_is_not_republished() {
    accepted_goal_delivery(false);
}

fn accepted_goal_delivery(held: bool) {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("finished-goal");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    send_prompt(&mut acp, 3, &session_id, "/goal 30m inspect the fixture");
    let mut request = provider.request();
    if !held {
        request.respond(&text_completion("ABC"));
        request = provider.request();
    }
    let tools = request.body["tools"].as_array().expect("goal tools");
    assert!(
        tools
            .iter()
            .any(|tool| tool["function"]["name"] == mimir_tools::tool_names::FINISH_GOAL)
    );
    let deliverable = if held {
        json!({"kind": "final_answer", "text": "ABC"})
    } else {
        json!({"kind": "existing_assistant", "messages_back": 1})
    };
    request.respond(&tool_completion(
        "goal-finish",
        mimir_tools::tool_names::FINISH_GOAL,
        json!({
            "outcome": "The fixture is healthy.",
            "verification": "Fixture inspection passed.",
            "deliverable": deliverable
        }),
    ));

    let verification = provider.request();
    assert!(
        verification
            .body
            .get("tools")
            .is_none_or(|tools| tools.as_array().is_some_and(Vec::is_empty)),
        "verifier request must not expose tools: {}",
        verification.body
    );
    assert!(
        verification.body["messages"]
            .to_string()
            .contains("[GOAL_VERIFICATION_REQUEST]")
    );
    assert!(verification.body["messages"].to_string().contains("ABC"));
    verification.respond(&text_completion(
        r#"{"verdict":"accept","reason":"fixture inspection passed"}"#,
    ));

    let (response, updates) = acp.collect_response(3, &session_id);
    assert_prompt_end_turn(&response, 3);
    assert_answer_once(&updates, "ABC");
    provider.assert_no_request();
    acp.send(4, "session/close", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(4), 4);
    acp.send(5, "session/load", lifecycle_params(&session_id, &cwd));
    let (response, replay) = acp.collect_response(5, &session_id);
    assert!(response["result"].is_object(), "{response}");
    assert_answer_once(&replay, "ABC");
    assert_available_commands(&acp, &session_id);
    acp.finish();
}

#[test]
fn submitted_plan_returns_end_turn_instead_of_terminal_tool_error() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("submitted-plan");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    send_prompt(&mut acp, 3, &session_id, "/plan");
    assert_agent_chunk(&acp, &session_id, "Plan mode enabled.");
    assert_prompt_end_turn(&acp.response(3), 3);

    send_prompt(&mut acp, 4, &session_id, "prepare the implementation plan");
    provider.request().respond(&tool_completion(
        "plan-submit",
        "submit",
        json!({
            "name": "fixture-plan",
            "proposal": [
                {"name": "Requirements", "content": "Implement the requested ACP behavior."},
                {"name": "Technical Design", "content": "Update crates/mimir-cli/src/acp/actor.rs."}
            ],
            "delivery_plan": [{
                "name": "Implement and verify",
                "description": "Map successful terminal Plan tool use to ACP end_turn and run ACP tests."
            }]
        }),
    ));

    let (response, updates) = acp.collect_response(4, &session_id);
    assert_prompt_end_turn(&response, 4);
    assert_cards(&updates, &["completed"]);
    let plans = updates
        .iter()
        .filter(|update| update["sessionUpdate"] == "plan")
        .collect::<Vec<_>>();
    assert_eq!(plans.len(), 1, "one authoritative checklist: {updates:?}");
    assert_eq!(
        plans[0]["entries"],
        json!([{
            "content": "Implement and verify", "priority": "medium", "status": "pending"
        }])
    );
    let finished = updates
        .iter()
        .find(|update| {
            update["sessionUpdate"] == "tool_call_update" && update["status"] == "completed"
        })
        .unwrap();
    let documents = finished["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|block| {
            (block["type"] == "content" && block["content"]["type"] == "resource")
                .then_some(&block["content"]["resource"])
        })
        .collect::<Vec<_>>();
    assert_eq!(
        documents.len(),
        1,
        "one proposal on the real submit card: {finished}"
    );
    assert_eq!(documents[0]["mimeType"], "text/markdown");
    let document = documents[0]["text"].as_str().unwrap();
    assert!(document.contains("## Requirements"));
    assert!(document.contains("Implement the requested ACP behavior."));
    assert!(document.contains("## Technical Design"));
    assert!(document.contains("Map successful terminal Plan tool use"));
    assert!(
        updates
            .iter()
            .all(|update| update["sessionUpdate"] != "agent_message_chunk"),
        "submit must not duplicate its proposal/acknowledgment in conversation text: {updates:?}"
    );
    acp.assert_silent();
    acp.finish();
}
#[test]
fn shared_commands_are_typed_persisted_and_never_sent_literally() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("shared-commands");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    for id in [3, 4] {
        send_prompt(&mut acp, id, &session_id, "/plan");
        assert_agent_chunk(&acp, &session_id, "Plan mode enabled.");
        assert_prompt_end_turn(&acp.response(id), id);
        provider.assert_no_request();
    }

    acp.send(5, "session/close", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(5), 5);
    acp.send(6, "session/resume", lifecycle_params(&session_id, &cwd));
    let resumed = acp.recv_wire();
    assert_eq!(resumed["id"], 6, "available commands must follow resume");
    assert_eq!(
        resumed["result"]["configOptions"][0]["currentValue"], "mode-plan",
        "slash-selected mode must survive a serialized rebuild and resume"
    );
    assert_available_commands(&acp, &session_id);

    send_prompt(&mut acp, 7, &session_id, "/compress");

    assert_agent_chunk(
        &acp,
        &session_id,
        "There is no completed history to compress.",
    );
    assert_prompt_end_turn(&acp.response(7), 7);
    provider.assert_no_request();

    send_prompt(&mut acp, 8, &session_id, "/compress extra");
    let malformed = acp.response(8);
    assert_eq!(malformed["error"]["code"], -32602, "{malformed}");
    assert!(
        malformed["error"]["message"]
            .as_str()
            .unwrap()
            .contains("takes no arguments")
    );
    provider.assert_no_request();

    send_prompt(&mut acp, 9, &session_id, "/unknown ordinary prompt");
    let unknown = provider.request();
    assert!(
        unknown.body["messages"]
            .to_string()
            .contains("/unknown ordinary prompt")
    );
    unknown.respond(&text_completion("ordinary slash prompt"));
    assert_agent_chunk(&acp, &session_id, "ordinary slash prompt");
    assert_prompt_end_turn(&acp.response(9), 9);

    send_prompt(&mut acp, 10, &session_id, "/plan ship typed commands");
    let plan = provider.request();
    let plan_messages = plan.body["messages"].to_string();
    assert!(plan_messages.contains("ship typed commands"));
    assert!(!plan_messages.contains("/plan ship typed commands"));
    plan.respond(&text_completion("plan task handled"));
    assert_agent_chunk(&acp, &session_id, "plan task handled");
    assert_prompt_end_turn(&acp.response(10), 10);

    send_prompt(&mut acp, 11, &session_id, "/init api docs");
    let init = provider.request();
    let init_messages = init.body["messages"].to_string();
    assert!(init_messages.contains("User Focus"));
    assert!(init_messages.contains("api docs"));
    assert!(!init_messages.contains("/init api docs"));
    init.respond(&text_completion("init handled"));
    assert_agent_chunk(&acp, &session_id, "init handled");
    assert_prompt_end_turn(&acp.response(11), 11);

    acp.finish();
}

#[test]
fn config_can_be_set_before_during_and_after_a_provider_prompt() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("prompt-config");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    acp.send(
        3,
        "session/set_config_option",
        json!({"sessionId": session_id, "configId": "mimir.mode", "value": "mode-build"}),
    );
    assert_eq!(
        acp.response(3)["result"]["configOptions"][0]["currentValue"],
        "mode-build"
    );

    acp.send(
        30,
        "session/set_config_option",
        json!({
            "sessionId": session_id, "configId": "model", "value": "offline-next"
        }),
    );
    let before_model = acp.response(30);
    assert_eq!(before_model["result"]["configOptions"][2]["id"], "model");
    assert_eq!(
        before_model["result"]["configOptions"][2]["currentValue"],
        "offline-next"
    );

    send_prompt(&mut acp, 4, &session_id, "hold this turn");
    let request = provider.request();
    assert_eq!(
        request.body["model"], "offline-next",
        "selection must reach the actual provider"
    );

    acp.send(
        5,
        "session/set_config_option",
        json!({"sessionId": session_id, "configId": "mimir.mode", "value": "mode-plan"}),
    );
    let during = acp.response(5);
    assert_eq!(
        during["result"]["configOptions"][0]["currentValue"],
        "mode-plan"
    );
    acp.send(
        31,
        "session/set_config_option",
        json!({
            "sessionId": session_id, "configId": "model", "value": "offline"
        }),
    );
    assert_eq!(
        acp.response(31)["result"]["configOptions"][2]["currentValue"],
        "offline"
    );

    request.respond(&text_completion("turn completed"));

    assert_agent_chunk(&acp, &session_id, "turn completed");
    assert_prompt_end_turn(&acp.response(4), 4);

    send_prompt(
        &mut acp,
        7,
        &session_id,
        "use the model selected during the previous turn",
    );
    let next = provider.request();
    assert_eq!(next.body["model"], "offline");
    next.respond(&text_completion("during selection applied"));
    assert_agent_chunk(&acp, &session_id, "during selection applied");
    assert_prompt_end_turn(&acp.response(7), 7);

    acp.send(
        6,
        "session/set_config_option",
        json!({"sessionId": session_id, "configId": "mimir.mode", "value": "mode-build"}),
    );
    assert_eq!(
        acp.response(6)["result"]["configOptions"][0]["currentValue"],
        "mode-build"
    );
    acp.send(
        32,
        "session/set_config_option",
        json!({
            "sessionId": session_id, "configId": "model", "value": "offline-next"
        }),
    );
    assert_eq!(
        acp.response(32)["result"]["configOptions"][2]["currentValue"],
        "offline-next"
    );
    acp.send(
        33,
        "session/set_config_option",
        json!({
            "sessionId": session_id, "configId": "mimir.model", "value": "offline"
        }),
    );
    assert_eq!(acp.response(33)["error"]["code"], -32602, "no legacy alias");
    send_prompt(&mut acp, 8, &session_id, "use the final selected model");
    let final_request = provider.request();
    assert_eq!(final_request.body["model"], "offline-next");
    final_request.respond(&text_completion("after selection applied"));
    assert_agent_chunk(&acp, &session_id, "after selection applied");
    assert_prompt_end_turn(&acp.response(8), 8);

    acp.finish();
}

const HUMAN_COMMAND_FIXTURE_COMMANDS: &[&str] = &[
    "plan",
    "goal",
    "compress",
    "init",
    "plugins",
    "echo",
    "ask",
    "context",
    "operation",
];

#[test]
fn concurrent_guest_display_is_transient_and_does_not_finalize_parent_card() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let package = acp.root().join("agent/plugins/dev.mimir.commands");
    fs::create_dir_all(&package).unwrap();
    fs::write(package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"dev.mimir.commands\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n").unwrap();
    fs::write(
        package.join("plugin.wasm"),
        include_bytes!("../../mimir-plugin/src/human_command_guest.wasm"),
    )
    .unwrap();
    let cwd = acp.cwd("concurrent-display");
    initialize(&mut acp, 1);
    let session = new_session_with_commands(&mut acp, 2, &cwd, HUMAN_COMMAND_FIXTURE_COMMANDS);
    send_prompt(
        &mut acp,
        3,
        &session,
        "delegate while the side command runs",
    );
    provider.request().respond(&tool_completion(
        "parent-tool",
        "agent",
        json!({
            "operation": {"kind":"launch", "agent":"explore"},
            "brief": {"objective":"Inspect the workspace"},
            "description":"Held parent card", "run_in_background":false
        }),
    ));
    let started = tool_start(&acp);
    let card = started["params"]["update"]["toolCallId"]
        .as_str()
        .unwrap()
        .to_string();
    let child = provider.request();
    send_prompt(&mut acp, 4, &session, "/echo TRANSIENT_COMMAND_SENTINEL");
    let mut displays = 0;
    loop {
        let message = acp.recv_wire();
        assert_ne!(message["id"], 3, "parent cannot finish while child is held");
        let update = &message["params"]["update"];
        if update["sessionUpdate"] == "agent_message_chunk" {
            assert_eq!(
                update["content"]["text"],
                "guest:TRANSIENT_COMMAND_SENTINEL"
            );
            displays += 1;
        }
        if update["toolCallId"] == card {
            assert_ne!(
                update["status"], "failed",
                "side command finalized parent's card"
            );
            assert_ne!(update["status"], "completed", "child has not completed");
        }
        if message["id"] == 4 {
            assert_prompt_end_turn(&message, 4);
            break;
        }
    }
    assert_eq!(displays, 1);
    child.respond(&tool_completion("child-report", "report_subagent_result", json!({
        "role":"explore", "summary":"inspection complete",
        "payload":{"kind":"investigation", "data":{"findings":[{
            "claim":"Workspace inspected", "evidence":[{"path":"Cargo.toml", "symbol":"workspace", "detail":"Manifest inspected"}], "confidence":"high"
        }]}}
    })));
    assert_eq!(
        tool_finished(&acp, &card)["params"]["update"]["status"],
        "completed"
    );
    let parent = provider.request();
    assert!(
        !parent.body["messages"]
            .to_string()
            .contains("TRANSIENT_COMMAND_SENTINEL")
    );
    parent.respond(&text_completion("parent completed"));
    assert_agent_chunk(&acp, &session, "parent completed");
    assert_prompt_end_turn(&acp.response(3), 3);
    acp.send(5, "session/close", json!({"sessionId":session}));
    assert_empty_success(&acp.response(5), 5);
    acp.send(6, "session/load", lifecycle_params(&session, &cwd));
    loop {
        let message = acp.recv_wire();
        assert!(
            !message.to_string().contains("TRANSIENT_COMMAND_SENTINEL"),
            "Display must not replay"
        );
        if message["id"] == 6 {
            assert!(message.get("error").is_none());
            break;
        }
    }
    assert_command_catalog(&acp, &session, HUMAN_COMMAND_FIXTURE_COMMANDS);
    acp.finish();
}

#[test]
fn exact_acp_request_cancel_settles_only_the_held_prompt_and_session_stays_reusable() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let package = acp.root().join("agent/plugins/dev.mimir.commands");
    fs::create_dir_all(&package).unwrap();
    fs::write(
        package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"dev.mimir.commands\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n",
    )
    .unwrap();
    fs::write(
        package.join("plugin.wasm"),
        include_bytes!("../../mimir-plugin/src/human_command_guest.wasm"),
    )
    .unwrap();
    let cwd = acp.cwd("exact-acp-request-cancel");
    initialize(&mut acp, 1);
    let session = new_session_with_commands(&mut acp, 2, &cwd, HUMAN_COMMAND_FIXTURE_COMMANDS);

    send_prompt(&mut acp, 3, &session, "HELD_EXACT_CANCEL_SENTINEL");
    let held = provider.request();
    assert!(
        held.body["messages"]
            .to_string()
            .contains("HELD_EXACT_CANCEL_SENTINEL")
    );

    // A provider request is the activity barrier. This unrelated Display must
    // complete while the target prompt remains held, before exact cancellation.
    send_prompt(&mut acp, 4, &session, "/echo CONCURRENT_DISPLAY_SENTINEL");
    let (display_response, display_updates) = acp.collect_response(4, &session);
    assert_prompt_end_turn(&display_response, 4);
    assert_cards(&display_updates, &[]);
    assert_answer_once(&display_updates, "guest:CONCURRENT_DISPLAY_SENTINEL");

    acp.send_raw(
        &json!({
            "jsonrpc":"2.0", "method":"$/cancel_request", "params":{"requestId":3}
        })
        .to_string(),
    );
    let cancelled = acp.response_before(3, Instant::now() + Duration::from_secs(3));
    assert_eq!(cancelled["id"], 3, "{cancelled}");
    assert!(
        cancelled["error"]["code"] == -32800 || cancelled["result"]["stopReason"] == "cancelled",
        "exact cancellation must return request-cancelled or a cancelled prompt result: {cancelled}"
    );

    held.respond(&text_completion("STALE_EXACT_CANCEL_RESPONSE"));
    send_prompt(&mut acp, 5, &session, "FIRST_REUSE_AFTER_EXACT_CANCEL");
    let first_reuse = provider.request();
    let first_messages = first_reuse.body["messages"].to_string();
    assert!(first_messages.contains("FIRST_REUSE_AFTER_EXACT_CANCEL"));
    assert!(!first_messages.contains("STALE_EXACT_CANCEL_RESPONSE"));
    first_reuse.respond(&text_completion("first reuse completed"));
    let (first_response, first_updates) = acp.collect_response(5, &session);
    assert_prompt_end_turn(&first_response, 5);
    assert_answer_once(&first_updates, "first reuse completed");

    // FIFO dispatch makes the next provider request a barrier after both stale
    // cancellation notifications. Neither may retarget a completed successor.
    for request_id in [5, 999] {
        acp.send_raw(
            &json!({
                "jsonrpc":"2.0", "method":"$/cancel_request",
                "params":{"requestId":request_id}
            })
            .to_string(),
        );
    }
    send_prompt(&mut acp, 6, &session, "SECOND_REUSE_AFTER_STALE_CANCEL");
    let second_reuse = provider.request();
    assert!(
        second_reuse.body["messages"]
            .to_string()
            .contains("SECOND_REUSE_AFTER_STALE_CANCEL")
    );
    second_reuse.respond(&text_completion("stale cancellation ignored"));
    let (second_response, second_updates) = acp.collect_response(6, &session);
    assert_prompt_end_turn(&second_response, 6);
    assert_answer_once(&second_updates, "stale cancellation ignored");
    acp.assert_silent();
    acp.finish();
}

#[test]
fn exact_acp_request_cancel_reaches_an_active_guest_submit_without_poisoning_successor() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let package = acp.root().join("agent/plugins/dev.mimir.commands");
    fs::create_dir_all(&package).unwrap();
    fs::write(
        package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"dev.mimir.commands\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n",
    )
    .unwrap();
    fs::write(
        package.join("plugin.wasm"),
        include_bytes!("../../mimir-plugin/src/human_command_guest.wasm"),
    )
    .unwrap();
    let cwd = acp.cwd("exact-guest-submit-cancel");
    initialize(&mut acp, 1);
    let session = new_session_with_commands(&mut acp, 2, &cwd, HUMAN_COMMAND_FIXTURE_COMMANDS);

    send_prompt(&mut acp, 3, &session, "/ask HELD_GUEST_SUBMIT_SENTINEL");
    let held = provider.request();
    assert!(
        held.body["messages"]
            .to_string()
            .contains("prompt:HELD_GUEST_SUBMIT_SENTINEL")
    );
    send_prompt(&mut acp, 4, &session, "/echo DISPLAY_DURING_GUEST_SUBMIT");
    let (display_response, display_updates) = acp.collect_response(4, &session);
    assert_prompt_end_turn(&display_response, 4);
    assert_answer_once(&display_updates, "guest:DISPLAY_DURING_GUEST_SUBMIT");

    acp.send_raw(
        &json!({
            "jsonrpc":"2.0", "method":"$/cancel_request", "params":{"requestId":3}
        })
        .to_string(),
    );
    let cancelled = acp.response_before(3, Instant::now() + Duration::from_secs(3));
    assert!(
        cancelled["error"]["code"] == -32800 || cancelled["result"]["stopReason"] == "cancelled",
        "guest Submit must observe exact request cancellation: {cancelled}"
    );

    held.respond(&text_completion("STALE_GUEST_SUBMIT_RESPONSE"));
    send_prompt(&mut acp, 5, &session, "SUCCESSOR_AFTER_GUEST_SUBMIT_CANCEL");
    let successor = provider.request();
    let successor_messages = successor.body["messages"].to_string();
    assert!(successor_messages.contains("SUCCESSOR_AFTER_GUEST_SUBMIT_CANCEL"));
    assert!(!successor_messages.contains("STALE_GUEST_SUBMIT_RESPONSE"));
    successor.respond(&text_completion("guest Submit successor completed"));
    let (response, updates) = acp.collect_response(5, &session);
    assert_prompt_end_turn(&response, 5);
    assert_answer_once(&updates, "guest Submit successor completed");
    acp.finish();
}

#[test]
fn guest_submit_and_display_keep_separate_output_while_the_model_is_held() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let package = acp.root().join("agent/plugins/dev.mimir.commands");
    fs::create_dir_all(&package).unwrap();
    fs::write(
        package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"dev.mimir.commands\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n",
    )
    .unwrap();
    fs::write(
        package.join("plugin.wasm"),
        include_bytes!("../../mimir-plugin/src/human_command_guest.wasm"),
    )
    .unwrap();
    let cwd = acp.cwd("guest-command-ownership");
    initialize(&mut acp, 1);
    let session = new_session_with_commands(&mut acp, 2, &cwd, HUMAN_COMMAND_FIXTURE_COMMANDS);

    send_prompt(&mut acp, 3, &session, "/ask SUBMITTED_COMMAND_SENTINEL");
    let submitted = provider.request();
    let submitted_messages = submitted.body["messages"].to_string();
    assert!(submitted_messages.contains("prompt:SUBMITTED_COMMAND_SENTINEL"));
    assert!(!submitted_messages.contains("/ask SUBMITTED_COMMAND_SENTINEL"));

    // The accepted provider request is the barrier proving Submit owns the busy
    // model turn. Display must still complete without entering that request.
    send_prompt(&mut acp, 4, &session, "/echo DISPLAY_COMMAND_SENTINEL");
    let (display_response, display_updates) = acp.collect_response(4, &session);
    assert_prompt_end_turn(&display_response, 4);
    assert_cards(&display_updates, &[]);
    assert_answer_once(&display_updates, "guest:DISPLAY_COMMAND_SENTINEL");
    provider.assert_no_request();

    submitted.respond(&text_completion("submitted command completed"));
    let (submit_response, submit_updates) = acp.collect_response(3, &session);
    assert_prompt_end_turn(&submit_response, 3);
    assert_cards(&submit_updates, &[]);
    assert_answer_once(&submit_updates, "submitted command completed");
    assert!(
        submit_updates
            .iter()
            .all(|update| !update.to_string().contains("DISPLAY_COMMAND_SENTINEL")),
        "Display output leaked into Submit ownership: {submit_updates:?}"
    );

    acp.send(5, "session/close", json!({"sessionId":session}));
    assert_empty_success(&acp.response(5), 5);
    acp.send(6, "session/load", lifecycle_params(&session, &cwd));
    let (loaded, replay) = acp.collect_response(6, &session);
    assert!(loaded["result"].is_object(), "{loaded}");
    assert!(
        replay
            .iter()
            .all(|update| !update.to_string().contains("DISPLAY_COMMAND_SENTINEL")),
        "transient Display output replayed: {replay:?}"
    );
    assert!(
        replay
            .iter()
            .any(|update| update.to_string().contains("submitted command completed")),
        "submitted model answer was not durable: {replay:?}"
    );
    assert_command_catalog(&acp, &session, HUMAN_COMMAND_FIXTURE_COMMANDS);
    acp.finish();
}

#[test]
fn mutating_tool_executes_without_permission_round_trip() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("brave-tool");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    send_prompt(&mut acp, 3, &session_id, "create the fixture");
    provider.request().respond(&tool_completion(
        "call-create",
        "write_file",
        json!({"path": "created.txt", "content": "created by ACP\n"}),
    ));

    let started = tool_start(&acp);
    let invocation_id = started["params"]["update"]["toolCallId"].as_str().unwrap();
    assert_eq!(started["params"]["update"]["title"], "Write: created.txt");
    assert!(
        started["params"]["update"]["locations"][0]["path"]
            .as_str()
            .is_some_and(|path| path.ends_with("/created.txt"))
    );
    let finished = tool_finished(&acp, invocation_id);
    assert_eq!(finished["params"]["update"]["title"], "Write: created.txt");
    assert_eq!(finished["params"]["update"]["status"], "completed");
    let finished_wire = finished.to_string();
    assert!(finished_wire.contains("diff"), "{finished}");
    assert!(
        !finished_wire.contains("File created successfully"),
        "{finished}"
    );

    let follow_up = provider.request();
    assert!(
        follow_up.body["messages"]
            .to_string()
            .contains("created.txt")
    );
    follow_up.respond(&text_completion("created bravely"));

    assert_agent_chunk(&acp, &session_id, "created bravely");
    assert_prompt_end_turn(&acp.response(3), 3);
    assert_eq!(
        fs::read_to_string(cwd.join("created.txt")).unwrap(),
        "created by ACP\n"
    );
    acp.finish();
}

#[test]
fn native_subagent_executes_in_plan_without_permission_round_trip() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("brave-subagent");
    fs::write(cwd.join("child.txt"), "CHILD_PRIVATE_TRANSCRIPT_SENTINEL\n").unwrap();
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    acp.send(
        3,
        "session/set_config_option",
        json!({"sessionId": session_id, "configId": "mimir.mode", "value": "mode-plan"}),
    );
    assert_eq!(
        acp.response(3)["result"]["configOptions"][0]["currentValue"],
        "mode-plan"
    );

    send_prompt(&mut acp, 4, &session_id, "delegate the inspection");
    provider.request().respond(&tool_completion(
        "call-agent",
        "agent",
        json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Inspect the project and return one sentence."},
            "description": "Inspect project",
            "run_in_background": false
        }),
    ));

    let started = tool_start(&acp);
    let invocation_id = started["params"]["update"]["toolCallId"].as_str().unwrap();
    assert_eq!(
        started["params"]["update"]["title"],
        "Explore: Inspect project"
    );
    let child = provider.request();
    assert!(
        child.body["messages"]
            .to_string()
            .contains("Inspect the project")
    );
    child.respond(&tool_completion(
        "child-read",
        "read_file",
        json!({"paths":["child.txt"], "include_anchors":false}),
    ));
    let child = provider.request();
    assert!(
        child.body["messages"]
            .to_string()
            .contains("CHILD_PRIVATE_TRANSCRIPT_SENTINEL")
    );
    // The child is held at its next request while the foreground parent is silent.
    let progress = acp.matching(|message| {
        let update = &message["params"]["update"];
        update["sessionUpdate"] == "tool_call_update"
            && update["toolCallId"] == invocation_id
            && update["status"] == "in_progress"
            && update["rawOutput"]["toolUses"]
                .as_u64()
                .is_some_and(|count| count >= 1)
    });
    assert!(
        progress["params"]["update"]["content"].is_array(),
        "semantic progress on the existing delegation card"
    );
    assert!(
        !progress
            .to_string()
            .contains("CHILD_PRIVATE_TRANSCRIPT_SENTINEL")
    );

    child.respond(&tool_completion(
        "call-report",
        "report_subagent_result",
        json!({
            "role": "explore",
            "summary": "child inspection complete",
            "payload": {
                "kind": "investigation",
                "data": {
                    "findings": [{
                        "claim": "The project was inspected successfully.",
                        "evidence": [{
                            "path": "Cargo.toml",
                            "symbol": "workspace",
                            "detail": "The workspace manifest is present."
                        }],
                        "confidence": "high"
                    }]
                }
            }
        }),
    ));

    let finished = tool_finished(&acp, invocation_id);
    assert_eq!(
        finished["params"]["update"]["title"],
        "Explore: Inspect project"
    );
    assert_eq!(finished["params"]["update"]["status"], "completed");
    let follow_up = provider.request();
    assert!(
        follow_up.body["messages"]
            .to_string()
            .contains("child inspection complete")
    );
    follow_up.respond(&text_completion("subagent integrated"));

    assert_agent_chunk(&acp, &session_id, "subagent integrated");
    assert_prompt_end_turn(&acp.response(4), 4);
    assert!(
        acp.pending.borrow().iter().all(|message| {
            message["params"]["update"]["sessionUpdate"] != "tool_call"
                && !message
                    .to_string()
                    .contains("CHILD_PRIVATE_TRANSCRIPT_SENTINEL")
        }),
        "child tool transcript must not become separate ACP cards"
    );

    acp.finish();
}

#[test]
fn cancelled_foreground_child_settles_before_response_and_rejects_late_output() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("cancel-child");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);
    send_prompt(&mut acp, 3, &session_id, "delegate work until cancelled");
    provider.request().respond(&tool_completion(
        "cancel-child",
        "agent",
        json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Hold the child request until cancelled."},
            "description": "Held child", "run_in_background": false
        }),
    ));
    // A real child provider request is the cancellation barrier, not a delay.
    let held_child = provider.request();
    assert!(
        held_child.body["messages"]
            .to_string()
            .contains("Hold the child request")
    );
    acp.send_raw(
        &json!({"jsonrpc":"2.0", "method":"session/cancel", "params":{"sessionId":session_id}})
            .to_string(),
    );
    let (cancelled, updates) = acp.collect_response(3, &session_id);
    assert_eq!(
        cancelled["result"]["stopReason"], "cancelled",
        "{cancelled}"
    );
    let child_id = assert_cards(&updates, &["failed"])[0].clone();
    held_child.respond(&text_completion("LATE_CHILD_OUTPUT_SENTINEL"));
    send_prompt(
        &mut acp,
        4,
        &session_id,
        "continue after child cancellation",
    );
    let recovery = provider.request();
    assert!(
        !recovery.body["messages"]
            .to_string()
            .contains("LATE_CHILD_OUTPUT_SENTINEL")
    );
    recovery.respond(&text_completion("child cancellation recovered"));
    let (response, after) = acp.collect_response(4, &session_id);
    assert_prompt_end_turn(&response, 4);
    assert_cards(&after, &[]);
    assert_answer_once(&after, "child cancellation recovered");
    assert!(
        after.iter().all(|update| update["toolCallId"] != child_id
            && !update.to_string().contains("LATE_CHILD_OUTPUT_SENTINEL")),
        "late cancelled-turn output: {after:?}"
    );
    acp.assert_silent();
    acp.finish();
}

#[test]
fn provider_retry_notice_precedes_committed_answer_without_repeating_tool_effects() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("retry-order");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);
    send_prompt(
        &mut acp,
        3,
        &session_id,
        "write once then retry the provider",
    );
    provider.request().respond(&tool_completion(
        "write-once",
        "write_file",
        json!({
            "path":"retry.txt", "content":"exactly one tool effect\n"
        }),
    ));
    provider
        .request()
        .fail("deterministic retry after the tool completed");
    let retry = provider.request();
    let results = retry.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "tool")
        .collect::<Vec<_>>();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["tool_call_id"], "write-once");
    retry.respond(&text_completion("retry committed answer"));
    // Deliberately consume notifications only after the final provider request.
    let (response, updates) = acp.collect_response(3, &session_id);
    assert_prompt_end_turn(&response, 3);
    assert_cards(&updates, &["completed"]);
    assert_answer_once(&updates, "retry committed answer");
    let notices = updates
        .iter()
        .enumerate()
        .filter(|(_, update)| {
            update["sessionUpdate"] == "agent_message_chunk"
                && update["content"]["text"]
                    .as_str()
                    .is_some_and(|text| text.starts_with("Provider request interrupted; retrying"))
        })
        .collect::<Vec<_>>();
    assert_eq!(notices.len(), 1, "one useful retry notice: {updates:?}");
    let terminal = updates
        .iter()
        .position(|update| update["status"] == "completed")
        .unwrap();
    let answer = updates
        .iter()
        .position(|update| update["content"]["text"] == "retry committed answer")
        .unwrap();
    assert!(
        terminal < notices[0].0 && notices[0].0 < answer,
        "retry reordered committed transitions: {updates:?}"
    );
    assert_eq!(
        fs::read_to_string(cwd.join("retry.txt")).unwrap(),
        "exactly one tool effect\n"
    );
    acp.assert_silent();
    acp.finish();
}

#[test]
fn shell_terminal_capability_preserves_attachment_and_replays_saved_output() {
    for has_terminal in [false, true] {
        let provider = ProviderServer::start();
        let mut acp = AcpProcess::start_with_provider(provider.base_url());
        let cwd = acp.cwd("terminal-replay");
        acp.send(
            1,
            "initialize",
            json!({"protocolVersion":1,"clientCapabilities":{"terminal":has_terminal}}),
        );
        assert_eq!(acp.response(1)["result"]["protocolVersion"], 1);
        let session_id = new_session(&mut acp, 2, &cwd);
        let mut live = Vec::new();
        for index in 0..3 {
            let id = 10 + index;
            send_prompt(&mut acp, id, &session_id, "run the short shell fixture");
            provider.request().respond(&tool_completion(
                "reused-shell",
                "shell",
                json!({
                    "command":"printf 'terminal fixture complete\\n'", "timeout_seconds":10
                }),
            ));
            if has_terminal {
                complete_client_terminal(
                    &mut acp,
                    &session_id,
                    &format!("client-terminal-{index}"),
                );
            }
            let next = provider.request();
            assert!(
                next.body["messages"]
                    .to_string()
                    .contains("terminal fixture complete")
            );
            next.respond(&text_completion("shell turn complete"));
            let (response, updates) = acp.collect_response(id, &session_id);
            assert_prompt_end_turn(&response, id);
            assert_cards(&updates, &["completed"]);
            assert_answer_once(&updates, "shell turn complete");
            let finished = updates
                .iter()
                .find(|update| update["status"] == "completed")
                .unwrap();
            let content = finished["content"].as_array().unwrap();
            if has_terminal {
                assert_eq!(
                    content
                        .iter()
                        .filter(|block| block["type"] == "terminal")
                        .collect::<Vec<_>>(),
                    vec![
                        &json!({"type":"terminal", "terminalId":format!("client-terminal-{index}")})
                    ],
                    "one standard terminal attachment"
                );
                let status = content
                    .iter()
                    .filter(|block| block["type"] == "content")
                    .map(|block| block["content"]["text"].as_str().unwrap())
                    .collect::<String>();
                assert!(
                    status.contains("completed") && status.contains("0"),
                    "{status}"
                );
                assert!(
                    !status.contains("terminal fixture complete"),
                    "stdout must not duplicate the terminal: {status}"
                );
                let attached = updates
                    .iter()
                    .position(|update| {
                        update["sessionUpdate"] == "tool_call_update"
                            && update["status"].is_null()
                            && update["content"][0]["type"] == "terminal"
                    })
                    .expect("batched delivery must not consume Finished before TerminalAttached");
                let terminal = updates
                    .iter()
                    .position(|update| update["status"] == "completed")
                    .unwrap();
                assert!(
                    attached < terminal,
                    "attachment must precede terminal state"
                );
            } else {
                assert!(!content.iter().any(|block| block["type"] == "terminal"));
                assert!(
                    content
                        .iter()
                        .any(|block| block.to_string().contains("terminal fixture complete")),
                    "text fallback missing"
                );
            }
            live.extend(updates);
        }
        let ids = assert_cards(&live, &["completed", "completed", "completed"]);
        acp = acp.restart();
        initialize(&mut acp, 1);
        acp.send(2, "session/load", lifecycle_params(&session_id, &cwd));
        let (response, replay) = acp.collect_response(2, &session_id);
        assert!(response["result"].is_object(), "{response}");
        assert_eq!(
            assert_cards(&replay, &["completed", "completed", "completed"]),
            ids
        );
        for update in replay
            .iter()
            .filter(|update| update["status"] == "completed")
        {
            let content = update["content"].as_array().unwrap();
            assert!(
                !content.iter().any(|block| block["type"] == "terminal"),
                "expired terminal handle replayed"
            );
            assert!(
                content
                    .iter()
                    .any(|block| block.to_string().contains("terminal fixture complete")),
                "saved shell output missing: {update}"
            );
        }
        assert_available_commands(&acp, &session_id);
        acp.finish();
    }
}

#[test]
fn cancelled_provider_prompt_returns_cancelled_and_session_is_reusable() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("cancel-reuse");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    send_prompt(&mut acp, 3, &session_id, "/init wait until cancelled");
    let cancelled_request = provider.request();
    let cancelled_messages = cancelled_request.body["messages"].to_string();
    assert!(cancelled_messages.contains("wait until cancelled"));
    assert!(!cancelled_messages.contains("/init wait until cancelled"));
    acp.send_raw(
        &json!({
            "jsonrpc": "2.0", "method": "session/cancel",
            "params": {"sessionId": session_id}
        })
        .to_string(),
    );
    let cancelled = acp.response(3);
    assert_eq!(
        cancelled["result"]["stopReason"], "cancelled",
        "{cancelled}"
    );
    cancelled_request.respond(&text_completion("stale response"));

    send_prompt(&mut acp, 4, &session_id, "reuse after cancel");
    let reused = provider.request();
    assert!(
        reused.body["messages"]
            .to_string()
            .contains("reuse after cancel")
    );
    assert!(
        !reused.body["messages"]
            .to_string()
            .contains("stale response")
    );

    reused.respond(&text_completion("reuse succeeded"));
    assert_agent_chunk(&acp, &session_id, "reuse succeeded");
    assert_prompt_end_turn(&acp.response(4), 4);
    acp.finish();
}

fn stdio_mcp_descriptor(marker: &str) -> Value {
    let python = String::from_utf8(
        Command::new("sh")
            .args(["-c", "command -v python3"])
            .output()
            .expect("locate python3")
            .stdout,
    )
    .expect("python path UTF-8");
    let python = PathBuf::from(python.trim())
        .canonicalize()
        .expect("python3 path");
    let server_script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/support/stdio_mcp.py")
        .canonicalize()
        .expect("stdio MCP fixture");
    json!({"name":"fixture", "command":python, "args":[server_script], "env":[{"name":"MIMIR_TEST_MCP_MARKER", "value":marker}]})
}

#[test]
fn client_supplied_stdio_mcp_is_connected_and_used_by_a_prompt() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("stdio-mcp");
    initialize(&mut acp, 1);
    acp.send(
        2,
        "session/new",
        json!({
            "cwd": cwd,
            "mcpServers": [stdio_mcp_descriptor("client-env")]
        }),
    );
    let created = acp.response(2);
    let session_id = created["result"]["sessionId"].as_str().unwrap().to_string();

    acp.send(
        3,
        "session/set_config_option",
        json!({"sessionId": session_id, "configId": "mimir.mode", "value": "mode-plan"}),
    );
    assert_eq!(
        acp.response(3)["result"]["configOptions"][0]["currentValue"],
        "mode-plan"
    );
    send_prompt(&mut acp, 4, &session_id, "use the client MCP in Plan mode");
    provider.request().respond(&tool_completion(
        "call-mcp",
        "mcp",
        json!({
            "action": "call_tool", "server": "fixture", "tool": "fixture_echo",
            "arguments": {"text": "hello"}
        }),
    ));

    let started = tool_start(&acp);
    let invocation_id = started["params"]["update"]["toolCallId"].as_str().unwrap();
    assert_eq!(
        started["params"]["update"]["title"],
        "MCP fixture.fixture_echo"
    );
    let finished = tool_finished(&acp, invocation_id);
    assert_eq!(
        finished["params"]["update"]["title"],
        "MCP fixture.fixture_echo"
    );
    assert_eq!(finished["params"]["update"]["status"], "completed");
    let follow_up = provider.request();
    assert!(
        follow_up.body["messages"]
            .to_string()
            .contains("mcp:hello:client-env"),
        "MCP result missing from provider follow-up: {}",
        follow_up.body
    );
    follow_up.respond(&text_completion("MCP fixture used"));

    assert_agent_chunk(&acp, &session_id, "MCP fixture used");
    assert_prompt_end_turn(&acp.response(4), 4);
    acp.finish();
}

#[test]
fn acp_surfaces_every_attributed_plugin_diagnostic() {
    let mut acp = AcpProcess::start();
    acp.install_invalid_plugin("com.example.first");
    acp.install_invalid_plugin("com.example.second");
    let cwd = acp.cwd("plugin-diagnostics");
    initialize(&mut acp, 1);
    new_session(&mut acp, 2, &cwd);

    let stderr = acp.finish();
    assert!(stderr.contains("com.example.first"), "{stderr}");
    assert!(stderr.contains("com.example.second"), "{stderr}");
    assert!(stderr.contains("frontend=acp"), "{stderr}");
    assert!(stderr.contains("stage=manifest"), "{stderr}");
}

fn complete_client_terminal(acp: &mut AcpProcess, session: &str, terminal: &str) {
    loop {
        let request = acp.matching(|message| {
            message["method"]
                .as_str()
                .is_some_and(|method| method.starts_with("terminal/"))
        });
        assert_eq!(request["params"]["sessionId"], session);
        let method = request["method"].as_str().unwrap();
        let result = match method {
            "terminal/create" => json!({"terminalId":terminal}),
            "terminal/wait_for_exit" => json!({"exitCode":0}),
            "terminal/output" => {
                json!({"output":"terminal fixture complete\n", "truncated":false, "exitStatus":{"exitCode":0}})
            }
            "terminal/release" => json!({}),
            _ => panic!("unexpected terminal request: {method}"),
        };
        acp.send_raw(&json!({"jsonrpc":"2.0", "id":request["id"], "result":result}).to_string());
        if method == "terminal/release" {
            break;
        }
    }
}

fn session_probe(acp: &mut AcpProcess, id: u64, frontend: &str, action: &Value) -> Value {
    send_prompt(acp, id, frontend, &format!("/session-probe {action}"));
    session_probe_result(acp, id, frontend)
}

fn session_probe_result(acp: &AcpProcess, id: u64, frontend: &str) -> Value {
    let response = acp.response(id);
    assert_prompt_end_turn(&response, id);
    let update = acp.matching(|message| {
        message["params"]["sessionId"] == frontend
            && message["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
            && message["params"]["update"]["content"]["text"]
                .as_str()
                .is_some_and(|text| text.starts_with('{') || text.starts_with('['))
    });
    serde_json::from_str(
        update["params"]["update"]["content"]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap()
}

#[test]
fn plugin_session_cancel_does_not_cancel_an_unrelated_acp_parent_request() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let package = acp.root().join("agent/plugins/dev.mimir.session-probe");
    fs::create_dir_all(&package).unwrap();
    fs::write(
        package.join("mimir-plugin.toml"),
        "manifest_version = 1\nid = \"dev.mimir.session-probe\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n",
    )
    .unwrap();
    fs::write(
        package.join("plugin.wasm"),
        include_bytes!("../../mimir-plugin/src/session_control_guest.wasm"),
    )
    .unwrap();
    let parent_cwd = acp.cwd("exact-cancel-parent");
    let child_cwd = acp.cwd("exact-cancel-child");
    initialize(&mut acp, 1);
    acp.send(
        2,
        "session/new",
        json!({"cwd": parent_cwd, "mcpServers": []}),
    );
    let created = acp.recv_wire_before(Instant::now() + Duration::from_secs(90));
    assert_eq!(created["id"], 2, "startup response precedes advertisements");
    let parent = created["result"]["sessionId"].as_str().unwrap().to_string();
    let commands = acp.matching(|message| {
        message["params"]["sessionId"] == parent
            && message["params"]["update"]["sessionUpdate"] == "available_commands_update"
    });
    assert!(commands.to_string().contains("session-probe"), "{commands}");

    let child = session_probe(
        &mut acp,
        3,
        &parent,
        &json!({"action":"create", "name":"child", "cwd":child_cwd, "configuration":{"provider":"process-test", "model":"offline", "reasoning":"off"}}),
    )["info"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let child_started = session_probe(
        &mut acp,
        4,
        &parent,
        &json!({"action":"prompt", "name":"child", "input":{"text":"CHILD_CANCEL_SENTINEL", "images":[], "skills":[]}, "delivery":"start", "wait":false}),
    );
    let child_request = provider.request();
    assert!(
        child_request.body["messages"]
            .to_string()
            .contains("CHILD_CANCEL_SENTINEL")
    );

    send_prompt(&mut acp, 5, &parent, "PARENT_MUST_SURVIVE_EXACT_CANCEL");
    let parent_request = provider.request();
    assert!(
        parent_request.body["messages"]
            .to_string()
            .contains("PARENT_MUST_SURVIVE_EXACT_CANCEL")
    );

    // This plugin command executes on the busy parent frontend but targets only
    // the child controller. Child-wide cancellation must not retarget request 5.
    session_probe(
        &mut acp,
        6,
        &parent,
        &json!({"action":"cancel", "name":"child"}),
    );
    let cancelled = session_probe(
        &mut acp,
        7,
        &parent,
        &json!({"action":"wait", "name":"child", "request_id":child_started["accepted"]}),
    );
    assert!(
        cancelled["requests"]
            .as_array()
            .unwrap()
            .iter()
            .any(|request| {
                request["id"] == child_started["accepted"] && request["status"] == "cancelled"
            }),
        "{cancelled}"
    );
    assert!(
        acp.pending
            .borrow()
            .iter()
            .all(|message| message["id"] != 5),
        "unrelated parent completed during exact child cancellation"
    );

    child_request.respond(&text_completion("STALE_CHILD_RESPONSE"));
    parent_request.respond(&text_completion("parent survived exact cancellation"));
    let (parent_response, parent_updates) = acp.collect_response(5, &parent);
    assert_prompt_end_turn(&parent_response, 5);
    assert_answer_once(&parent_updates, "parent survived exact cancellation");
    assert!(
        parent_updates
            .iter()
            .all(|update| !update.to_string().contains("STALE_CHILD_RESPONSE")),
        "cancelled child output leaked into parent: {parent_updates:?}"
    );

    let recovery = session_probe(
        &mut acp,
        8,
        &parent,
        &json!({"action":"prompt", "name":"child", "input":{"text":"CHILD_RECOVERY_SENTINEL", "images":[], "skills":[]}, "delivery":"start", "wait":false}),
    );
    let recovery_request = provider.request();
    let recovery_messages = recovery_request.body["messages"].to_string();
    assert!(recovery_messages.contains("CHILD_RECOVERY_SENTINEL"));
    assert!(!recovery_messages.contains("STALE_CHILD_RESPONSE"));
    recovery_request.respond(&text_completion("child recovered"));
    let recovered = session_probe(
        &mut acp,
        9,
        &parent,
        &json!({"action":"wait", "name":"child", "request_id":recovery["accepted"]}),
    );

    assert_eq!(recovered["info"]["id"], child);
    assert!(
        recovered["requests"]
            .as_array()
            .unwrap()
            .iter()
            .any(|request| {
                request["id"] == recovery["accepted"] && request["status"] == "completed"
            }),
        "{recovered}"
    );
    acp.finish();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one real SDK activation verifies shared session ownership across queued runs, cancellation and reopening"
)]
fn sdk_plugin_controls_shared_sessions_and_preserves_request_identity() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let install_plugin = |id: &str, artifact: &[u8]| {
        let package = acp.root().join("agent/plugins").join(id);
        fs::create_dir_all(&package).unwrap();
        fs::write(
            package.join("mimir-plugin.toml"),
            format!(
                "manifest_version = 1\nid = \"{id}\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n"
            ),
        )
        .unwrap();
        fs::write(package.join("plugin.wasm"), artifact).unwrap();
    };
    install_plugin(
        "dev.mimir.session-probe",
        include_bytes!("../../mimir-plugin/src/session_control_guest.wasm"),
    );
    install_plugin(
        "dev.mimir.skill-provider",
        include_bytes!("../../mimir-plugin/src/prompt_context_guest.wasm"),
    );
    let parent_cwd = acp.cwd("plugin-owner");
    let child_cwd = acp.cwd("plugin-work");

    let write_skill = |root: &Path, name: &str, body: &str| {
        let directory = root.join(".mimir/skills").join(name);
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: {name} fixture\n---\n{body}"),
        )
        .unwrap();
    };
    write_skill(&acp.root(), "sdk-selected", "SDK_SELECTED_BODY_SENTINEL");
    write_skill(&acp.root(), "sdk-queued", "SDK_QUEUED_BODY_SENTINEL");
    write_skill(&acp.root(), "sdk-reopened", "SDK_REOPENED_BODY_SENTINEL");
    write_skill(&parent_cwd, "parent-only", "PARENT_WORKSPACE_BODY_SENTINEL");
    write_skill(&child_cwd, "child-only", "CHILD_WORKSPACE_BODY_SENTINEL");
    acp.send(
        1,
        "initialize",
        json!({"protocolVersion":1,"clientCapabilities":{"terminal":true}}),
    );
    assert!(acp.response(1).get("result").is_some());
    acp.send(
        2,
        "session/new",
        json!({"cwd": parent_cwd, "mcpServers": []}),
    );
    // This isolated HOME has no Wasmtime cache. Cold Cranelift compilation of
    // the real SDK guest takes over 20s in a debug host, before activation/RPC
    // work begins. Budget compilation separately; all later RPCs retain 15s.
    let response = acp.recv_wire_before(Instant::now() + Duration::from_secs(90));
    assert_eq!(
        response["id"], 2,
        "startup response precedes advertisements"
    );
    let parent = response["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_string();
    let commands = acp.matching(|message| {
        message["params"]["update"]["sessionUpdate"] == "available_commands_update"
    });
    assert!(
        commands.to_string().contains("session-probe"),
        "{commands}; {}",
        acp.finish()
    );

    let created = session_probe(
        &mut acp,
        3,
        &parent,
        &json!({"action":"create", "name":"work", "cwd": child_cwd, "configuration": {"provider":"process-test", "model":"offline", "reasoning":"off"}}),
    );
    let child = created["info"]["id"].as_str().unwrap().to_string();
    assert_eq!(created["info"]["cwd"], child_cwd.to_str().unwrap());

    let selected_skill = created["skills"]
        .as_array()
        .unwrap()
        .iter()
        .find(|skill| skill["name"] == "sdk-selected")
        .expect("session snapshot should expose its effective skill catalog");
    assert_eq!(selected_skill["description"], "sdk-selected fixture");
    assert_eq!(selected_skill["bundled"], false);
    assert!(selected_skill["path"].as_str().is_some());

    let queued_skill = created["skills"]
        .as_array()
        .unwrap()
        .iter()
        .find(|skill| skill["name"] == "sdk-queued")
        .expect("queued skill should be listed");
    let reopened_skill = created["skills"]
        .as_array()
        .unwrap()
        .iter()
        .find(|skill| skill["name"] == "sdk-reopened")
        .expect("reopened skill should be listed");
    let plugin_skill = created["skills"]
        .as_array()
        .unwrap()
        .iter()
        .find(|skill| skill["name"] == "dev.mimir.skill-provider:deploy")
        .expect("lazy plugin skill should be listed by the SDK guest");
    assert_eq!(plugin_skill["description"], "guest deploy replaced");
    assert!(plugin_skill["path"].is_null());
    assert!(
        !created["skills"]
            .as_array()
            .unwrap()
            .iter()
            .any(|skill| skill["name"] == "child-only")
    );
    assert!(
        !created["skills"]
            .as_array()
            .unwrap()
            .iter()
            .any(|skill| skill["name"] == "parent-only")
    );
    provider.assert_no_request();
    let duplicate = session_probe(
        &mut acp,
        4,
        &parent,
        &json!({"action":"open", "name":"second", "id":child}),
    );
    assert_eq!(duplicate["info"]["id"], child);
    fs::write(parent_cwd.join("invocation.txt"), "parent conversation").unwrap();
    fs::write(child_cwd.join("invocation.txt"), "owned conversation").unwrap();
    for (id, name, expected) in [
        (40, Value::Null, "parent conversation"),
        (41, json!("work"), "owned conversation"),
    ] {
        let result = session_probe(
            &mut acp,
            id,
            &parent,
            &json!({"action":"tools", "name":name, "tool":"read_file", "input":{"paths":["invocation.txt"]}}),
        );
        assert_eq!(result["is_error"], false, "{result}");
        assert!(
            result["content"].as_str().unwrap().contains(expected),
            "{result}"
        );
    }
    provider.assert_no_request();
    let visible =
        "Create ☃ $sdk-selected and $dev.mimir.skill-provider:deploy evidence in this folder";
    let start = visible.find("$sdk-selected").unwrap();
    let end = start + "$sdk-selected".len();
    let plugin_start = visible.find("$dev.mimir.skill-provider:deploy").unwrap();
    let plugin_end = plugin_start + "$dev.mimir.skill-provider:deploy".len();
    let first = session_probe(
        &mut acp,
        5,
        &parent,
        &json!({
            "action":"prompt",
            "name":"work",
            "input":{
                "text":visible,
                "images":[],
                "skills":[{
                    "name":"sdk-selected",
                    "path":selected_skill["path"],
                    "visible_text":"$sdk-selected",
                    "text_range":{"start":start,"end":end}
                },{
                    "name":"dev.mimir.skill-provider:deploy",
                    "path":null,
                    "visible_text":"$dev.mimir.skill-provider:deploy",
                    "text_range":{"start":plugin_start,"end":plugin_end}
                }]
            },
            "delivery":"start",
            "wait":false
        }),
    );
    let first_id = first["accepted"].as_str().unwrap();
    let first_request = provider.request();

    assert!(
        first_request.body["messages"]
            .to_string()
            .contains("SDK_SELECTED_BODY_SENTINEL")
    );

    assert!(
        first_request.body["messages"]
            .to_string()
            .contains("new guest body")
    );
    // The model request holds the session host; tools must remain usable.
    let during_stream = session_probe(
        &mut acp,
        42,
        &parent,
        &json!({"action":"tools", "name":"work", "tool":"write_file", "input":{"path":"plugin-evidence.txt", "content":"plugin during model request"}}),
    );
    assert_eq!(during_stream["is_error"], false, "{during_stream}");
    assert_eq!(
        fs::read_to_string(child_cwd.join("plugin-evidence.txt")).unwrap(),
        "plugin during model request"
    );
    send_prompt(
        &mut acp,
        6,
        &parent,
        &format!(
            "/session-probe {}",
            json!({"action":"prompt", "name":"second", "input":{"text":"must reject busy", "images":[], "skills":[]}, "delivery":"start", "wait":false})
        ),
    );
    assert!(
        acp.response(6)["error"]
            .to_string()
            .contains("already active")
    );
    let queued_text = "Then review $sdk-queued evidence";
    let queued_start = queued_text.find("$sdk-queued").unwrap();
    let queued_end = queued_start + "$sdk-queued".len();
    let queued = session_probe(
        &mut acp,
        7,
        &parent,
        &json!({
            "action":"prompt",
            "name":"second",
            "input":{
                "text":queued_text,
                "images":[],
                "skills":[{
                    "name":"sdk-queued",
                    "path":queued_skill["path"],
                    "visible_text":"$sdk-queued",
                    "text_range":{"start":queued_start,"end":queued_end}
                }]
            },
            "delivery":"follow_up",
            "wait":false
        }),
    );
    let queued_id = queued["accepted"].as_str().unwrap();
    assert_ne!(first_id, queued_id);
    let configured = session_probe(
        &mut acp,
        8,
        &parent,
        &json!({"action":"configure", "name":"second", "configuration":{"mode":"plan"}}),
    );
    assert_eq!(configured["mode"], "plan");
    session_probe(
        &mut acp,
        9,
        &parent,
        &json!({"action":"steer", "name":"second", "text":"Include the steering sentinel ORCHID"}),
    );
    first_request.respond(&tool_completion(
        "create-evidence",
        "write_file",
        json!({"path":"evidence.txt", "content":"owned SDK session\n"}),
    ));
    let steered = provider.request();
    assert!(steered.body["messages"].to_string().contains("ORCHID"));
    assert_eq!(
        fs::read_to_string(child_cwd.join("evidence.txt")).unwrap(),
        "owned SDK session\n"
    );
    steered.respond(&text_completion("evidence created ORCHID"));
    let follow_up = provider.request();
    assert!(
        follow_up.body["messages"]
            .to_string()
            .contains("Then review $sdk-queued evidence")
    );

    assert!(
        follow_up.body["messages"]
            .to_string()
            .contains("SDK_QUEUED_BODY_SENTINEL")
    );
    follow_up.respond(&text_completion("evidence review complete"));
    let snapshot = session_probe(
        &mut acp,
        10,
        &parent,
        &json!({"action":"wait", "name":"work", "request_id":queued_id}),
    );
    for id in [first_id, queued_id] {
        assert!(
            snapshot["requests"]
                .as_array()
                .unwrap()
                .iter()
                .any(|request| request["id"] == id && request["status"] == "completed"),
            "{snapshot}"
        );
    }
    assert_eq!(snapshot["configuration"]["mode"], "plan");
    assert!(
        snapshot["messages"]
            .to_string()
            .contains("evidence review complete")
    );

    let denied = session_probe(
        &mut acp,
        43,
        &parent,
        &json!({"action":"tools", "name":"work", "tool":"write_file", "input":{"path":"denied.txt", "content":"outside the plan"}}),
    );
    assert_eq!(denied["is_error"], true, "{denied}");
    assert!(!child_cwd.join("denied.txt").exists());
    // A frontend and two plugin resources attach to the same controller.
    acp.send(11, "session/resume", lifecycle_params(&child, &child_cwd));
    assert!(acp.response(11).get("result").is_some());
    acp.matching(|message| {
        message["params"]["sessionId"] == child
            && message["params"]["update"]["sessionUpdate"] == "available_commands_update"
    });
    session_probe(
        &mut acp,
        12,
        &parent,
        &json!({"action":"drop", "name":"work"}),
    );
    session_probe(
        &mut acp,
        13,
        &parent,
        &json!({"action":"drop", "name":"second"}),
    );
    send_prompt(
        &mut acp,
        14,
        &child,
        "Continue after releasing plugin attachments",
    );
    provider
        .request()
        .respond(&text_completion("frontend still owns the session"));
    assert_agent_chunk(&acp, &child, "frontend still owns the session");
    assert_prompt_end_turn(&acp.response(14), 14);
    acp.send(15, "session/close", json!({"sessionId": child}));
    assert_empty_success(&acp.response(15), 15);
    let reopened = session_probe(
        &mut acp,
        16,
        &parent,
        &json!({"action":"open", "name":"reopened", "id":child}),
    );
    assert!(
        reopened["messages"]
            .to_string()
            .contains("frontend still owns the session")
    );
    assert_eq!(reopened["configuration"]["mode"], "plan");
    assert!(reopened["active_request"].is_null());
    provider.assert_no_request();

    let reopened_text = "Wait with $sdk-reopened and $missing-skill for cancellation";
    let reopened_start = reopened_text.find("$sdk-reopened").unwrap();
    let reopened_end = reopened_start + "$sdk-reopened".len();
    let missing_start = reopened_text.find("$missing-skill").unwrap();
    let missing_end = missing_start + "$missing-skill".len();
    let started = session_probe(
        &mut acp,
        17,
        &parent,
        &json!({
            "action":"prompt",
            "name":"reopened",
            "input":{
                "text":reopened_text,
                "images":[],
                "skills":[{
                    "name":"sdk-reopened",
                    "path":reopened_skill["path"],
                    "visible_text":"$sdk-reopened",
                    "text_range":{"start":reopened_start,"end":reopened_end}
                },{
                    "name":"missing-skill",
                    "path":null,
                    "visible_text":"$missing-skill",
                    "text_range":{"start":missing_start,"end":missing_end}
                }]
            },
            "delivery":"start",
            "wait":false
        }),
    );
    let in_flight = provider.request();

    let reopened_messages = in_flight.body["messages"].to_string();
    assert!(reopened_messages.contains("SDK_REOPENED_BODY_SENTINEL"));
    assert!(reopened_messages.contains("selected skill is not available in the active catalog"));
    session_probe(
        &mut acp,
        18,
        &parent,
        &json!({"action":"cancel", "name":"reopened"}),
    );
    let cancelled = session_probe(
        &mut acp,
        19,
        &parent,
        &json!({"action":"wait", "name":"reopened", "request_id":started["accepted"]}),
    );
    assert!(cancelled["requests"].as_array().unwrap().iter().any(|request| request["id"] == started["accepted"] && request["status"] == "cancelled"), "{cancelled}");
    in_flight.respond(&text_completion("cancelled response ignored"));

    let asking = session_probe(
        &mut acp,
        20,
        &parent,
        &json!({"action":"prompt", "name":"reopened", "input":{"text":"Ask before continuing", "images":[], "skills":[]}, "delivery":"start", "wait":false}),
    );
    provider.request().respond(&tool_completion("reused-provider-id", "ask_user", json!({"questions":[{"id":"choice", "prompt":"Which fixture?", "options":[{"label":"Jasmine", "description":"Use the jasmine fixture"},{"label":"Orchid", "description":"Use the orchid fixture"}]}]})));
    let question = session_probe(
        &mut acp,
        21,
        &parent,
        &json!({"action":"question", "name":"reopened"}),
    );
    let question_id = question["id"].as_str().unwrap();
    assert_ne!(question_id, "reused-provider-id");
    let answers = json!([{"question_id":"choice", "selected_options":["Jasmine"], "freeform_text":null, "none_of_above":false}]);
    send_prompt(
        &mut acp,
        22,
        &parent,
        &format!(
            "/session-probe {}",
            json!({"action":"answer", "name":"reopened", "request_id":"expired-request", "answers":answers})
        ),
    );
    assert!(
        acp.response(22)["error"]
            .to_string()
            .contains("no longer pending")
    );
    let pending = session_probe(
        &mut acp,
        23,
        &parent,
        &json!({"action":"snapshot", "name":"reopened"}),
    );
    assert_eq!(pending["user_request"]["id"], question_id);
    session_probe(
        &mut acp,
        24,
        &parent,
        &json!({"action":"answer", "name":"reopened", "request_id":question_id, "answers":answers}),
    );
    let answered = provider.request();
    assert!(answered.body["messages"].to_string().contains("Jasmine"));
    answered.respond(&text_completion("Jasmine selected"));
    session_probe(
        &mut acp,
        25,
        &parent,
        &json!({"action":"wait", "name":"reopened", "request_id":asking["accepted"]}),
    );
    // Explicit close retires the shared incarnation, including retained plugin
    // owners. Resume opens its durable history with fresh frontend capabilities.
    for (base, marker) in [(100, "first-client"), (110, "second-client")] {
        acp.send(base, "session/resume", json!({"sessionId":child, "cwd":child_cwd, "mcpServers":[stdio_mcp_descriptor(marker)]}));
        assert!(acp.response(base).get("result").is_some());
        acp.matching(|message| {
            message["params"]["sessionId"] == child
                && message["params"]["update"]["sessionUpdate"] == "available_commands_update"
        });
        let retained = format!("client-owner-{base}");
        session_probe(
            &mut acp,
            base + 3,
            &parent,
            &json!({"action":"open", "name":retained, "id":child}),
        );
        send_prompt(
            &mut acp,
            base + 1,
            &child,
            "Use this frontend's terminal and MCP server",
        );
        provider.request().respond(&tool_completion(
            "client-shell",
            "shell",
            json!({"action":"run", "command":"echo terminal fixture", "timeout_seconds":30}),
        ));
        complete_client_terminal(&mut acp, &child, marker);
        provider.request().respond(&tool_completion("client-mcp", "mcp", json!({"action":"call_tool", "server":"fixture", "tool":"fixture_echo", "arguments":{"text":"attached"}})));
        let next = provider.request();
        assert!(
            next.body["messages"]
                .to_string()
                .contains(&format!("mcp:attached:{marker}"))
        );
        next.respond(&text_completion(marker));
        assert_agent_chunk(&acp, &child, marker);
        assert_prompt_end_turn(&acp.response(base + 1), base + 1);
        acp.send(base + 2, "session/close", json!({"sessionId":child}));
        assert_empty_success(&acp.response(base + 2), base + 2);
        close::assert_retired_owner(&mut acp, base + 4, &parent, &retained);
        close::assert_retired_owner(&mut acp, base + 5, &parent, "reopened");
    }

    let stderr = acp.finish();
    assert!(
        !stderr.contains("session cleanup did not settle"),
        "{stderr}"
    );
}

#[path = "acp_cli/elicitation.rs"]
mod elicitation;
