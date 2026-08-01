use std::{
    cell::RefCell,
    collections::VecDeque,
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
    response: Sender<String>,
}

impl ProviderRequest {
    fn respond(self, body: &str) {
        self.response
            .send(body.to_string())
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
    write_http_response(&mut stream, "200 OK", "text/event-stream", &response);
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
    sandbox: tempfile::TempDir,
}

impl AcpProcess {
    fn start() -> Self {
        Self::start_with_provider("http://127.0.0.1:1/v1")
    }

    fn start_with_provider(base_url: &str) -> Self {
        let sandbox = tempfile::tempdir().expect("create ACP sandbox");
        let agent_dir = sandbox.path().join("agent");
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
                    "models": {"offline": {
                        "name": "Offline", "limit": {"context": 128000}, "input": ["text"]
                    }}
                }}
            })
            .to_string(),
        )
        .expect("write isolated provider metadata");
        let mut child = Command::new(env!("CARGO_BIN_EXE_mimir"))
            .arg("acp")
            .current_dir(sandbox.path())
            .env_clear()
            .env("HOME", sandbox.path())
            .env("MIMIR_CODING_AGENT_DIR", &agent_dir)
            .env("MIMIR_MODELS_PATH", sandbox.path().join("models.dev.json"))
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

    fn root(&self) -> &Path {
        self.sandbox.path()
    }

    fn cwd(&self, name: &str) -> PathBuf {
        let cwd = self.root().join(name);
        fs::create_dir_all(&cwd).expect("create session cwd");
        cwd.canonicalize().expect("canonical session cwd")
    }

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
        let line = self
            .stdout
            .recv_timeout(IO_DEADLINE)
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

    fn request(&self, method: &str) -> Value {
        self.matching(|message| {
            message.get("method").and_then(Value::as_str) == Some(method)
                && message.get("id").is_some()
        })
    }

    fn respond(&mut self, request: &Value, result: Value) {
        self.send_raw(
            &json!({"jsonrpc": "2.0", "id": request["id"], "result": result}).to_string(),
        );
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
    acp.send(id, "session/new", json!({"cwd": cwd, "mcpServers": []}));
    let response = acp.response(id);
    assert!(response["result"]["configOptions"].is_array());
    response["result"]["sessionId"]
        .as_str()
        .expect("new session id")
        .to_string()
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
            "type": "session", "version": 7, "id": id,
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
        json!({"audio": false, "embeddedContext": false, "image": false})
    );
    assert_eq!(
        result["agentCapabilities"]["mcpCapabilities"],
        json!({"http": false, "sse": false})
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
    acp.send(6, "session/close", json!({"sessionId": session_id}));
    assert_empty_success(&acp.response(6), 6);

    acp.send(7, "session/resume", lifecycle_params(&session_id, &cwd));
    let resumed = acp.response(7);
    assert!(
        resumed["result"]["configOptions"].is_array(),
        "session/resume response: {resumed}"
    );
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
    for (kind, text) in [
        ("user_message_chunk", "saved user"),
        ("agent_message_chunk", "saved agent"),
    ] {
        assert_eq!(
            acp.recv(),
            json!({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {
                    "sessionId": "durable-replay",
                    "update": {
                        "sessionUpdate": kind,
                        "content": {"type": "text", "text": text},
                    },
                },
            })
        );
    }
    assert!(acp.response(2)["result"]["configOptions"].is_array());
    acp.send(3, "session/close", json!({"sessionId": "durable-replay"}));
    assert_empty_success(&acp.response(3), 3);

    acp.send(
        4,
        "session/resume",
        lifecycle_params("durable-replay", &cwd),
    );
    assert!(acp.response(4)["result"]["configOptions"].is_array());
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
        duplicate["error"]["data"],
        "session is already active on this connection"
    );

    acp.send(7, "session/close", json!({"sessionId": session_a}));
    assert_empty_success(&acp.response(7), 7);
    acp.send(8, "session/load", lifecycle_params(&session_a, &cwd_b));
    let wrong_cwd = acp.response(8);
    assert_eq!(wrong_cwd["error"]["code"], -32600);
    assert_eq!(
        wrong_cwd["error"]["data"],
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
        before_initialize["error"]["data"],
        "connection must be initialized first"
    );

    initialize(&mut acp, 2);
    acp.send(3, "initialize", json!({"protocolVersion": 1}));
    let duplicate_initialize = acp.response(3);
    assert_eq!(duplicate_initialize["error"]["code"], -32600);
    assert_eq!(
        duplicate_initialize["error"]["data"],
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
    assert_eq!(invalid["error"]["data"], "session cwd must be absolute");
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

    send_prompt(&mut acp, 4, &session_id, "hold this turn");
    let request = provider.request();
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
    request.respond(&text_completion("turn completed"));

    assert_agent_chunk(&acp, &session_id, "turn completed");
    assert_prompt_end_turn(&acp.response(4), 4);

    acp.send(
        6,
        "session/set_config_option",
        json!({"sessionId": session_id, "configId": "mimir.mode", "value": "mode-build"}),
    );
    assert_eq!(
        acp.response(6)["result"]["configOptions"][0]["currentValue"],
        "mode-build"
    );
    acp.finish();
}

#[test]
fn mutating_tool_round_trips_session_request_permission() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("permission-prompt");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    send_prompt(&mut acp, 3, &session_id, "create the fixture");
    provider.request().respond(&tool_completion(
        "call-create",
        "create",
        json!({"path": "approved.txt", "content": "approved by ACP\n"}),
    ));

    let permission = acp.request("session/request_permission");
    assert_eq!(permission["params"]["sessionId"], session_id);
    assert_eq!(
        permission["params"]["toolCall"]["toolCallId"],
        "call-create"
    );
    let options = permission["params"]["options"].as_array().unwrap();
    assert!(
        options
            .iter()
            .any(|option| option["optionId"] == "mimir.allow.once")
    );
    acp.respond(
        &permission,
        json!({"outcome": {"outcome": "selected", "optionId": "mimir.allow.once"}}),
    );

    let follow_up = provider.request();
    assert!(
        follow_up.body["messages"]
            .to_string()
            .contains("approved.txt")
    );
    follow_up.respond(&text_completion("created with permission"));

    assert_agent_chunk(&acp, &session_id, "created with permission");
    assert_prompt_end_turn(&acp.response(3), 3);
    assert_eq!(
        fs::read_to_string(cwd.join("approved.txt")).unwrap(),
        "approved by ACP\n"
    );
    acp.finish();
}

#[test]
fn cancelled_provider_prompt_returns_cancelled_and_session_is_reusable() {
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("cancel-reuse");
    initialize(&mut acp, 1);
    let session_id = new_session(&mut acp, 2, &cwd);

    send_prompt(&mut acp, 3, &session_id, "wait until cancelled");
    let cancelled_request = provider.request();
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

#[test]
fn client_supplied_stdio_mcp_is_connected_and_used_by_a_prompt() {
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
    let provider = ProviderServer::start();
    let mut acp = AcpProcess::start_with_provider(provider.base_url());
    let cwd = acp.cwd("stdio-mcp");
    initialize(&mut acp, 1);
    acp.send(
        2,
        "session/new",
        json!({
            "cwd": cwd,
            "mcpServers": [{
                "name": "fixture", "command": python,
                "args": [server_script],
                "env": [{"name": "MIMIR_TEST_MCP_MARKER", "value": "client-env"}]
            }]
        }),
    );
    let created = acp.response(2);
    let session_id = created["result"]["sessionId"].as_str().unwrap().to_string();

    send_prompt(&mut acp, 3, &session_id, "use the client MCP");
    provider.request().respond(&tool_completion(
        "call-mcp",
        "mcp",
        json!({
            "action": "call_tool", "server": "fixture", "tool": "fixture_echo",
            "arguments": {"text": "hello"}
        }),
    ));

    let permission = acp.request("session/request_permission");
    assert_eq!(permission["params"]["toolCall"]["toolCallId"], "call-mcp");
    acp.respond(
        &permission,
        json!({"outcome": {"outcome": "selected", "optionId": "mimir.allow.once"}}),
    );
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
    assert_prompt_end_turn(&acp.response(3), 3);
    acp.finish();
}
