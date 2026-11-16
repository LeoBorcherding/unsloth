mod guest;

use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex},
    time::Duration,
};

use mimir_plugin::session_control::{self as api, SessionControl};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

use crate::runtime::{RuntimeHost, SessionFrontend, controller::SessionController};
use tokio_util::sync::CancellationToken;

const SECRET: &str = "session-mcp-secret-should-not-leak";
const CHILD: &str = "MIMIR_MCP_ATTACHMENT_TEST_CHILD";

#[test]
fn session_mcp_attachments_are_isolated_and_transient() {
    if std::env::var_os(CHILD).is_none() {
        // Real create/open use the canonical saved-session root. Isolate HOME
        // in a subprocess rather than mutating the parallel test process.
        let temp = tempfile::tempdir().unwrap();
        let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(
            || std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target"),
            std::path::PathBuf::from,
        );
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "runtime::controller::plugin::mcp::tests::session_mcp_attachments_are_isolated_and_transient", "--nocapture"])
            .env_clear().env("HOME", temp.path()).env(CHILD, "1")
            .env("MIMIR_CODING_AGENT_DIR", temp.path().join("agent"))
            .env("CARGO_TARGET_DIR", target)
            .env("MIMIR_MODELS_PATH", temp.path().join("catalog.json"))
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .current_dir(temp.path()).output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!String::from_utf8_lossy(&output.stderr).contains(SECRET));
        return;
    }
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        tokio::time::timeout(Duration::from_mins(1), exercise())
            .await
            .unwrap();
    });
}

async fn exercise() {
    let cwd = std::env::current_dir().unwrap();
    let agent_dir = cwd.join("agent");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::write(
        agent_dir.join("settings.json"),
        r#"{"defaultProvider":"fixture","defaultModel":"offline"}"#,
    )
    .unwrap();
    std::fs::write(agent_dir.join("models.json"), json!({"providers":{"fixture":{
        "name":"Fixture", "baseUrl":"http://127.0.0.1:1/v1", "api":"openai-chat-completions", "auth":"none",
        "models":{"offline":{"name":"Offline","limit":{"context":128_000},"input":["text"]}}
    }}}).to_string()).unwrap();
    let fixture = HttpFixture::start().await;
    let configured =
        json!({"mcpServers":{"configured":{"transport":"http","url":fixture.url}}}).to_string();
    std::fs::write(agent_dir.join("mcp.json"), &configured).unwrap();
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&agent_dir),
        SessionFrontend::Headless,
    );
    let change = || api::ConfigurationChange {
        preserve_thinking: None,
        provider: None,
        model: None,
        reasoning: None,
        mode: None,
    };
    let first = runtime
        .create(cwd.display().to_string(), change(), None)
        .await
        .unwrap();
    let second = runtime
        .create(cwd.display().to_string(), change(), None)
        .await
        .unwrap();
    let first_id = first.state().await.unwrap().info.id;
    let second_id = second.state().await.unwrap().info.id;
    let first_controller = runtime.sessions.get(&first_id).unwrap().controller.clone();
    let second_controller = runtime.sessions.get(&second_id).unwrap().controller.clone();
    let reopened = runtime.open(first_id.clone(), None).await.unwrap();

    guest::retirement_joins_pending_admission(runtime.clone(), &first_id).await;

    let a = first
        .clone()
        .attach_mcp(
            vec![remote("alpha", &fixture.url)],
            CancellationToken::default(),
        )
        .await
        .unwrap()
        .expect("not cancelled");
    let b = reopened
        .clone()
        .attach_mcp(
            vec![remote("beta", &fixture.url)],
            CancellationToken::default(),
        )
        .await
        .unwrap()
        .expect("not cancelled");
    let c = second
        .clone()
        .attach_mcp(
            vec![remote("alpha", &fixture.url)],
            CancellationToken::default(),
        )
        .await
        .unwrap()
        .expect("not cancelled");
    assert_independent_access(&first_controller, &second_controller).await;

    assert_rejected_admissions(&first, &first_controller, &fixture).await;

    assert_owner_changes_preserve_grants(&first, &first_controller, &fixture).await;
    assert_settings_operations_preserve_grants(&first, &first_controller, &fixture).await;

    assert_cancelled_admission(&first, &first_controller).await;

    assert_isolated_close(a.as_ref(), &first_controller, &second_controller, &fixture).await;
    drop(b);
    wait_for(|| first_controller.mcp.configured_names() == BTreeSet::from(["configured".into()]))
        .await;
    assert_grant_retains_session(&runtime, first, reopened, &first_id, a, &fixture).await;

    assert_disk_reopen(&runtime, &first_id, &fixture).await;
    c.close().await.unwrap();
    second.release().await.unwrap();
    runtime.shutdown().await.unwrap();
    assert_eq!(
        std::fs::read_to_string(agent_dir.join("mcp.json")).unwrap(),
        configured
    );
    assert_files_redacted(&cwd);
}

async fn assert_independent_access(
    first_controller: &SessionController,
    second_controller: &SessionController,
) {
    assert_names(&first_controller.mcp, &["configured", "alpha", "beta"]);
    assert_names(&second_controller.mcp, &["configured", "alpha"]);
    assert!(
        first_controller
            .capabilities_dirty
            .load(std::sync::atomic::Ordering::Acquire)
    );
    assert!(
        first_controller
            .mcp
            .status()
            .iter()
            .filter(|s| s.name != "configured")
            .all(|s| s.state == crate::mcp::McpConnectionState::Connected)
    );

    let listed = gateway(&first_controller.mcp, "alpha", "list_tools").await;
    assert!(!listed.is_error, "{}", listed.content);
    assert!(listed.content.contains("echo"));
    let called = gateway(&second_controller.mcp, "alpha", "call_tool").await;
    assert!(!called.is_error, "{}", called.content);
    assert!(called.content.contains("fixture result"));
}

async fn assert_rejected_admissions(
    first: &Arc<dyn api::PluginSession>,
    first_controller: &SessionController,
    fixture: &HttpFixture,
) {
    for declarations in [
        vec![remote("gamma", &fixture.url), remote("alpha", &fixture.url)],
        vec![remote("configured", &fixture.url)],
        vec![
            remote("duplicate", &fixture.url),
            remote("duplicate", &fixture.url),
        ],
        vec![remote("invalid", "http://user:password@localhost/")],
        vec![api::McpServer {
            name: "relative".into(),
            transport: api::McpTransport::Stdio(api::McpStdio {
                command: "relative-executable".into(),
                args: vec![],
                env: vec![],
            }),
        }],
    ] {
        let error = first
            .clone()
            .attach_mcp(declarations, CancellationToken::default())
            .await
            .err()
            .expect("invalid/conflicting attachment")
            .message();
        assert_redacted(&error, &fixture.url);
        assert_names(&first_controller.mcp, &["configured", "alpha", "beta"]);
    }
    let unavailable = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let unavailable_url = format!(
        "http://{}/mcp?token={SECRET}",
        unavailable.local_addr().unwrap()
    );
    drop(unavailable);
    let error = first
        .clone()
        .attach_mcp(
            vec![
                remote("staged", &fixture.url),
                remote("unavailable", &unavailable_url),
            ],
            CancellationToken::default(),
        )
        .await
        .err()
        .expect("connection failure")
        .message();
    assert_redacted(&error, &unavailable_url);
    assert_names(&first_controller.mcp, &["configured", "alpha", "beta"]);
    let snapshot = format!("{:?}", first.state().await.unwrap());
    assert_redacted(&snapshot, &fixture.url);
    assert_redacted(
        &format!("{:?}", first_controller.mcp.status()),
        &fixture.url,
    );
    assert!(
        fixture
            .headers
            .lock()
            .unwrap()
            .iter()
            .any(|header| header.contains(SECRET)),
        "authorization reached the real HTTP server"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "the shared scenario keeps every settings operation and its grant assertions together"
)]
async fn assert_settings_operations_preserve_grants(
    session: &Arc<dyn api::PluginSession>,
    controller: &SessionController,
    fixture: &HttpFixture,
) {
    let path = controller
        .runtime
        .config_store()
        .agent_dir()
        .join("mcp.json");
    let original = std::fs::read_to_string(&path).unwrap();
    let operation = || uuid::Uuid::new_v4().to_string();
    let applied = session.mcp_apply(operation()).await.unwrap();
    assert_eq!(applied.status, api::McpOperationStatus::Completed);
    assert_eq!(
        applied.configured_tools, 1,
        "native discovery counts only configured tools"
    );
    assert_eq!(
        applied.applied_revision.as_deref(),
        Some(applied.saved_revision.as_str())
    );
    let headers = fixture.headers.lock().unwrap().len();
    let transient = session
        .mcp_reconnect(operation(), Some("alpha".into()))
        .await
        .unwrap();
    assert_eq!(transient.status, api::McpOperationStatus::Failed);
    assert_eq!(
        headers,
        fixture.headers.lock().unwrap().len(),
        "configured reconnect never touches a transient transport"
    );
    let deletes = || {
        fixture
            .headers
            .lock()
            .unwrap()
            .iter()
            .filter(|header| header.starts_with("DELETE "))
            .count()
    };
    let previous = deletes();
    let reconnected = session.mcp_reconnect(operation(), None).await.unwrap();
    assert_eq!(reconnected.status, api::McpOperationStatus::Completed);
    assert_eq!(reconnected.configured_tools, 1);
    assert_eq!(
        deletes(),
        previous + 1,
        "only the configured connection was retired/reconnected"
    );
    assert!(
        !gateway(&controller.mcp, "alpha", "call_tool")
            .await
            .is_error
    );
    assert!(!gateway(&controller.mcp, "beta", "call_tool").await.is_error);

    let mut conflict: Value = serde_json::from_str(&original).unwrap();
    conflict["mcpServers"]["alpha"] = json!({"transport":"http","url":fixture.url});
    std::fs::write(&path, conflict.to_string()).unwrap();
    let failed_id = operation();
    let failed = session.mcp_apply(failed_id.clone()).await.unwrap();
    assert_eq!(failed.status, api::McpOperationStatus::Failed);
    assert_eq!(
        session
            .mcp_inspect_operation(failed_id)
            .unwrap()
            .operation
            .unwrap()
            .status,
        api::McpOperationStatus::Failed
    );
    assert_names(&controller.mcp, &["configured", "alpha", "beta"]);
    assert!(
        session
            .mcp_inventory()
            .unwrap()
            .live
            .iter()
            .any(|row| row.name == "alpha"
                && row.ownership == api::McpOwnership::Attachment
                && row.status.as_ref().unwrap().connected)
    );
    assert_redacted(failed.error.as_deref().unwrap(), &fixture.url);

    let unavailable = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://{}/mcp?secret={SECRET}",
        unavailable.local_addr().unwrap()
    );
    drop(unavailable);
    let mut partial: Value = serde_json::from_str(&original).unwrap();
    partial["mcpServers"]["unavailable"] =
        json!({"transport":"http","url":url,"connectTimeoutMs":300});
    std::fs::write(&path, partial.to_string()).unwrap();
    let failed = session.mcp_apply(operation()).await.unwrap();
    assert_eq!(failed.status, api::McpOperationStatus::Failed);
    assert_eq!(failed.configured_tools, 1);
    assert_eq!(
        failed.applied_revision.as_deref(),
        Some(failed.saved_revision.as_str()),
        "installed definitions are distinct from connection success"
    );
    let live = session.mcp_inventory().unwrap();
    assert!(live.live.iter().any(|row| row.name == "unavailable"
        && !row.pending_apply
        && !row.status.as_ref().unwrap().connected));
    let reconnect = session.mcp_reconnect(operation(), None).await.unwrap();
    assert_eq!(reconnect.status, api::McpOperationStatus::Failed);
    assert_eq!(reconnect.configured_tools, 1);
    assert!(
        !gateway(&controller.mcp, "alpha", "call_tool")
            .await
            .is_error
    );
    assert_redacted(reconnect.error.as_deref().unwrap(), &url);
    std::fs::write(&path, &original).unwrap();
    assert_eq!(
        session.mcp_apply(operation()).await.unwrap().status,
        api::McpOperationStatus::Completed
    );
    assert_names(&controller.mcp, &["configured", "alpha", "beta"]);
    assert_eq!(std::fs::read_to_string(path).unwrap(), original);
}

async fn assert_owner_changes_preserve_grants(
    session: &Arc<dyn api::PluginSession>,
    controller: &SessionController,
    fixture: &HttpFixture,
) {
    let attachment = session
        .clone()
        .attach_mcp(
            vec![remote("frontend", &fixture.url)],
            CancellationToken::new(),
        )
        .await
        .unwrap()
        .expect("not cancelled");
    assert_names(
        &controller.mcp,
        &["configured", "alpha", "beta", "frontend"],
    );
    attachment.close().await.unwrap();
    let warnings = controller.mcp.reload().await;
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_names(&controller.mcp, &["configured", "alpha", "beta"]);
    let conflict = session
        .clone()
        .attach_mcp(
            vec![remote("alpha", &fixture.url)],
            CancellationToken::new(),
        )
        .await;
    assert!(conflict.is_err());
    assert_names(&controller.mcp, &["configured", "alpha", "beta"]);
}

async fn assert_cancelled_admission(
    first: &Arc<dyn api::PluginSession>,
    first_controller: &SessionController,
) {
    // A cancelled admission closes the real pending HTTP initialize and never
    // leaves staged declarations behind, while other owners remain callable.
    let hung = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hung_url = format!("http://{}/mcp", hung.local_addr().unwrap());
    let peer_closed = tokio::spawn(async move {
        let (mut socket, _) = mimir_test_support::accept_request(&hung).await;
        let mut bytes = [0_u8; 4096];
        while socket.read(&mut bytes).await.unwrap_or(0) != 0 {}
    });
    assert!(
        tokio::time::timeout(
            Duration::from_millis(100),
            first.clone().attach_mcp(
                vec![remote("pending", &hung_url)],
                CancellationToken::default()
            )
        )
        .await
        .is_err()
    );
    tokio::time::timeout(Duration::from_secs(5), peer_closed)
        .await
        .unwrap()
        .unwrap();
    assert_names(&first_controller.mcp, &["configured", "alpha", "beta"]);
}

async fn assert_isolated_close(
    a: &dyn api::PluginMcpAttachment,
    first_controller: &SessionController,
    second_controller: &SessionController,
    fixture: &HttpFixture,
) {
    first_controller
        .capabilities_dirty
        .store(false, std::sync::atomic::Ordering::Release);
    let deletions = || {
        fixture
            .headers
            .lock()
            .unwrap()
            .iter()
            .filter(|header| header.starts_with("DELETE "))
            .count()
    };
    let before_close = deletions();
    a.close().await.unwrap();
    a.close().await.unwrap();
    assert_eq!(
        deletions(),
        before_close + 1,
        "close sends exactly one protocol cleanup"
    );
    assert!(
        first_controller
            .capabilities_dirty
            .load(std::sync::atomic::Ordering::Acquire)
    );
    assert_names(&first_controller.mcp, &["configured", "beta"]);
    assert!(
        gateway(&first_controller.mcp, "alpha", "call_tool")
            .await
            .is_error
    );
    assert!(
        !gateway(&first_controller.mcp, "beta", "call_tool")
            .await
            .is_error
    );
    assert!(
        !gateway(&second_controller.mcp, "alpha", "call_tool")
            .await
            .is_error
    );
    assert_names(&second_controller.mcp, &["configured", "alpha"]);
}

async fn assert_grant_retains_session(
    runtime: &RuntimeHost,
    first: Arc<dyn api::PluginSession>,
    reopened: Arc<dyn api::PluginSession>,
    first_id: &str,
    a: Arc<dyn api::PluginMcpAttachment>,
    fixture: &HttpFixture,
) {
    let first_controller = runtime.sessions.get(first_id).unwrap().controller.clone();
    // Closing an already closed grant cannot remove a newly admitted same name.
    let replacement = first
        .clone()
        .attach_mcp(
            vec![remote("alpha", &fixture.url)],
            CancellationToken::default(),
        )
        .await
        .unwrap()
        .expect("not cancelled");
    drop(a);
    assert_names(&first_controller.mcp, &["configured", "alpha"]);
    first.release().await.unwrap();
    reopened.release().await.unwrap();
    assert!(
        runtime.sessions.get(first_id).is_some(),
        "grant retains session"
    );
    replacement.close().await.unwrap();
    assert!(runtime.sessions.get(first_id).is_none());
}

async fn assert_disk_reopen(runtime: &RuntimeHost, first_id: &str, fixture: &HttpFixture) {
    // Reopen from disk, not just the live registry, and attach again.
    let restored = runtime.open(first_id.to_string(), None).await.unwrap();
    let restored_controller = runtime.sessions.get(first_id).unwrap().controller.clone();
    assert_names(&restored_controller.mcp, &["configured"]);
    let restored_grant = restored
        .clone()
        .attach_mcp(
            vec![remote("restored", &fixture.url)],
            CancellationToken::default(),
        )
        .await
        .unwrap()
        .expect("not cancelled");
    assert_names(&restored_controller.mcp, &["configured", "restored"]);
    restored_grant.close().await.unwrap();
    restored.release().await.unwrap();
}

async fn gateway(
    runtime: &crate::mcp::McpRuntime,
    server: &str,
    action: &str,
) -> mimir_tools::ToolResult {
    use mimir_tools::Tool as _;
    let context = mimir_tools::ToolContext {
        working_dir: std::env::current_dir().unwrap(),
        session_id: "mcp-fixture".into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,
        invocation_deadline: None,
        session_mode: mimir_agent::SessionMode::Build,
        tool_runtime: mimir_tools::ToolRuntimeState::default(),
        extensions: mimir_tools::Extensions::default(),
    };
    context
        .extensions
        .insert(crate::mcp::McpToolAccess::all(false));
    crate::mcp::McpTool::new(runtime.clone())
        .execute(
            json!({"action":action,"server":server,"tool":"echo","arguments":{}}),
            &context,
        )
        .await
}

fn remote(name: &str, url: &str) -> api::McpServer {
    api::McpServer {
        name: name.into(),
        transport: api::McpTransport::Http(api::McpRemote {
            url: url.into(),
            headers: vec![("Authorization".into(), format!("Bearer {SECRET}"))],
        }),
    }
}

fn assert_names(runtime: &crate::mcp::McpRuntime, names: &[&str]) {
    assert_eq!(
        runtime.standalone_names(),
        BTreeSet::from(["configured".to_string()]),
        "SDK grants must not duplicate plugins in the standalone MCP splash section"
    );
    assert_eq!(
        runtime.configured_names(),
        names.iter().map(|name| (*name).to_string()).collect()
    );
}
fn assert_redacted(value: &str, url: &str) {
    assert!(!value.contains(SECRET));
    assert!(!value.contains(url));
    assert!(!value.contains("Authorization"));
}
fn assert_files_redacted(path: &std::path::Path) {
    for entry in std::fs::read_dir(path).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            assert_files_redacted(&path);
        } else {
            assert!(!String::from_utf8_lossy(&std::fs::read(path).unwrap()).contains(SECRET));
        }
    }
}
async fn wait_for(mut condition: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

struct HttpFixture {
    url: String,
    headers: Arc<Mutex<Vec<String>>>,
    task: tokio::task::JoinHandle<()>,
}
impl HttpFixture {
    async fn start() -> Self {
        Self::with_cleanup(None).await
    }

    async fn with_cleanup(cleanup: Option<Arc<guest::Cleanup>>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let headers = Arc::new(Mutex::new(Vec::new()));
        let received = headers.clone();
        let task = tokio::spawn(async move {
            let mut clients = tokio::task::JoinSet::new();
            loop {
                tokio::select! {
                    result = listener.accept() => {
                        let (stream, _) = result.unwrap();
                        let received = received.clone();
                        let cleanup = cleanup.clone();
                        clients.spawn(async move { serve(stream, received, cleanup).await });
                    }
                    Some(result) = clients.join_next() => { result.unwrap(); }
                }
            }
        });
        Self { url, headers, task }
    }
}
impl Drop for HttpFixture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve(
    mut stream: tokio::net::TcpStream,
    received: Arc<Mutex<Vec<String>>>,
    cleanup: Option<Arc<guest::Cleanup>>,
) {
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 4096];
    let header_end = loop {
        let read = stream.read(&mut buffer).await.unwrap();
        if read == 0 {
            return;
        }
        bytes.extend_from_slice(&buffer[..read]);
        if let Some(end) = bytes.windows(4).position(|v| v == b"\r\n\r\n") {
            break end + 4;
        }
        assert!(bytes.len() < 65536);
    };
    let header = String::from_utf8_lossy(&bytes[..header_end]).to_string();
    received.lock().unwrap().push(header.clone());
    let length = header
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|v| v.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    while bytes.len() < header_end + length {
        let read = stream.read(&mut buffer).await.unwrap();
        if read == 0 {
            return;
        }
        bytes.extend_from_slice(&buffer[..read]);
    }
    let (status, body) = if header.starts_with("POST ") {
        let request: Value =
            serde_json::from_slice(&bytes[header_end..header_end + length]).unwrap();
        if request.get("id").is_none() {
            ("202 Accepted", String::new())
        } else {
            let result = match request["method"].as_str().unwrap() {
                "initialize" => {
                    json!({"protocolVersion":"2025-03-26", "capabilities":{"tools":{}}, "serverInfo":{"name":"fixture","version":"1"}})
                }
                "tools/list" => json!({"tools":[{"name":"echo","inputSchema":{"type":"object"}}]}),
                "tools/call" => json!({"content":[{"type":"text","text":"fixture result"}]}),
                method => panic!("unexpected MCP method: {method}"),
            };
            (
                "200 OK",
                json!({"jsonrpc":"2.0","id":request["id"],"result":result}).to_string(),
            )
        }
    } else if header.starts_with("DELETE ") {
        let fail = if let Some(cleanup) = cleanup {
            cleanup.started.notify_one();
            cleanup.release.notified().await;
            cleanup.fail
        } else {
            false
        };
        (
            if fail {
                "500 Internal Server Error"
            } else {
                "200 OK"
            },
            String::new(),
        )
    } else {
        ("405 Method Not Allowed", String::new())
    };
    let session_header = if body.contains("\"protocolVersion\"") {
        format!("Mcp-Session-Id: {}\r\n", mimir_memory::new_session_id())
    } else {
        String::new()
    };
    let response = format!(
        "HTTP/1.1 {status}\r\n{session_header}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes()).await;
}
