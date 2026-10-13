//! Real connected HTTP lifetimes: failed DELETE and multiple bounded cleanup batches.
use super::*;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};

#[tokio::test]
async fn reconnect_failed_http_delete_is_terminal_and_shutdown_retains_lease() {
    let (controller, temp) = fixture();
    let peer = HttpPeer::start(Duration::ZERO, "500 Internal Server Error").await;
    install(&controller, temp.path(), &peer.url, 1).await;
    hold_lease(&controller, temp.path());
    let operation = id();
    let result = tokio::time::timeout(
        Duration::from_secs(2),
        controller.request_mcp_operation(
            operation.clone(),
            api::McpOperationKind::Reconnect,
            Some("server-0".into()),
        ),
    )
    .await
    .expect("failed DELETE must not deadlock the connection mutex")
    .unwrap();
    assert_eq!(result.status, api::McpOperationStatus::Failed);
    assert_eq!(
        controller.mcp_operation(&operation).unwrap().status,
        api::McpOperationStatus::Failed
    );
    assert!(!result.error.unwrap().contains(&peer.url));
    assert!(controller.host_operation.try_lock().is_ok());
    assert!(controller.mcp.try_management_guard().is_ok());
    let shutdown = tokio::time::timeout(Duration::from_secs(2), controller.shutdown())
        .await
        .expect("shutdown must join the failed cleanup, not hang behind reconnect");
    assert!(
        shutdown.is_err(),
        "failed DELETE cannot be clean retirement"
    );
    assert_lease_held(&controller, temp.path());
    assert_eq!(peer.completed.load(Ordering::Acquire), 1);
    assert_eq!(peer.started.load(Ordering::Acquire), 1);
}

#[tokio::test]
async fn shutdown_awaits_all_32_slow_http_cleanups_and_concurrent_retry() {
    let (controller, temp) = fixture();
    // Four batches at eight connections each exceed the former 15-second
    // aggregate timeout, while every DELETE succeeds within its own 5s deadline.
    let peer = HttpPeer::start(Duration::from_millis(4900), "200 OK").await;
    install(&controller, temp.path(), &peer.url, 32).await;
    hold_lease(&controller, temp.path());
    let first = controller.clone();
    let shutdown = tokio::spawn(async move { first.shutdown().await });
    tokio::time::timeout(Duration::from_secs(3), async {
        while peer.started.load(Ordering::Acquire) < 8 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(15_300)).await;
    let next = controller.clone();
    let retry = tokio::spawn(async move { next.shutdown().await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !shutdown.is_finished() && !retry.is_finished(),
        "neither initial shutdown nor retry may settle before every HTTP cleanup"
    );
    assert_eq!(peer.started.load(Ordering::Acquire), 32);
    assert_eq!(peer.completed.load(Ordering::Acquire), 24);
    assert_lease_held(&controller, temp.path());
    tokio::time::timeout(Duration::from_secs(10), async {
        shutdown.await.unwrap().unwrap();
        retry.await.unwrap().unwrap();
    })
    .await
    .expect("all per-server cleanup deadlines must settle shutdown");
    assert_eq!(peer.completed.load(Ordering::Acquire), 32);
    assert_eq!(peer.started.load(Ordering::Acquire), 32);
    assert!(controller.lease.lock().unwrap().is_none());
    assert!(
        mimir_memory::SessionLease::try_acquire(
            &temp.path().join("sessions"),
            &controller.session_id
        )
        .unwrap()
        .is_some(),
        "the real execution lease is released only after all cleanup is awaited"
    );
}

fn hold_lease(controller: &SessionController, temp: &std::path::Path) {
    controller.hold_lease(
        mimir_memory::SessionLease::try_acquire(&temp.join("sessions"), &controller.session_id)
            .unwrap()
            .unwrap(),
    );
}

fn assert_lease_held(controller: &SessionController, temp: &std::path::Path) {
    assert!(controller.lease.lock().unwrap().is_some());
    assert!(
        mimir_memory::SessionLease::try_acquire(&temp.join("sessions"), &controller.session_id)
            .unwrap()
            .is_none()
    );
}

async fn install(
    controller: &Arc<SessionController>,
    temp: &std::path::Path,
    url: &str,
    count: usize,
) {
    let servers = (0..count)
        .map(|index| {
            (
                format!("server-{index}"),
                json!({"transport":"http","url":url,"connectTimeoutMs":3000}),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    std::fs::write(
        temp.join("agent/mcp.json"),
        json!({"mcpServers":servers}).to_string(),
    )
    .unwrap();
    let applied = controller
        .request_mcp_operation(id(), api::McpOperationKind::Apply, None)
        .await
        .unwrap();
    assert_eq!(applied.status, api::McpOperationStatus::Completed);
    assert_eq!(
        mcp_config::inventory(controller).configured_tools as usize,
        count
    );
}

struct HttpPeer {
    url: String,
    started: Arc<AtomicUsize>,
    completed: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl HttpPeer {
    async fn start(delay: Duration, status: &'static str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let started = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));
        let counts = (started.clone(), completed.clone());
        let task = tokio::spawn(async move {
            let mut requests = tokio::task::JoinSet::new();
            loop {
                tokio::select! {
                    accepted = listener.accept() => {
                        let (stream, _) = accepted.unwrap();
                        let counts = counts.clone();
                        requests.spawn(serve(stream, delay, status, counts));
                    }
                    Some(result) = requests.join_next() => { result.unwrap(); }
                }
            }
        });
        Self {
            url,
            started,
            completed,
            task,
        }
    }
}

impl Drop for HttpPeer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve(
    mut socket: TcpStream,
    delay: Duration,
    delete_status: &str,
    counts: (Arc<AtomicUsize>, Arc<AtomicUsize>),
) {
    let mut bytes = Vec::new();
    let mut buffer = [0; 4096];
    let end = loop {
        let read = socket.read(&mut buffer).await.unwrap();
        if read == 0 {
            return;
        }
        bytes.extend_from_slice(&buffer[..read]);
        if let Some(end) = bytes.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
            break end + 4;
        }
    };
    let header = String::from_utf8(bytes[..end].to_vec()).unwrap();
    let length = header
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|length| length.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    while bytes.len() < end + length {
        let read = socket.read(&mut buffer).await.unwrap();
        if read == 0 {
            return;
        }
        bytes.extend_from_slice(&buffer[..read]);
    }
    let mut session = String::new();
    let (status, body) = if header.starts_with("DELETE ") {
        counts.0.fetch_add(1, Ordering::AcqRel);
        tokio::time::sleep(delay).await;
        counts.1.fetch_add(1, Ordering::AcqRel);
        (delete_status, String::new())
    } else if header.starts_with("POST ") {
        let request: Value = serde_json::from_slice(&bytes[end..end + length]).unwrap();
        if request.get("id").is_none() {
            ("202 Accepted", String::new())
        } else {
            let result = match request["method"].as_str().unwrap() {
                "initialize" => {
                    session = format!("Mcp-Session-Id: {}\r\n", id());
                    json!({"protocolVersion":"2025-03-26","capabilities":{"tools":{}},"serverInfo":{"name":"lifetime-fixture","version":"1"}})
                }
                "tools/list" => json!({"tools":[{"name":"echo","inputSchema":{"type":"object"}}]}),
                method => panic!("unexpected MCP method: {method}"),
            };
            (
                "200 OK",
                json!({"jsonrpc":"2.0","id":request["id"],"result":result}).to_string(),
            )
        }
    } else {
        ("405 Method Not Allowed", String::new())
    };
    let response = format!(
        "HTTP/1.1 {status}\r\n{session}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = socket.write_all(response.as_bytes()).await;
}
