use std::{collections::BTreeMap, sync::Arc, time::Duration};

use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};
use tokio_util::sync::CancellationToken;

use super::super::{ServerConfig, ServerState, TransportConfig};

fn server(url: String) -> Arc<ServerState> {
    Arc::new(ServerState::new(
        "fixture".into(),
        ServerConfig {
            transport: TransportConfig::Http {
                url,
                headers: BTreeMap::from([("X-Api-Key".into(), "transient-secret".into())]),
            },
            connect_timeout: Duration::from_secs(3),
            request_timeout: Duration::from_secs(3),
            serialize_requests: false,
        },
    ))
}

/// Reads one request; `None` when the client closes a connection unused.
async fn request(stream: &mut TcpStream) -> Option<(String, Value)> {
    let mut data = Vec::new();
    let mut buf = [0; 4096];
    let end = loop {
        let n = stream.read(&mut buf).await.unwrap();
        if n == 0 && data.is_empty() {
            return None;
        }
        assert_ne!(n, 0);
        data.extend_from_slice(&buf[..n]);
        if let Some(end) = data.windows(4).position(|b| b == b"\r\n\r\n") {
            break end + 4;
        }
    };
    let header = String::from_utf8(data[..end].to_vec()).unwrap();
    let len = header
        .lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|s| s.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    while data.len() < end + len {
        let n = stream.read(&mut buf).await.unwrap();
        assert_ne!(n, 0);
        data.extend_from_slice(&buf[..n]);
    }
    let body = if len == 0 {
        Value::Null
    } else {
        serde_json::from_slice(&data[end..end + len]).unwrap()
    };
    Some((header, body))
}

async fn respond(stream: &mut TcpStream, status: &str, headers: &str, body: &str) {
    stream.write_all(format!("HTTP/1.1 {status}\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
}

#[tokio::test]
async fn http_redirect_never_sends_credentials_to_second_origin() {
    for status in ["307 Temporary Redirect", "308 Permanent Redirect"] {
        let origin = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let sink = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination = sink.local_addr().unwrap();
        let state = server(format!("http://{}/mcp", origin.local_addr().unwrap()));
        let redirect = tokio::spawn(async move {
            loop {
                let (mut socket, _) = origin.accept().await.unwrap();
                let Some((header, _)) = request(&mut socket).await else {
                    continue;
                };
                if !header.starts_with("POST ") {
                    respond(&mut socket, "404 Not Found", "", "").await; // local probe
                    continue;
                }
                assert!(header.contains("transient-secret"));
                respond(
                    &mut socket,
                    status,
                    &format!("Location: http://{destination}/stolen\r\n"),
                    "",
                )
                .await;
                return;
            }
        });
        // Local port probes may also reach the sink; only a redirected request
        // (the `/stolen` path or the credential) counts as contact.
        let received = tokio::spawn(async move {
            let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
            while let Ok(accepted) = tokio::time::timeout_at(deadline, sink.accept()).await {
                let (mut socket, _) = accepted.expect("listener failed");
                if let Ok(Some((header, _))) =
                    tokio::time::timeout_at(deadline, request(&mut socket)).await
                {
                    respond(&mut socket, "400 Bad Request", "", "").await;
                    if header.contains("/stolen") || header.contains("transient-secret") {
                        return Some(header);
                    }
                }
            }
            None
        });
        assert!(
            state
                .connect_with_deadline(&CancellationToken::new(), None, true)
                .await
                .is_err()
        );
        redirect.await.unwrap();
        assert!(
            received.await.unwrap().is_none(),
            "redirect contacted second origin with credentials ({status})"
        );
    }
}

#[tokio::test]
async fn http_failed_initialized_notification_deletes_session_once() {
    interrupted_handshake(false).await;
}

#[tokio::test]
async fn http_cancelled_initialized_notification_deletes_session_once() {
    interrupted_handshake(true).await;
}

async fn interrupted_handshake(hang: bool) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let state = server(format!("http://{}/mcp", listener.local_addr().unwrap()));
    let cancel = CancellationToken::new();
    let cancel_peer = cancel.clone();
    let (seen, mut requests) = tokio::sync::mpsc::unbounded_channel::<(String, Value)>();
    // What the client did with the connection its cancelled request hung on.
    let (abandoned, mut abandonment) = tokio::sync::mpsc::unbounded_channel();
    // Serve every connection concurrently so connection order and unused
    // pooled connections cannot fail the test; responses depend on the request.
    let peer = tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            let seen = seen.clone();
            let cancel_peer = cancel_peer.clone();
            let abandoned = abandoned.clone();
            tokio::spawn(async move {
                let Some((header, body)) = request(&mut socket).await else {
                    return;
                };
                if header.starts_with("HEAD ") {
                    respond(&mut socket, "404 Not Found", "", "").await; // local probe
                    return;
                }
                seen.send((header.clone(), body.clone())).unwrap();
                if header.starts_with("DELETE ") {
                    respond(&mut socket, "200 OK", "", "").await;
                } else if body["method"] == "initialize" {
                    let body = json!({"jsonrpc":"2.0", "id":body["id"], "result":{"protocolVersion":"2025-03-26", "capabilities":{}, "serverInfo":{"name":"fixture","version":"1"}}}).to_string();
                    respond(
                        &mut socket,
                        "200 OK",
                        "Mcp-Session-Id: issued-session\r\n",
                        &body,
                    )
                    .await;
                } else if body["method"] != "notifications/initialized" {
                    respond(&mut socket, "404 Not Found", "", "").await; // local probe
                } else if hang {
                    cancel_peer.cancel();
                    let mut byte = [0];
                    let _ = abandoned.send(socket.read(&mut byte).await.ok());
                } else {
                    respond(&mut socket, "500 Internal Server Error", "", "").await;
                }
            });
        }
    });
    assert!(
        state
            .connect_with_deadline(&cancel, None, true)
            .await
            .is_err()
    );

    if hang {
        let closed = tokio::time::timeout(Duration::from_secs(2), abandonment.recv())
            .await
            .expect("cancel must drop the stalled request");
        assert_eq!(closed, Some(Some(0)), "the stalled connection closes");
    }

    let mut received = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while !received
        .iter()
        .any(|(header, _): &(String, Value)| header.starts_with("DELETE "))
    {
        let next = tokio::time::timeout_at(deadline, requests.recv())
            .await
            .expect("issued session must be deleted even before main loop");
        received.push(next.unwrap());
    }
    // Let a duplicate DELETE, if any, arrive before counting.
    tokio::time::sleep(Duration::from_millis(200)).await;
    while let Ok(next) = requests.try_recv() {
        received.push(next);
    }
    peer.abort();

    let notification = received
        .iter()
        .find(|(_, body)| body["method"] == "notifications/initialized")
        .expect("initialized notification");
    assert!(notification.0.contains("issued-session"));
    let deletes = received
        .iter()
        .filter(|(header, _)| header.starts_with("DELETE "))
        .collect::<Vec<_>>();
    assert_eq!(
        deletes.len(),
        1,
        "must delete the issued session exactly once"
    );
    let delete = &deletes[0].0;
    assert!(delete.contains("issued-session"));
    assert!(
        delete
            .to_ascii_lowercase()
            .contains("mcp-protocol-version: 2025-03-26")
    );
}
