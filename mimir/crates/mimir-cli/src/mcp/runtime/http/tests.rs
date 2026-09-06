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

async fn request(stream: &mut TcpStream) -> (String, Value) {
    let mut data = Vec::new();
    let mut buf = [0; 4096];
    let end = loop {
        let n = stream.read(&mut buf).await.unwrap();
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
    (header, body)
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
            let (mut socket, _) = origin.accept().await.unwrap();
            let (header, _) = request(&mut socket).await;
            assert!(header.contains("transient-secret"));
            respond(
                &mut socket,
                status,
                &format!("Location: http://{destination}/stolen\r\n"),
                "",
            )
            .await;
        });
        let received = tokio::spawn(async move {
            match tokio::time::timeout(Duration::from_millis(500), sink.accept()).await {
                Ok(Ok((mut socket, _))) => {
                    let (header, _) = request(&mut socket).await;
                    respond(&mut socket, "400 Bad Request", "", "").await;
                    Some(header)
                }
                Err(_) => None,
                _ => panic!("listener failed"),
            }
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
    let peer = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let (_, init) = request(&mut socket).await;
        let body = json!({"jsonrpc":"2.0", "id":init["id"], "result":{"protocolVersion":"2025-03-26", "capabilities":{}, "serverInfo":{"name":"fixture","version":"1"}}}).to_string();
        respond(
            &mut socket,
            "200 OK",
            "Mcp-Session-Id: issued-session\r\n",
            &body,
        )
        .await;
        drop(socket);
        let (mut socket, _) = listener.accept().await.unwrap();
        let (headers, notification) = request(&mut socket).await;
        assert_eq!(notification["method"], "notifications/initialized");
        assert!(headers.contains("issued-session"));
        if hang {
            cancel_peer.cancel();
            let mut byte = [0];
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(2), socket.read(&mut byte))
                    .await
                    .unwrap()
                    .unwrap(),
                0
            );
        } else {
            respond(&mut socket, "500 Internal Server Error", "", "").await;
        }
        drop(socket);
        let (mut socket, _) = tokio::time::timeout(Duration::from_secs(2), listener.accept())
            .await
            .expect("issued session must be deleted even before main loop")
            .unwrap();
        let (header, _) = request(&mut socket).await;
        assert!(header.starts_with("DELETE "));
        assert!(header.contains("issued-session"));
        assert!(
            header
                .to_ascii_lowercase()
                .contains("mcp-protocol-version: 2025-03-26")
        );
        respond(&mut socket, "200 OK", "", "").await;
        drop(socket);
        assert!(
            tokio::time::timeout(Duration::from_millis(200), listener.accept())
                .await
                .is_err(),
            "must not send a second DELETE"
        );
    });
    let result = state.connect_with_deadline(&cancel, None, true).await;
    assert!(result.is_err());
    peer.await.unwrap();
}
