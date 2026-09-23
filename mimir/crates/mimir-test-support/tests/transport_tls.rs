use std::net::Ipv4Addr;

use mimir_test_support::{RecordingServer, TransportOptions};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};
use tokio_tungstenite::{connect_async, tungstenite::client::IntoClientRequest};

struct RejectingTlsPeer {
    endpoint: String,
    task: tokio::task::JoinHandle<[u8; 5]>,
}

impl RejectingTlsPeer {
    async fn start() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
            let mut record_header = [0; 5];
            stream.read_exact(&mut record_header).await.unwrap();
            stream
                .write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
            record_header
        });
        Self {
            endpoint: format!("https://{address}"),
            task,
        }
    }

    async fn finish(self) {
        let record_header = self.task.await.unwrap();
        assert_eq!(record_header[0], 22, "expected a TLS handshake record");
        assert_eq!(record_header[1..3], [3, 1], "expected a TLS record version");
    }
}

#[tokio::test]
async fn recorder_installs_crypto_provider_before_https_and_wss_handshakes() {
    // This integration-test executable intentionally links both backends: reqwest enables
    // aws-lc-rs while the workspace-selected process provider is ring.
    let _ = rustls::crypto::aws_lc_rs::default_provider();
    let _ = rustls::crypto::ring::default_provider();
    assert!(rustls::crypto::CryptoProvider::get_default().is_none());

    let directory = tempfile::tempdir().unwrap();
    let https_peer = RejectingTlsPeer::start().await;
    let recorder = RecordingServer::start(
        &https_peer.endpoint,
        directory.path().join("https.json"),
        TransportOptions::default(),
    )
    .await
    .unwrap();
    assert!(rustls::crypto::CryptoProvider::get_default().is_some());

    let response = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        reqwest::Client::new()
            .post(format!("{}/probe", recorder.endpoint()))
            .body("probe")
            .send(),
    )
    .await
    .expect("HTTPS forwarding must not hang after TLS initialization")
    .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::BAD_GATEWAY);
    let error = recorder.finish().await.unwrap_err().to_string();
    assert!(!error.contains("CryptoProvider"), "{error}");
    https_peer.finish().await;

    let wss_peer = RejectingTlsPeer::start().await;
    let recorder = RecordingServer::start(
        &wss_peer.endpoint,
        directory.path().join("wss.json"),
        TransportOptions::default(),
    )
    .await
    .unwrap();
    let request = format!("{}/socket", recorder.endpoint()).replace("http://", "ws://");
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        connect_async(request.into_client_request().unwrap()),
    )
    .await
    .expect("WSS forwarding must not hang after TLS initialization");
    assert!(result.is_err());
    let error = recorder.finish().await.unwrap_err().to_string();
    assert!(!error.contains("CryptoProvider"), "{error}");
    wss_peer.finish().await;
}
