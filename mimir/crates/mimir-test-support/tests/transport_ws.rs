use futures::{SinkExt, StreamExt};
use http::HeaderValue;
use mimir_test_support::{RecordingServer, ReplayServer, TransportOptions};
use tokio::{net::TcpListener, sync::oneshot};
use tokio_tungstenite::{
    accept_async, accept_hdr_async, connect_async,
    tungstenite::{
        Message,
        client::IntoClientRequest,
        handshake::server::{ErrorResponse, Request, Response},
    },
};

struct WsUpstream {
    endpoint: String,
    stop: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

#[expect(
    clippy::result_large_err,
    reason = "tungstenite's handshake callback requires its concrete HTTP error response"
)]
fn handshake(request: &Request, response: Response) -> Result<Response, ErrorResponse> {
    if request.uri().path() == "/reject" {
        let mut error = ErrorResponse::new(Some("denied".into()));
        *error.status_mut() = http::StatusCode::UNAUTHORIZED;
        Err(error)
    } else {
        Ok(response)
    }
}

impl WsUpstream {
    async fn start() -> Self {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, mut stopped) = oneshot::channel();
        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut stopped => break,
                    accepted = listener.accept() => {
                        let (stream, _) = accepted.unwrap();
                        tokio::spawn(async move {
                            let accepted = accept_hdr_async(stream, handshake).await;
                            let Ok(mut socket) = accepted else {
                                return;
                            };
                            let first = socket.next().await.unwrap().unwrap();
                            assert_eq!(first.into_text().unwrap(), r#"{"input":"one","call_id":"call_abcdefghijklmnopqrstuvwxyz1"}"#);
                            socket.send(Message::Text(r#"{"id":"resp_abcdefghijklmnopqrstuvwxyz1","output":"one"}"#.into())).await.unwrap();
                            let continuation = socket.next().await.unwrap().unwrap();
                            assert_eq!(continuation.into_text().unwrap(), r#"{"previous_response_id":"resp_abcdefghijklmnopqrstuvwxyz1","input":"two"}"#);
                            socket.send(Message::Text(r#"{"id":"resp_abcdefghijklmnopqrstuvwxyz2","output":"two"}"#.into())).await.unwrap();
                            socket.close(None).await.unwrap();
                        });
                    }
                }
            }
        });
        Self {
            endpoint: format!("http://{address}"),
            stop: Some(stop),
            task,
        }
    }

    async fn stop(mut self) {
        let _ = self.stop.take().unwrap().send(());
        self.task.await.unwrap();
    }
}

fn ws_request(endpoint: &str, path: &str, request_id: &str) -> http::Request<()> {
    let mut request = format!("{}{path}", endpoint.replacen("http://", "ws://", 1))
        .into_client_request()
        .unwrap();
    request.headers_mut().insert(
        "x-mimir-cassette-lane",
        HeaderValue::from_static("test-root"),
    );
    request
        .headers_mut()
        .insert("session-id", HeaderValue::from_static("live-session"));
    request
        .headers_mut()
        .insert("thread-id", HeaderValue::from_static("live-session"));
    request.headers_mut().insert(
        "x-client-request-id",
        HeaderValue::from_str(request_id).unwrap(),
    );
    request
}

async fn run_dialogue(endpoint: &str, request_id: &str, replay: bool) {
    let (mut socket, _) = connect_async(ws_request(endpoint, "/ws", request_id))
        .await
        .unwrap();
    socket
        .send(Message::Text(
            r#"{"input":"one","call_id":"call_abcdefghijklmnopqrstuvwxyz1"}"#.into(),
        ))
        .await
        .unwrap();
    let first = socket.next().await.unwrap().unwrap().into_text().unwrap();
    if replay {
        assert!(first.contains("<provider-id:2@"));
    } else {
        assert!(first.contains("resp_abcdefghijklmnopqrstuvwxyz1"));
    }
    let response: serde_json::Value = serde_json::from_str(&first).unwrap();
    let response_id = response["id"].as_str().unwrap();
    socket
        .send(Message::Text(
            format!(r#"{{"previous_response_id":"{response_id}","input":"two"}}"#).into(),
        ))
        .await
        .unwrap();
    let second = socket.next().await.unwrap().unwrap().into_text().unwrap();
    assert!(second.contains("two"));
    assert!(socket.next().await.unwrap().unwrap().is_close());
}

#[derive(Clone, Copy)]
enum AbruptBehavior {
    ClientDisconnects,
    ServerEof,
    ServerReset,
}

struct AbruptWsUpstream {
    endpoint: String,
    task: tokio::task::JoinHandle<()>,
}

impl AbruptWsUpstream {
    async fn start(behavior: AbruptBehavior) -> Self {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (stream, _) = mimir_test_support::accept_request(&listener).await;
            let mut socket = accept_async(stream).await.unwrap();
            assert_eq!(
                socket.next().await.unwrap().unwrap().into_text().unwrap(),
                "hello"
            );
            socket.send(Message::Text("answer".into())).await.unwrap();
            match behavior {
                AbruptBehavior::ClientDisconnects => {
                    let _ = socket.next().await;
                }
                AbruptBehavior::ServerEof | AbruptBehavior::ServerReset => {
                    assert_eq!(
                        socket.next().await.unwrap().unwrap().into_text().unwrap(),
                        "done"
                    );
                    if matches!(behavior, AbruptBehavior::ServerReset) {
                        socket2::SockRef::from(&*socket.get_mut())
                            .set_linger(Some(std::time::Duration::ZERO))
                            .unwrap();
                    }
                    drop(socket);
                }
            }
        });
        Self {
            endpoint: format!("http://{address}"),
            task,
        }
    }

    async fn finish(self) {
        self.task.await.unwrap();
    }
}

async fn connect_abrupt(
    endpoint: &str,
    request_id: &str,
) -> tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>> {
    connect_async(ws_request(endpoint, "/abrupt", request_id))
        .await
        .unwrap()
        .0
}

async fn exchange_one(
    socket: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) {
    socket.send(Message::Text("hello".into())).await.unwrap();
    assert_eq!(
        socket.next().await.unwrap().unwrap().into_text().unwrap(),
        "answer"
    );
}

fn assert_disconnect(cassette: &serde_json::Value, direction: &str, outcome: &str) {
    let events = cassette["interactions"][0]["response"]["websocket"]
        .as_array()
        .unwrap();
    let terminal = events.last().unwrap();
    assert_eq!(terminal["direction"], direction);
    assert_eq!(terminal["message"]["type"], "disconnect");
    assert_eq!(terminal["message"]["data"], outcome);
}

#[tokio::test]
async fn records_and_replays_client_cancellation_strictly() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("client-reset.json");
    let upstream = AbruptWsUpstream::start(AbruptBehavior::ClientDisconnects).await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let mut socket = connect_abrupt(&recorder.endpoint(), "record-client-reset").await;
    exchange_one(&mut socket).await;
    drop(socket);
    tokio::time::timeout(std::time::Duration::from_secs(2), recorder.finish())
        .await
        .expect("client reset recording must settle")
        .unwrap();
    upstream.finish().await;

    let cassette: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&tape).await.unwrap()).unwrap();
    assert_disconnect(&cassette, "client", "eof");

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let mut socket = connect_abrupt(&replay.endpoint(), "replay-client-reset").await;
    exchange_one(&mut socket).await;
    drop(socket);
    replay.finish().await.unwrap();

    // Whether an abrupt close reads as EOF or a reset is socket timing, so a
    // recorded reset replays against a client that ends with EOF.
    let reset_tape = directory.path().join("reset-client-boundary.json");
    let mut reset_boundary = cassette.clone();
    let events = reset_boundary["interactions"][0]["response"]["websocket"]
        .as_array_mut()
        .unwrap();
    events.last_mut().unwrap()["message"]["data"] = "reset".into();
    tokio::fs::write(
        &reset_tape,
        serde_json::to_vec_pretty(&reset_boundary).unwrap(),
    )
    .await
    .unwrap();
    let replay = ReplayServer::start(&reset_tape, TransportOptions::default())
        .await
        .unwrap();
    let mut socket = connect_abrupt(&replay.endpoint(), "reset-client-boundary").await;
    exchange_one(&mut socket).await;
    drop(socket);
    replay.finish().await.unwrap();

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let mut socket = connect_abrupt(&replay.endpoint(), "extra-client-frame").await;
    exchange_one(&mut socket).await;
    socket.send(Message::Text("extra".into())).await.unwrap();
    drop(socket);
    let error = replay.finish().await.unwrap_err().to_string();
    assert!(
        error.contains("unexpected websocket client event"),
        "{error}"
    );

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let socket = connect_abrupt(&replay.endpoint(), "early-client-drop").await;
    drop(socket);
    assert!(replay.finish().await.is_err());
}

async fn record_and_replay_server_disconnect(
    behavior: AbruptBehavior,
    expected: &str,
    tape_name: &str,
) {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join(tape_name);
    let upstream = AbruptWsUpstream::start(behavior).await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let mut socket = connect_abrupt(&recorder.endpoint(), "record-server-disconnect").await;
    exchange_one(&mut socket).await;
    socket.send(Message::Text("done".into())).await.unwrap();
    match tokio::time::timeout(std::time::Duration::from_secs(2), socket.next())
        .await
        .expect("recorded server disconnect must reach the client")
    {
        None | Some(Err(_)) => {}
        Some(Ok(message)) => panic!("expected abrupt disconnect, got {message:?}"),
    }
    recorder.finish().await.unwrap();
    upstream.finish().await;

    let cassette: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&tape).await.unwrap()).unwrap();
    assert_disconnect(&cassette, "server", expected);

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let mut socket = connect_abrupt(&replay.endpoint(), "replay-server-disconnect").await;
    exchange_one(&mut socket).await;
    socket.send(Message::Text("done".into())).await.unwrap();
    match tokio::time::timeout(std::time::Duration::from_secs(2), socket.next())
        .await
        .expect("replayed server disconnect must reach the client")
    {
        None | Some(Err(_)) => {}
        Some(Ok(message)) => panic!("expected replayed disconnect, got {message:?}"),
    }
    replay.finish().await.unwrap();
}

#[tokio::test]
async fn records_and_replays_server_eof_boundary() {
    record_and_replay_server_disconnect(AbruptBehavior::ServerEof, "eof", "server-eof.json").await;
}

#[tokio::test]
async fn records_and_replays_server_reset_boundary() {
    record_and_replay_server_disconnect(AbruptBehavior::ServerReset, "reset", "server-reset.json")
        .await;
}

#[tokio::test]
async fn records_and_replays_websocket_continuation_and_rejected_handshake() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("websocket.json");
    let upstream = WsUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();

    run_dialogue(&recorder.endpoint(), "live-request", false).await;
    let rejected = connect_async(ws_request(&recorder.endpoint(), "/reject", "reject-live"))
        .await
        .unwrap_err();
    let response = match rejected {
        tokio_tungstenite::tungstenite::Error::Http(response) => response,
        other => panic!("expected rejected HTTP handshake, got {other}"),
    };
    assert_eq!(response.status(), http::StatusCode::UNAUTHORIZED);
    recorder.finish().await.unwrap();
    upstream.stop().await;

    let cassette = tokio::fs::read_to_string(&tape).await.unwrap();
    assert!(!cassette.contains("live-request"));
    assert!(cassette.contains("wire-id"));
    assert!(cassette.contains("web_socket"));

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    run_dialogue(&replay.endpoint(), "different-request", true).await;
    let rejected = connect_async(ws_request(&replay.endpoint(), "/reject", "reject-replay"))
        .await
        .unwrap_err();
    let response = match rejected {
        tokio_tungstenite::tungstenite::Error::Http(response) => response,
        other => panic!("expected replayed HTTP rejection, got {other}"),
    };
    assert_eq!(response.status(), http::StatusCode::UNAUTHORIZED);
    replay.finish().await.unwrap();

    let mut malformed: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&tape).await.unwrap()).unwrap();
    let successful = malformed["interactions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|interaction| interaction["response"]["status"] == 101)
        .unwrap();
    let terminal = successful["response"]["websocket"]
        .as_array_mut()
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(terminal["message"]["type"], "close");
    tokio::fs::write(&tape, serde_json::to_vec_pretty(&malformed).unwrap())
        .await
        .unwrap();

    let error = match ReplayServer::start(&tape, TransportOptions::default()).await {
        Ok(server) => server.finish().await.unwrap_err(),
        Err(error) => error,
    };
    assert!(error.to_string().contains("close or disconnect boundary"));
}

/// Connect a fresh socket whose only conversation identity is a per-connection
/// session id, mirroring ChatGPT sequential sockets on one logical dialogue.
async fn run_session_dialogue(endpoint: &str, session: &str, replay: bool) {
    let mut request = format!("{}/ws", endpoint.replacen("http://", "ws://", 1))
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("session-id", HeaderValue::from_str(session).unwrap());
    request
        .headers_mut()
        .insert("thread-id", HeaderValue::from_str(session).unwrap());
    let (mut socket, _) = connect_async(request).await.unwrap();
    socket
        .send(Message::Text(
            r#"{"input":"one","call_id":"call_abcdefghijklmnopqrstuvwxyz1"}"#.into(),
        ))
        .await
        .unwrap();
    let first = socket.next().await.unwrap().unwrap().into_text().unwrap();
    if replay {
        assert!(first.contains("<provider-id:"), "{first}");
    } else {
        assert!(
            first.contains("resp_abcdefghijklmnopqrstuvwxyz1"),
            "{first}"
        );
    }
    // Continue with whatever id the server returned so the dialogue also works
    // against restored per-lane replay tokens.
    let response_id = serde_json::from_str::<serde_json::Value>(&first).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    socket
        .send(Message::Text(
            format!(r#"{{"previous_response_id":"{response_id}","input":"two"}}"#).into(),
        ))
        .await
        .unwrap();
    let second = socket.next().await.unwrap().unwrap().into_text().unwrap();
    assert!(second.contains("two"), "{second}");
    assert!(socket.next().await.unwrap().unwrap().is_close());
}

#[tokio::test]
async fn replays_identical_openings_of_sequential_sockets_in_recorded_order() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("identical-openings.json");
    let upstream = WsUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    run_session_dialogue(&recorder.endpoint(), "session-one", false).await;
    run_session_dialogue(&recorder.endpoint(), "session-two", false).await;
    recorder.finish().await.unwrap();
    upstream.stop().await;

    let cassette: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&tape).await.unwrap()).unwrap();
    let lanes = cassette["interactions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|interaction| interaction["lane"].as_str().unwrap().to_string())
        .collect::<Vec<_>>();
    assert_eq!(
        lanes,
        ["lane-1", "lane-2"],
        "distinct sessions record distinct lanes"
    );

    // Fresh replay session ids match both recorded openings identically; the
    // replayer must bind them deterministically in recorded order.
    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    run_session_dialogue(&replay.endpoint(), "fresh-one", true).await;
    run_session_dialogue(&replay.endpoint(), "fresh-two", true).await;
    replay.finish().await.unwrap();
}
