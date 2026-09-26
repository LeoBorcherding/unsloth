use std::{convert::Infallible, path::Path, sync::Arc};

use bytes::Bytes;
use futures::{StreamExt, stream};
use http_body_util::{BodyExt, Full, StreamBody, combinators::UnsyncBoxBody};
use hyper::{Response, StatusCode, body::Frame, body::Incoming, service::service_fn};
use hyper_util::rt::TokioIo;
use mimir_test_support::{NormalizationRule, RecordingServer, ReplayServer, TransportOptions};
use tokio::{
    net::TcpListener,
    sync::{Notify, mpsc, oneshot},
};

type BoxError = Box<dyn std::error::Error + Send + Sync>;
type Body = UnsyncBoxBody<Bytes, BoxError>;

struct HttpUpstream {
    endpoint: String,
    second_chunk: Arc<Notify>,
    stop: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl HttpUpstream {
    async fn start() -> Self {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let second_chunk = Arc::new(Notify::new());
        let notify = Arc::clone(&second_chunk);
        let (stop, mut stopped) = oneshot::channel();
        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut stopped => break,
                    accepted = listener.accept() => {
                        let (socket, _) = accepted.unwrap();
                        let notify = Arc::clone(&notify);
                        tokio::spawn(async move {
                            let service = service_fn(move |request: hyper::Request<Incoming>| {
                                let notify = Arc::clone(&notify);
                                async move {
                                    let path = request.uri().path().to_string();
                                    let headers = request.headers().clone();
                                    let body = request.into_body().collect().await.unwrap().to_bytes();
                                    let response = match path.as_str() {
                                        "/stream" | "/cancel" => {
                                            let (sender, receiver) = mpsc::channel::<Result<Bytes, BoxError>>(1);
                                            tokio::spawn(async move {
                                                sender.send(Ok(Bytes::from_static(b"first\n"))).await.unwrap();
                                                notify.notified().await;
                                                let _ = sender.send(Ok(Bytes::from_static(b"second\n"))).await;
                                            });
                                            response(StatusCode::OK, "text/event-stream", channel_body(receiver))
                                        }
                                        "/echo" => {
                                            let mut response = response(StatusCode::OK, "application/json", full_body(body));
                                            if let Some(encoding) = headers.get("content-encoding") {
                                                response.headers_mut().insert("content-encoding", encoding.clone());
                                            }
                                            response
                                        }
                                        "/responses" | "/responses-stream" | "/responses-open" => {
                                            let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
                                            let id = format!("resp_abcdefghijklmnopqrstuvwxyz{}{}", request["input"][0]["content"].as_str().unwrap(), request["turn"]);
                                            let response_body = serde_json::json!({"id": id, "output": request["turn"]});
                                            if path == "/responses" {
                                                response(StatusCode::OK, "application/json", full_body(response_body.to_string()))
                                            } else {
                                                let event = format!("event: response.completed\r\ndata: {}\r\n\r\n", serde_json::json!({"type": "response.completed", "response": response_body}));
                                                let (sender, receiver) = mpsc::channel::<Result<Bytes, BoxError>>(1);
                                                tokio::spawn(async move {
                                                    // Split the response ID across transport chunks.
                                                    let split = event.find("abcdefghijklmnopqrstuvwxyz").unwrap() + 3;
                                                    sender.send(Ok(Bytes::copy_from_slice(&event.as_bytes()[..split]))).await.unwrap();
                                                    sender.send(Ok(Bytes::copy_from_slice(&event.as_bytes()[split..]))).await.unwrap();
                                                    if path == "/responses-open" { notify.notified().await; }
                                                    let _ = sender.send(Ok(Bytes::from_static(b"data: [DONE]\r\n\r\n"))).await;
                                                });
                                                response(StatusCode::OK, "text/event-stream", channel_body(receiver))
                                            }
                                        }

                                        "/limited" => {
                                            let mut response = response(StatusCode::TOO_MANY_REQUESTS, "text/plain", full_body("try later"));
                                            response.headers_mut().insert("retry-after", http::HeaderValue::from_static("7"));
                                            response
                                        }
                                        _ => response(StatusCode::IM_A_TEAPOT, "text/plain", full_body("upstream")),
                                    };
                                    Ok::<_, Infallible>(response)
                                }
                            });
                            let _ = hyper::server::conn::http1::Builder::new()
                                .serve_connection(TokioIo::new(socket), service)
                                .await;
                        });
                    }
                }
            }
        });
        Self {
            endpoint: format!("http://{address}"),
            second_chunk,
            stop: Some(stop),
            task,
        }
    }

    async fn stop(mut self) {
        let _ = self.stop.take().unwrap().send(());
        self.task.await.unwrap();
    }
}

fn full_body(data: impl Into<Bytes>) -> Body {
    Full::new(data.into())
        .map_err(|never: Infallible| -> BoxError { match never {} })
        .boxed_unsync()
}

fn channel_body(receiver: mpsc::Receiver<Result<Bytes, BoxError>>) -> Body {
    let stream = stream::unfold(receiver, |mut receiver| async move {
        receiver
            .recv()
            .await
            .map(|item| (item.map(Frame::data), receiver))
    });
    StreamBody::new(stream).boxed_unsync()
}

fn response(status: StatusCode, content_type: &'static str, body: Body) -> Response<Body> {
    let mut response = Response::new(body);
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert("content-type", http::HeaderValue::from_static(content_type));
    response
}

fn request(
    client: &reqwest::Client,
    endpoint: &str,
    path: &str,
    lane: &str,
    body: &'static str,
) -> reqwest::RequestBuilder {
    client
        .post(format!("{endpoint}{path}"))
        .header("x-mimir-cassette-lane", lane)
        .header("content-type", "application/json")
        .header("authorization", "Bearer live-secret")
        .body(body)
}

fn natural_request(
    client: &reqwest::Client,
    endpoint: &str,
    session_id: &str,
    body: String,
) -> reqwest::RequestBuilder {
    client
        .post(format!("{endpoint}/echo"))
        .header("content-type", "application/json")
        .header("session-id", session_id)
        .header("thread-id", session_id)
        .header("x-client-request-id", format!("request-{session_id}"))
        .header("authorization", "Bearer live-secret")
        .body(body)
}

#[tokio::test]
async fn natural_lanes_bind_new_session_ids_in_reversed_admission_order() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("natural-lanes.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let client = reqwest::Client::new();
    let left_body =
        r#"{"messages":[{"role":"user","content":"inspect /tmp/mimir-recording-a/src/left.rs"}]}"#;
    let right_body =
        r#"{"messages":[{"role":"user","content":"inspect /tmp/mimir-recording-a/src/right.rs"}]}"#;
    let (left, right) = tokio::join!(
        natural_request(
            &client,
            &recorder.endpoint(),
            "record-left",
            left_body.into()
        )
        .send(),
        natural_request(
            &client,
            &recorder.endpoint(),
            "record-right",
            right_body.into()
        )
        .send(),
    );
    assert!(left.unwrap().status().is_success());
    assert!(right.unwrap().status().is_success());
    recorder.finish().await.unwrap();
    upstream.stop().await;

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let replay_left = left_body.replace("mimir-recording-a", "mimir-replay-z");
    let replay_right = right_body.replace("mimir-recording-a", "mimir-replay-z");
    let (right, left) = tokio::join!(
        natural_request(&client, &replay.endpoint(), "fresh-right", replay_right).send(),
        natural_request(&client, &replay.endpoint(), "fresh-left", replay_left).send(),
    );
    assert!(right.unwrap().status().is_success());
    assert!(left.unwrap().status().is_success());
    replay.finish().await.unwrap();
}

fn response_id(text: &str) -> String {
    let json = text
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap_or(text);
    let value: serde_json::Value = serde_json::from_str(json).unwrap();
    value.get("response").unwrap_or(&value)["id"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[tokio::test]
async fn returned_response_ids_keep_http_continuations_in_order() {
    for path in ["/responses", "/responses-stream"] {
        let directory = tempfile::tempdir().unwrap();
        let tape = directory.path().join("response-chain.json");
        let upstream = HttpUpstream::start().await;
        let recorder =
            RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
                .await
                .unwrap();
        let client = reqwest::Client::new();
        let body = |prompt: &str, turn: usize, previous: &Option<String>| {
            let mut body = serde_json::json!({
                "input": [{"role": "user", "content": prompt}], "turn": turn
            });
            if let Some(previous) = previous {
                body["previous_response_id"] = previous.clone().into();
            }
            body.to_string()
        };
        let send = |endpoint: String, body: String| {
            client
                .post(format!("{endpoint}{path}"))
                .header("content-type", "application/json")
                .body(body)
                .send()
        };
        let mut previous = [None, None];
        let mut third_request = None;
        for turn in 0..3 {
            for (index, prompt) in ["left", "right"].into_iter().enumerate() {
                let request = body(prompt, turn, &previous[index]);
                if turn == 2 && index == 0 {
                    third_request = Some(request.clone());
                }
                let response = send(recorder.endpoint(), request).await.unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                previous[index] = Some(response_id(&response.text().await.unwrap()));
            }
        }
        recorder.finish().await.unwrap();
        upstream.stop().await;
        let before = tokio::fs::read(&tape).await.unwrap();
        let cassette: serde_json::Value = serde_json::from_slice(&before).unwrap();
        let interactions = cassette["interactions"].as_array().unwrap();
        assert_eq!(interactions.len(), 6);
        for (chain, lane) in interactions
            .as_chunks::<3>()
            .0
            .iter()
            .zip(["lane-1", "lane-2"])
        {
            for (sequence, interaction) in chain.iter().enumerate() {
                assert_eq!(
                    interaction["lane"], lane,
                    "returned IDs must alias the originating lane"
                );
                assert_eq!(interaction["sequence"], sequence);
            }
        }

        let replay = ReplayServer::start(&tape, TransportOptions::default())
            .await
            .unwrap();
        let mut previous = [None, None];
        for turn in 0..3 {
            for (index, prompt) in ["right", "left"].into_iter().enumerate() {
                let response = send(replay.endpoint(), body(prompt, turn, &previous[index]))
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                previous[index] = Some(response_id(&response.text().await.unwrap()));
            }
            assert_ne!(
                previous[0], previous[1],
                "replay response IDs must distinguish lanes"
            );
        }
        replay.finish().await.unwrap();

        let replay = ReplayServer::start(&tape, TransportOptions::default())
            .await
            .unwrap();
        let response = send(replay.endpoint(), body("left", 0, &None))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        response.bytes().await.unwrap();
        // Submit the actual recorded third request, including its correct
        // predecessor ID, before the second interaction has been consumed.
        let response = send(replay.endpoint(), third_request.unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert!(
            replay
                .finish()
                .await
                .unwrap_err()
                .to_string()
                .contains("request mismatch")
        );
        assert_eq!(tokio::fs::read(&tape).await.unwrap(), before);
    }
}

#[tokio::test]
async fn returned_response_id_binds_before_stream_eof() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("open-response-chain.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let client = reqwest::Client::new();
    let response = client
        .post(format!("{}/responses-open", recorder.endpoint()))
        .body(r#"{"input":[{"role":"user","content":"same"}],"turn":0}"#)
        .send()
        .await
        .unwrap();
    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while !bytes.ends_with(b"\r\n\r\n") {
            bytes.extend_from_slice(&stream.next().await.unwrap().unwrap());
        }
    })
    .await
    .unwrap();
    let event = String::from_utf8(bytes).unwrap();
    let data = event
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap();
    let event: serde_json::Value = serde_json::from_str(data).unwrap();
    let response = client.post(format!("{}/responses", recorder.endpoint()))
        .body(serde_json::json!({"input":[{"role":"user","content":"same"}],"turn":1,"previous_response_id":event["response"]["id"]}).to_string())
        .send().await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    response.bytes().await.unwrap();
    upstream.second_chunk.notify_one();
    while stream.next().await.is_some() {}
    recorder.finish().await.unwrap();
    upstream.stop().await;
    let cassette: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(tape).await.unwrap()).unwrap();
    assert_eq!(
        cassette["interactions"][0]["lane"],
        cassette["interactions"][1]["lane"]
    );
    assert_eq!(cassette["interactions"][0]["sequence"], 0);
    assert_eq!(cassette["interactions"][1]["sequence"], 1);
}

#[tokio::test]
async fn identical_prompts_do_not_merge_strongly_identified_lanes() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("identical-prompts.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let client = reqwest::Client::new();
    let body = |model: &str, turn: u8| {
        serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "same prompt"}],
            "turn": turn,
        })
        .to_string()
    };
    for turn in 0..2 {
        for model in ["left", "right"] {
            let response = natural_request(
                &client,
                &recorder.endpoint(),
                &format!("record-{model}"),
                body(model, turn),
            )
            .send()
            .await
            .unwrap();
            assert_eq!(response.text().await.unwrap(), body(model, turn));
        }
    }
    recorder.finish().await.unwrap();
    upstream.stop().await;
    let cassette: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&tape).await.unwrap()).unwrap();
    let interactions = cassette["interactions"].as_array().unwrap();
    let lanes = interactions
        .iter()
        .map(|interaction| interaction["lane"].as_str().unwrap())
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(
        lanes.len(),
        2,
        "strong identities must own independent lanes"
    );

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    for turn in 0..2 {
        for model in ["right", "left"] {
            let response = natural_request(
                &client,
                &replay.endpoint(),
                &format!("fresh-{model}"),
                body(model, turn),
            )
            .send()
            .await
            .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let echoed: serde_json::Value =
                serde_json::from_str(&response.text().await.unwrap()).unwrap();
            assert_eq!(
                echoed,
                serde_json::from_str::<serde_json::Value>(&body(model, turn)).unwrap()
            );
        }
    }
    replay.finish().await.unwrap();

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let out_of_order = natural_request(&client, &replay.endpoint(), "fresh-left", body("left", 1))
        .send()
        .await
        .unwrap();
    assert_eq!(out_of_order.status(), StatusCode::BAD_GATEWAY);
    assert!(
        replay
            .finish()
            .await
            .unwrap_err()
            .to_string()
            .contains("request mismatch")
    );
}

#[tokio::test]
async fn candidate_scrubs_query_text_and_escaped_secret_forms() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("privacy.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let body = r#"{"apiKey":"json-secret","password":"short-pass","nested":"{\"accessToken\":\"escaped-secret\"}","sse":"data: {\"secret\":\"sse-secret\"}\n","raw":"Authorization: Bearer bearer-secret-value sk-rawsecret123456"}"#;
    let response = reqwest::Client::new()
        .post(format!(
            "{}/echo?api_key=query-secret&accountId=account-secret&view=full",
            recorder.endpoint()
        ))
        .header("content-type", "application/json")
        .header("authorization", "Bearer header-secret-value")
        .body(body)
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    recorder.finish().await.unwrap();
    upstream.stop().await;

    let cassette = tokio::fs::read_to_string(&tape).await.unwrap();
    for secret in [
        "query-secret",
        "account-secret",
        "json-secret",
        "short-pass",
        "escaped-secret",
        "sse-secret",
        "bearer-secret-value",
        "rawsecret123456",
        "header-secret-value",
    ] {
        assert!(!cassette.contains(secret), "cassette leaked {secret}");
    }
    assert!(cassette.contains("view=full"));
}

#[tokio::test]
async fn unsanitizable_binary_body_refuses_candidate_export() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("binary.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let response = reqwest::Client::new()
        .post(format!("{}/echo", recorder.endpoint()))
        .header("content-type", "application/octet-stream")
        .body(vec![0xff, 0x00, 0x80])
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.bytes().await.unwrap().as_ref(),
        &[0xff, 0x00, 0x80]
    );
    assert!(recorder.finish().await.is_err());
    assert!(!tape.exists());
    upstream.stop().await;
}

#[tokio::test]
async fn head_probe_outside_mount_is_ignored_but_advertised_endpoint_is_strict() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("head.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let client = reqwest::Client::new();
    let endpoint = recorder.endpoint();
    let mut listener_root = reqwest::Url::parse(&endpoint).unwrap();
    listener_root.set_path("/");

    assert_eq!(
        client
            .head(listener_root.clone())
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        client.head(&endpoint).send().await.unwrap().status(),
        StatusCode::IM_A_TEAPOT
    );
    recorder.finish().await.unwrap();
    upstream.stop().await;

    let cassette: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&tape).await.unwrap()).unwrap();
    let interactions = cassette["interactions"].as_array().unwrap();
    assert_eq!(interactions.len(), 1);
    assert_eq!(interactions[0]["request"]["method"], "HEAD");
    assert_eq!(interactions[0]["request"]["endpoint"], "/");

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let endpoint = replay.endpoint();
    let mut listener_root = reqwest::Url::parse(&endpoint).unwrap();
    listener_root.set_path("/");
    assert_eq!(
        client.head(listener_root).send().await.unwrap().status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        client.head(endpoint).send().await.unwrap().status(),
        StatusCode::IM_A_TEAPOT
    );
    replay.finish().await.unwrap();
}

#[tokio::test]
async fn dropping_replay_without_finish_is_a_failure() {
    use futures::FutureExt as _;

    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("drop-guard.json");
    record_one(&tape).await;
    let dropped = std::panic::AssertUnwindSafe(async {
        let replay = ReplayServer::start(&tape, TransportOptions::default())
            .await
            .unwrap();
        drop(replay);
    })
    .catch_unwind()
    .await;
    assert!(
        dropped.is_err(),
        "dropping an unfinished replay silently passed"
    );
}

#[tokio::test]
async fn records_stream_before_eof_and_replays_read_only() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("stream.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let client = reqwest::Client::new();

    let response = request(
        &client,
        &recorder.endpoint(),
        "/stream",
        "root",
        r#"{"input":"hello"}"#,
    )
    .send()
    .await
    .unwrap();
    let mut stream = response.bytes_stream();
    let first = tokio::time::timeout(std::time::Duration::from_secs(1), stream.next())
        .await
        .expect("the first chunk must arrive while upstream remains open")
        .unwrap()
        .unwrap();
    assert_eq!(first, "first\n");
    let endpoint = reqwest::Url::parse(&recorder.endpoint()).unwrap();
    let address = endpoint.socket_addrs(|| None).unwrap()[0];
    let finish = recorder.finish();
    tokio::pin!(finish);
    // Drive finish through listener shutdown, rather than merely polling its
    // initial listener join once and releasing EOF before settlement can run.
    tokio::select! {
        result = &mut finish => panic!("finish returned before the gated EOF: {result:?}"),
        result = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while tokio::net::TcpStream::connect(address).await.is_ok() {
                tokio::task::yield_now().await;
            }
        }) => result.expect("finish must close listener admission"),
    }
    assert!(futures::poll!(&mut finish).is_pending());
    assert!(!tape.exists(), "export must wait for the gated EOF");
    upstream.second_chunk.notify_one();
    assert_eq!(stream.next().await.unwrap().unwrap(), "second\n");
    assert!(stream.next().await.is_none());
    tokio::time::timeout(std::time::Duration::from_secs(2), finish)
        .await
        .expect("finish must await the complete response without a settling sleep")
        .unwrap();
    upstream.stop().await;

    let before = tokio::fs::read(&tape).await.unwrap();
    let text = String::from_utf8(before.clone()).unwrap();
    assert!(!text.contains("live-secret"));
    assert!(text.contains("<redacted>"));

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let replayed = request(
        &client,
        &replay.endpoint(),
        "/stream",
        "root",
        r#"{"input":"hello"}"#,
    )
    .send()
    .await
    .unwrap()
    .bytes()
    .await
    .unwrap();
    assert_eq!(replayed, "first\nsecond\n");
    replay.finish().await.unwrap();
    assert_eq!(tokio::fs::read(&tape).await.unwrap(), before);
}

#[tokio::test]
async fn concurrent_lanes_are_independent_and_zstd_is_scrubbed() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("lanes.json");
    let upstream = HttpUpstream::start().await;
    let options = TransportOptions::default();
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, options.clone())
        .await
        .unwrap();
    let client = reqwest::Client::new();

    let left = request(
        &client,
        &recorder.endpoint(),
        "/echo",
        "left",
        r#"{"value":"left"}"#,
    )
    .send();
    let right = request(
        &client,
        &recorder.endpoint(),
        "/echo",
        "right",
        r#"{"value":"right"}"#,
    )
    .send();
    let (left, right) = tokio::join!(left, right);
    assert_eq!(left.unwrap().text().await.unwrap(), r#"{"value":"left"}"#);
    assert_eq!(right.unwrap().text().await.unwrap(), r#"{"value":"right"}"#);

    let secret = br#"{"authorization":"body-secret","id":"resp_abcdefghijklmnopqrstuvwxyz1"}"#;
    let compressed = zstd::stream::encode_all(&secret[..], 3).unwrap();
    let response = client
        .post(format!("{}/echo", recorder.endpoint()))
        .header("x-mimir-cassette-lane", "zstd")
        .header("content-type", "application/json")
        .header("content-encoding", "zstd")
        .body(compressed)
        .send()
        .await
        .unwrap();
    let encoded = response.bytes().await.unwrap();
    assert_eq!(zstd::stream::decode_all(&encoded[..]).unwrap(), secret);
    recorder.finish().await.unwrap();
    upstream.stop().await;

    let cassette = tokio::fs::read_to_string(&tape).await.unwrap();
    assert!(!cassette.contains("body-secret"));
    assert!(!cassette.contains("resp_abcdefghijklmnopqrstuvwxyz1"));
    assert!(cassette.contains("provider-id"));

    let replay = ReplayServer::start(&tape, options).await.unwrap();
    let right = request(
        &client,
        &replay.endpoint(),
        "/echo",
        "right",
        r#"{"value":"right"}"#,
    );
    let left = request(
        &client,
        &replay.endpoint(),
        "/echo",
        "left",
        r#"{"value":"left"}"#,
    );
    let (right, left) = tokio::join!(right.send(), left.send());
    assert_eq!(right.unwrap().text().await.unwrap(), r#"{"value":"right"}"#);
    assert_eq!(left.unwrap().text().await.unwrap(), r#"{"value":"left"}"#);

    let replay_body = zstd::stream::encode_all(&secret[..], 3).unwrap();
    let response = client
        .post(format!("{}/echo", replay.endpoint()))
        .header("x-mimir-cassette-lane", "zstd")
        .header("content-type", "application/json")
        .header("content-encoding", "zstd")
        .body(replay_body)
        .send()
        .await
        .unwrap();
    let decoded = zstd::stream::decode_all(&response.bytes().await.unwrap()[..]).unwrap();
    let decoded = String::from_utf8(decoded).unwrap();
    assert!(decoded.contains("<redacted>"));
    assert!(decoded.contains("resp_abcdefghijklmnopqrstuvwxyz1"));
    replay.finish().await.unwrap();
}

#[tokio::test]
async fn cancellation_is_recorded_without_poisoning_reuse() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("cancel.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let client = reqwest::Client::new();

    let response = request(
        &client,
        &recorder.endpoint(),
        "/cancel",
        "root",
        r#"{"input":"cancel"}"#,
    )
    .send()
    .await
    .unwrap();
    let mut body = response.bytes_stream();
    assert_eq!(body.next().await.unwrap().unwrap(), "first\n");
    drop(body);
    upstream.second_chunk.notify_waiters();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    let reused = request(
        &client,
        &recorder.endpoint(),
        "/echo",
        "root",
        r#"{"input":"after"}"#,
    )
    .send()
    .await
    .unwrap();
    assert_eq!(reused.text().await.unwrap(), r#"{"input":"after"}"#);
    recorder.finish().await.unwrap();
    upstream.stop().await;
    let cassette = tokio::fs::read_to_string(&tape).await.unwrap();
    assert!(cassette.contains("client_cancelled"));

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let response = request(
        &client,
        &replay.endpoint(),
        "/cancel",
        "root",
        r#"{"input":"cancel"}"#,
    )
    .send()
    .await
    .unwrap();
    let mut body = response.bytes_stream();
    assert_eq!(body.next().await.unwrap().unwrap(), "first\n");
    drop(body);
    let reused = request(
        &client,
        &replay.endpoint(),
        "/echo",
        "root",
        r#"{"input":"after"}"#,
    )
    .send()
    .await
    .unwrap();
    assert_eq!(reused.text().await.unwrap(), r#"{"input":"after"}"#);
    replay.finish().await.unwrap();
}

#[tokio::test]
async fn replay_fails_when_complete_response_is_dropped_early() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("early-drop.json");
    record_one(&tape).await;

    let mut cassette: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&tape).await.unwrap()).unwrap();
    let chunks = cassette["interactions"][0]["response"]["body"]["chunks"]
        .as_array_mut()
        .unwrap();
    *chunks = (0..256)
        .map(|_| serde_json::json!({"encoding": "utf8", "data": "x".repeat(64 * 1024)}))
        .collect();
    tokio::fs::write(&tape, serde_json::to_vec_pretty(&cassette).unwrap())
        .await
        .unwrap();

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let response = request(
        &reqwest::Client::new(),
        &replay.endpoint(),
        "/echo",
        "root",
        r#"{"ok":true}"#,
    )
    .send()
    .await
    .unwrap();
    drop(response);
    let error = replay.finish().await.unwrap_err().to_string();
    assert!(error.contains("dropped before its recorded end"), "{error}");
}

#[tokio::test]
async fn explicit_replacement_is_manifested_and_strictly_replayed() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("replacement.json");
    let upstream = HttpUpstream::start().await;
    let mut options = TransportOptions::default();
    options.normalization_rules.push(NormalizationRule::replace(
        "synthetic-clock",
        r"tick-\d+s",
        "<clock>",
    ));
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, options.clone())
        .await
        .unwrap();
    let response = request(
        &reqwest::Client::new(),
        &recorder.endpoint(),
        "/echo",
        "root",
        r#"{"progress":"tick-1s"}"#,
    )
    .send()
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    recorder.finish().await.unwrap();
    upstream.stop().await;

    let cassette = tokio::fs::read_to_string(&tape).await.unwrap();
    assert!(cassette.contains(r#""replacement": "<clock>""#));

    let replay = ReplayServer::start(&tape, options.clone()).await.unwrap();
    let response = request(
        &reqwest::Client::new(),
        &replay.endpoint(),
        "/echo",
        "root",
        r#"{"progress":"tick-9s"}"#,
    )
    .send()
    .await
    .unwrap();
    assert_eq!(response.text().await.unwrap(), r#"{"progress":"<clock>"}"#);
    replay.finish().await.unwrap();

    options.normalization_rules.last_mut().unwrap().replacement = Some("<different-clock>".into());
    let error = match ReplayServer::start(&tape, options).await {
        Ok(server) => server.finish().await.unwrap_err(),
        Err(error) => error,
    };
    assert!(error.to_string().contains("normalization rules differ"));
}

#[tokio::test]
async fn json_requests_match_structurally_but_preserve_wire_contract() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("json-structure.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let client = reqwest::Client::new();
    let request_body = r#"{
        "model":"fixture",
        "arguments":{"query":"rust","limit":2},
        "items":["first","second"],
        "source":"let answer = 42;",
        "tools":[{"name":"search","parameters":{"type":"string"}}],
        "tool_choice":"auto",
        "parallel_tool_calls":true
    }"#;
    let response = request(
        &client,
        &recorder.endpoint(),
        "/echo?view=full",
        "root",
        request_body,
    )
    .header("openai-beta", "responses=v1")
    .send()
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    recorder.finish().await.unwrap();
    upstream.stop().await;

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let reordered = r#"{"parallel_tool_calls":true,"tool_choice":"auto","tools":[{"parameters":{"type":"string"},"name":"search"}],"source":"let answer = 42;","items":["first","second"],"arguments":{"limit":2,"query":"rust"},"model":"fixture"}"#;
    let response = request(
        &client,
        &replay.endpoint(),
        "/echo?view=full",
        "root",
        reordered,
    )
    .header("openai-beta", "responses=v1")
    .send()
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    replay.finish().await.unwrap();

    for (change, value) in [
        ("/arguments/limit", serde_json::json!(3)),
        ("/items", serde_json::json!(["second", "first"])),
        ("/source", serde_json::json!("let answer = 43;")),
        ("/tools/0/parameters/type", serde_json::json!("number")),
        ("/tool_choice", serde_json::json!("required")),
        ("/parallel_tool_calls", serde_json::json!(false)),
        ("method", serde_json::Value::Null),
        ("path", serde_json::Value::Null),
        ("query", serde_json::Value::Null),
        ("relevant-header", serde_json::Value::Null),
        ("secret-header-presence", serde_json::Value::Null),
    ] {
        let replay = ReplayServer::start(&tape, TransportOptions::default())
            .await
            .unwrap();
        let mut changed = request(
            &client,
            &replay.endpoint(),
            "/echo?view=full",
            "root",
            request_body,
        )
        .header("openai-beta", "responses=v1")
        .build()
        .unwrap();
        match change {
            "method" => *changed.method_mut() = reqwest::Method::PUT,
            "path" => changed.url_mut().set_path("/__mimir_transport/other"),
            "query" => changed.url_mut().set_query(Some("view=brief")),
            "relevant-header" => {
                changed
                    .headers_mut()
                    .insert("openai-beta", "responses=v2".parse().unwrap());
            }
            "secret-header-presence" => {
                changed.headers_mut().remove("authorization");
            }
            pointer => {
                let mut body: serde_json::Value = serde_json::from_str(request_body).unwrap();
                *body.pointer_mut(pointer).unwrap() = value;
                *changed.body_mut() = Some(body.to_string().into());
            }
        }
        let response = client.execute(changed).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{change}");
        let error = replay.finish().await.unwrap_err().to_string();
        assert!(error.contains("request mismatch"), "{change}: {error}");
    }
}

#[tokio::test]
async fn error_status_headers_and_followup_replay_without_upstream() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("retry.json");
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, &tape, TransportOptions::default())
        .await
        .unwrap();
    let client = reqwest::Client::new();
    for path in ["/limited", "/echo"] {
        request(
            &client,
            &recorder.endpoint(),
            path,
            "root",
            r#"{"ok":true}"#,
        )
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    }
    recorder.finish().await.unwrap();
    upstream.stop().await;
    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let response = request(
        &client,
        &replay.endpoint(),
        "/limited",
        "fresh",
        r#"{"ok":true}"#,
    )
    .send()
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()["retry-after"], "7");
    assert_eq!(response.text().await.unwrap(), "try later");
    let response = request(
        &client,
        &replay.endpoint(),
        "/echo",
        "fresh",
        r#"{"ok":true}"#,
    )
    .send()
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.text().await.unwrap(), r#"{"ok":true}"#);
    replay.finish().await.unwrap();
}

#[tokio::test]
async fn abrupt_upstream_failure_refuses_candidate_export() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    for after_headers in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let tape = directory.path().join("failure.json");
        let upstream = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let recorder = RecordingServer::start(
            format!("http://{}", upstream.local_addr().unwrap()),
            &tape,
            TransportOptions::default(),
        )
        .await
        .unwrap();
        let origin = tokio::spawn(async move {
            let (mut socket, _) = upstream.accept().await.unwrap();
            let mut headers = Vec::new();
            while !headers.ends_with(b"\r\n\r\n") {
                headers.push(socket.read_u8().await.unwrap());
            }
            if after_headers {
                socket
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial")
                    .await
                    .unwrap();
            }
            socket.shutdown().await.unwrap();
        });
        let response = reqwest::Client::new()
            .get(format!("{}/failure", recorder.endpoint()))
            .send()
            .await;
        if after_headers {
            if let Ok(response) = response {
                assert!(response.bytes().await.is_err());
            }
        } else {
            assert_eq!(response.unwrap().status(), StatusCode::BAD_GATEWAY);
        }
        origin.await.unwrap();
        let error = recorder.finish().await.unwrap_err().to_string();
        assert!(error.contains("upstream"), "{error}");
        assert!(!tape.exists());
    }
}

#[tokio::test]
async fn mismatch_extra_and_unconsumed_interactions_fail() {
    let directory = tempfile::tempdir().unwrap();
    let tape = directory.path().join("strict.json");
    record_one(&tape).await;
    let client = reqwest::Client::new();

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let response = request(
        &client,
        &replay.endpoint(),
        "/echo",
        "root",
        r#"{"changed":true}"#,
    )
    .send()
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let error = replay.finish().await.unwrap_err().to_string();
    assert!(error.contains("request mismatch"));
    assert!(error.contains("unconsumed"));

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let error = replay.finish().await.unwrap_err().to_string();
    assert!(error.contains("unconsumed cassette interactions"));

    let replay = ReplayServer::start(&tape, TransportOptions::default())
        .await
        .unwrap();
    let endpoint = replay.endpoint();
    request(&client, &endpoint, "/echo", "root", r#"{"ok":true}"#)
        .send()
        .await
        .unwrap();
    let extra = request(&client, &endpoint, "/echo", "root", r#"{"ok":true}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(extra.status(), StatusCode::BAD_GATEWAY);
    assert!(
        replay
            .finish()
            .await
            .unwrap_err()
            .to_string()
            .contains("unexpected")
    );
}

async fn record_one(path: &Path) {
    let upstream = HttpUpstream::start().await;
    let recorder = RecordingServer::start(&upstream.endpoint, path, TransportOptions::default())
        .await
        .unwrap();
    let response = request(
        &reqwest::Client::new(),
        &recorder.endpoint(),
        "/echo",
        "root",
        r#"{"ok":true}"#,
    )
    .send()
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    recorder.finish().await.unwrap();
    upstream.stop().await;
}
