use std::{collections::HashMap, fmt, future::ready, time::Duration};

use futures::StreamExt;
use reqwest::header::{ACCEPT, HeaderMap, HeaderName, HeaderValue};
use rmcp::{
    RoleClient,
    service::{RxJsonRpcMessage, TxJsonRpcMessage},
    transport::Transport,
};
use sse_stream::{Sse, SseStream};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use url::Url;

const MAX_RECONNECTS: usize = 2;
const RECONNECT_DELAY: Duration = Duration::from_millis(250);
const MAX_ENDPOINT_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LegacySseError(&'static str);

impl fmt::Display for LegacySseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for LegacySseError {}

pub(super) struct LegacySseTransport {
    client: reqwest::Client,
    headers: HeaderMap,
    endpoint: watch::Receiver<Option<Url>>,
    incoming: mpsc::Receiver<RxJsonRpcMessage<RoleClient>>,
    cancel: CancellationToken,
}

impl LegacySseTransport {
    pub(super) async fn connect(
        event_url: &str,
        headers: HashMap<HeaderName, HeaderValue>,
        lifetime: CancellationToken,
    ) -> Result<Self, LegacySseError> {
        let event_url = validated_url(event_url)?;
        let headers = header_map(headers);
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| LegacySseError("could not construct legacy SSE client"))?;
        let (endpoint_tx, endpoint) = watch::channel(None);
        let (incoming_tx, incoming) = mpsc::channel(64);
        let (ready_tx, ready_rx) = oneshot::channel();

        tokio::spawn(run_event_stream(
            client.clone(),
            event_url,
            headers.clone(),
            endpoint_tx,
            incoming_tx,
            lifetime.clone(),
            ready_tx,
        ));

        match ready_rx.await {
            Ok(result) => result?,
            Err(_) => {
                return Err(LegacySseError(
                    "legacy SSE event stream closed before setup",
                ));
            }
        }

        Ok(Self {
            client,
            headers,
            endpoint,
            incoming,
            cancel: lifetime,
        })
    }
}

impl Transport<RoleClient> for LegacySseTransport {
    type Error = LegacySseError;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        let client = self.client.clone();
        let headers = self.headers.clone();
        let endpoint = self.endpoint.borrow().clone();
        async move {
            let endpoint = endpoint.ok_or(LegacySseError("legacy SSE endpoint is unavailable"))?;
            let response = client
                .post(endpoint)
                .headers(headers)
                .json(&item)
                .send()
                .await
                .map_err(|_| LegacySseError("legacy SSE message request failed"))?;
            if !response.status().is_success() {
                return Err(LegacySseError("legacy SSE message request was rejected"));
            }
            Ok(())
        }
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        self.incoming.recv().await
    }

    fn close(&mut self) -> impl Future<Output = Result<(), Self::Error>> + Send {
        self.cancel.cancel();
        ready(Ok(()))
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_event_stream(
    client: reqwest::Client,
    event_url: Url,
    headers: HeaderMap,
    endpoint: watch::Sender<Option<Url>>,
    incoming: mpsc::Sender<RxJsonRpcMessage<RoleClient>>,
    cancel: CancellationToken,
    ready: oneshot::Sender<Result<(), LegacySseError>>,
) {
    let mut ready = Some(ready);
    let mut last_event_id = None;

    for attempt in 0..=MAX_RECONNECTS {
        let result = consume_connection(
            &client,
            &event_url,
            &headers,
            &endpoint,
            &incoming,
            &cancel,
            &mut ready,
            &mut last_event_id,
        )
        .await;
        if cancel.is_cancelled() || incoming.is_closed() {
            return;
        }
        if attempt == MAX_RECONNECTS {
            if let Some(ready) = ready.take() {
                let _ = ready.send(Err(result.unwrap_err_or_closed()));
            }
            return;
        }
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(RECONNECT_DELAY) => {}
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
)]
async fn consume_connection(
    client: &reqwest::Client,
    event_url: &Url,
    headers: &HeaderMap,
    endpoint: &watch::Sender<Option<Url>>,
    incoming: &mpsc::Sender<RxJsonRpcMessage<RoleClient>>,
    cancel: &CancellationToken,
    ready: &mut Option<oneshot::Sender<Result<(), LegacySseError>>>,
    last_event_id: &mut Option<String>,
) -> Result<(), LegacySseError> {
    let mut request = client
        .get(event_url.clone())
        .headers(headers.clone())
        .header(ACCEPT, "text/event-stream");
    if let Some(id) = last_event_id.as_deref() {
        request = request.header("last-event-id", id);
    }
    let response = tokio::select! {
        () = cancel.cancelled() => return Ok(()),
        response = request.send() => response
            .map_err(|_| LegacySseError("legacy SSE event request failed"))?,
    };
    if !response.status().is_success() {
        return Err(LegacySseError("legacy SSE event request was rejected"));
    }

    let stream = SseStream::from_bytes_stream(response.bytes_stream());
    tokio::pin!(stream);
    loop {
        let event = tokio::select! {
            () = cancel.cancelled() => return Ok(()),
            event = stream.next() => event,
        };
        let Some(event) = event else {
            return Err(LegacySseError("legacy SSE event stream ended"));
        };
        let event = event.map_err(|_| LegacySseError("legacy SSE event stream was malformed"))?;
        if let Some(id) = &event.id {
            *last_event_id = Some(id.clone());
        }
        handle_event(event_url, endpoint, incoming, ready, event).await?;
    }
}

async fn handle_event(
    event_url: &Url,
    endpoint: &watch::Sender<Option<Url>>,
    incoming: &mpsc::Sender<RxJsonRpcMessage<RoleClient>>,
    ready: &mut Option<oneshot::Sender<Result<(), LegacySseError>>>,
    event: Sse,
) -> Result<(), LegacySseError> {
    match event.event.as_deref() {
        Some("endpoint") => {
            let data = event
                .data
                .as_deref()
                .ok_or(LegacySseError("legacy SSE endpoint event has no data"))?;
            let resolved = resolve_endpoint(event_url, data)?;
            endpoint
                .send(Some(resolved))
                .map_err(|_| LegacySseError("legacy SSE transport is closed"))?;
            if let Some(ready) = ready.take() {
                let _ = ready.send(Ok(()));
            }
        }
        None | Some("" | "message") => {
            let Some(data) = event.data else {
                return Ok(());
            };
            let message = serde_json::from_str(&data)
                .map_err(|_| LegacySseError("legacy SSE message was malformed"))?;
            incoming
                .send(message)
                .await
                .map_err(|_| LegacySseError("legacy SSE transport is closed"))?;
        }
        _ => {}
    }
    Ok(())
}

fn validated_url(value: &str) -> Result<Url, LegacySseError> {
    let url = Url::parse(value).map_err(|_| LegacySseError("legacy SSE URL is invalid"))?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(LegacySseError(
            "legacy SSE URL must be credential-free HTTP(S)",
        ));
    }
    Ok(url)
}

fn resolve_endpoint(event_url: &Url, value: &str) -> Result<Url, LegacySseError> {
    let value = value.trim();
    if value.is_empty() || value.len() > MAX_ENDPOINT_BYTES {
        return Err(LegacySseError("legacy SSE endpoint is invalid"));
    }
    let endpoint = event_url
        .join(value)
        .map_err(|_| LegacySseError("legacy SSE endpoint is invalid"))?;
    if !endpoint.username().is_empty()
        || endpoint.password().is_some()
        || !same_origin(event_url, &endpoint)
    {
        return Err(LegacySseError(
            "legacy SSE endpoint must use the configured origin",
        ));
    }
    Ok(endpoint)
}

fn same_origin(left: &Url, right: &Url) -> bool {
    left.scheme() == right.scheme()
        && left.host_str() == right.host_str()
        && left.port_or_known_default() == right.port_or_known_default()
}

fn header_map(headers: HashMap<HeaderName, HeaderValue>) -> HeaderMap {
    headers.into_iter().collect()
}

trait ConnectionResultExt {
    fn unwrap_err_or_closed(self) -> LegacySseError;
}

impl ConnectionResultExt for Result<(), LegacySseError> {
    fn unwrap_err_or_closed(self) -> LegacySseError {
        match self {
            Ok(()) => LegacySseError("legacy SSE event stream closed before setup"),
            Err(error) => error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    #[test]
    fn resolves_only_credential_free_same_origin_endpoints() {
        let base = Url::parse("https://example.com/events").unwrap();
        assert_eq!(
            resolve_endpoint(&base, "/message?session=1")
                .unwrap()
                .as_str(),
            "https://example.com/message?session=1"
        );
        assert!(resolve_endpoint(&base, "https://other.example/message").is_err());
        assert!(resolve_endpoint(&base, "https://user:pass@example.com/message").is_err());
        assert!(resolve_endpoint(&base, "http://example.com/message").is_err());
    }

    #[test]
    fn validates_event_stream_urls() {
        assert!(validated_url("https://example.com/events").is_ok());
        assert!(validated_url("file:///tmp/events").is_err());
        assert!(validated_url("https://secret@example.com/events").is_err());
    }

    #[tokio::test]
    async fn connects_posts_and_receives_over_legacy_sse() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut events, _) = mimir_test_support::accept_request(&listener).await;
            let get = read_request(&mut events).await;
            assert!(get.starts_with("GET /events HTTP/1.1"));
            assert!(get.to_ascii_lowercase().contains("x-fixture: marker"));
            events
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n",
                )
                .await
                .unwrap();
            write_chunk(&mut events, "event: endpoint\ndata: /message\n\n").await;

            let (mut post, _) = mimir_test_support::accept_request(&listener).await;
            let request = read_request(&mut post).await;
            assert!(request.starts_with("POST /message HTTP/1.1"));
            assert!(request.contains("notifications/initialized"));
            assert!(request.to_ascii_lowercase().contains("x-fixture: marker"));
            post.write_all(
                b"HTTP/1.1 202 Accepted\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            )
            .await
            .unwrap();

            write_chunk(
                &mut events,
                "event: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/tools/list_changed\"}\n\n",
            )
            .await;
            events.write_all(b"0\r\n\r\n").await.unwrap();
        });

        let headers = HashMap::from([(
            HeaderName::from_static("x-fixture"),
            HeaderValue::from_static("marker"),
        )]);
        let cancel = CancellationToken::new();
        let mut transport =
            LegacySseTransport::connect(&format!("http://{address}/events"), headers, cancel)
                .await
                .unwrap();
        let outbound: TxJsonRpcMessage<RoleClient> = serde_json::from_value(serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .unwrap();
        transport.send(outbound).await.unwrap();
        let incoming = tokio::time::timeout(Duration::from_secs(2), transport.receive())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value(incoming).unwrap()["method"],
            "notifications/tools/list_changed"
        );
        transport.close().await.unwrap();
        server.await.unwrap();
    }

    async fn read_request(stream: &mut TcpStream) -> String {
        let mut bytes = Vec::new();
        let mut buffer = [0_u8; 1024];
        let header_end = loop {
            let read = stream.read(&mut buffer).await.unwrap();
            assert!(read > 0, "request closed before headers");
            bytes.extend_from_slice(&buffer[..read]);
            if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                break end + 4;
            }
        };
        let headers = String::from_utf8_lossy(&bytes[..header_end]);
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().unwrap())
            })
            .unwrap_or(0);
        while bytes.len() < header_end + content_length {
            let read = stream.read(&mut buffer).await.unwrap();
            assert!(read > 0, "request closed before body");
            bytes.extend_from_slice(&buffer[..read]);
        }
        String::from_utf8(bytes[..header_end + content_length].to_vec()).unwrap()
    }

    async fn write_chunk(stream: &mut TcpStream, value: &str) {
        stream
            .write_all(format!("{:x}\r\n{value}\r\n", value.len()).as_bytes())
            .await
            .unwrap();
        stream.flush().await.unwrap();
    }
}
