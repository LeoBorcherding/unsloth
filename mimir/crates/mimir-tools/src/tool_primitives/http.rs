//! Bounded, cancellable HTTP transport shared by the web tools.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use reqwest::{Method, Url, header::HeaderMap};
use serde_json::Value;

use crate::ToolContext;

const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_ERROR_BYTES: usize = 16 * 1024;
const MAX_REDIRECTS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetworkPolicy {
    /// Direct, user-requested fetches can access local development servers.
    Any,
    /// Discovered sources must not reach local services or cloud metadata.
    PublicOnly,
}

#[derive(Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub final_url: String,
    pub content_type: String,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn text(&self) -> String {
        let label = self.content_type.split(';').find_map(|part| {
            let (name, value) = part.trim().split_once('=')?;
            name.eq_ignore_ascii_case("charset")
                .then(|| value.trim().trim_matches(['\'', '"']))
        });
        let encoding = label
            .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
            .unwrap_or(encoding_rs::UTF_8);
        encoding.decode(&self.body).0.into_owned()
    }
}

pub fn validate_url(value: &str) -> Result<Url, String> {
    let url = Url::parse(value).map_err(|_| "Invalid HTTP(S) URL".to_string())?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err("Only HTTP(S) URLs with a host are supported".into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("Credentials in URLs are not allowed".into());
    }
    Ok(url)
}

fn public_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => {
            let [a, b, c, _] = ip.octets();
            !(ip.is_private()
                || ip.is_loopback()
                || ip.is_link_local()
                || ip.is_broadcast()
                || ip.is_documentation()
                || ip.is_unspecified()
                || a == 0
                || a >= 224
                || (a == 100 && (64..=127).contains(&b))
                || (a == 192 && b == 0 && c == 0)
                || (a == 198 && (b == 18 || b == 19)))
        }
        IpAddr::V6(ip) => {
            if let Some(v4) = ip.to_ipv4_mapped() {
                return public_address(IpAddr::V4(v4));
            }
            let segments = ip.segments();
            // Conservatively allow global unicast, excluding documentation and
            // special-purpose protocol assignments (including transition ranges).
            segments[0] & 0xe000 == 0x2000
                && !(segments[0] == 0x2001 && (segments[1] < 0x0200 || segments[1] == 0x0db8))
                && segments[0] != 0x2002
                && !(segments[0] == 0x3fff && segments[1] < 0x1000)
        }
    }
}

/// Resolve `url`'s host once and require every answer to be public.
async fn public_addresses(url: &Url) -> Result<(&str, Vec<SocketAddr>), String> {
    let host = url.host_str().ok_or("URL is missing a host")?;
    let host = host.trim_matches(['[', ']']);
    let port = url.port_or_known_default().ok_or("URL has no port")?;
    let addresses: Vec<SocketAddr> = if let Ok(ip) = host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, port)]
    } else {
        tokio::net::lookup_host((host, port))
            .await
            .map_err(|_| "DNS lookup failed".to_string())?
            .collect()
    };
    if addresses.is_empty()
        || addresses
            .iter()
            .any(|address| !public_address(address.ip()))
    {
        return Err(
            "Public web requests cannot access private or special-purpose addresses".into(),
        );
    }
    Ok((host, addresses))
}

/// Whether `url` resolves only to public addresses, so a remote service may
/// be asked to read it.
pub async fn is_public(url: &Url) -> bool {
    public_addresses(url).await.is_ok()
}

async fn client_for(url: &Url, policy: NetworkPolicy) -> Result<reqwest::Client, String> {
    let mut builder = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .user_agent(concat!(
            "Mimir/",
            env!("CARGO_PKG_VERSION"),
            " (coding assistant)"
        ));
    if policy == NetworkPolicy::PublicOnly {
        // Pin the connection to the validated answers. A second DNS lookup
        // would reintroduce rebinding.
        let (host, addresses) = public_addresses(url).await?;
        builder = builder.no_proxy().resolve_to_addrs(host, &addresses);
    }
    builder
        .build()
        .map_err(|_| "Could not construct HTTP client".into())
}

/// Execute one logical request, with a single budget covering DNS, redirects,
/// headers and streaming body reads. Credentials are never redirected.
pub async fn request(
    method: Method,
    url: &str,
    headers: HeaderMap,
    body: Option<Value>,
    policy: NetworkPolicy,
    ctx: &ToolContext,
) -> Result<HttpResponse, String> {
    let timeout = ctx
        .invocation_deadline
        .map_or(Duration::from_secs(30), |deadline| {
            deadline.remaining().min(Duration::from_secs(30))
        });
    tokio::select! {
        biased;
        () = ctx.cancel_token.cancelled() => Err("Web request cancelled".into()),
        result = tokio::time::timeout(timeout, async {
            let _permit = ctx.tool_runtime.web.requests.acquire().await.map_err(|_| "Web runtime closed")?;
            request_inner(method, url, headers, body, policy).await
        }) => {
            result.map_err(|_| "Web request deadline exceeded".to_string())?
        }
    }
}

async fn request_inner(
    method: Method,
    url: &str,
    headers: HeaderMap,
    body: Option<Value>,
    policy: NetworkPolicy,
) -> Result<HttpResponse, String> {
    let mut url = validate_url(url)?;
    for hop in 0..=MAX_REDIRECTS {
        let client = client_for(&url, policy).await?;
        let mut request = client
            .request(method.clone(), url.clone())
            .headers(headers.clone());
        request = match &body {
            Some(body) => request.json(body),
            None => request,
        };
        let mut response = request.send().await.map_err(|error| {
            // reqwest errors can contain complete URLs. Do not leak signed URLs.
            format!("HTTP request failed: {}", error.without_url())
        })?;
        let status = response.status();
        if matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308) {
            if method != Method::GET || !headers.is_empty() {
                return Err(
                    "Redirects of authenticated or non-GET requests are not supported".into(),
                );
            }
            if hop == MAX_REDIRECTS {
                return Err("Too many HTTP redirects".into());
            }
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or("Redirect has no valid Location")?;
            url = validate_url(
                url.join(location)
                    .map_err(|_| "Invalid redirect URL")?
                    .as_str(),
            )?;
            continue;
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string();
        let limit = if status.is_success() {
            MAX_BODY_BYTES
        } else {
            MAX_ERROR_BYTES
        };
        if status.is_success()
            && response
                .content_length()
                .is_some_and(|len| len > limit as u64)
        {
            return Err(format!("HTTP response exceeds the {limit}-byte limit"));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "Failed reading HTTP response")?
        {
            if bytes.len().saturating_add(chunk.len()) > limit {
                if status.is_success() {
                    return Err(format!("HTTP response exceeds the {limit}-byte limit"));
                }
                bytes.extend_from_slice(&chunk[..limit - bytes.len()]);
                break;
            }
            bytes.extend_from_slice(&chunk);
        }
        return Ok(HttpResponse {
            status: status.as_u16(),
            final_url: url.to_string(),
            content_type,
            body: bytes,
        });
    }
    unreachable!("redirect loop returns at its limit")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn url_and_address_policy() {
        for url in [
            "file:///etc/passwd",
            "http://user:secret@example.com",
            "data:text/plain,hi",
        ] {
            assert!(validate_url(url).is_err());
        }
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "169.254.169.254",
            "100.64.0.1",
            "192.0.2.1",
            "::1",
            "::ffff:127.0.0.1",
            "2002:7f00:1::",
            "fc00::1",
        ] {
            assert!(!public_address(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["8.8.8.8", "2606:4700:4700::1111"] {
            assert!(public_address(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn response_decodes_declared_charset() {
        let response = HttpResponse {
            status: 200,
            final_url: String::new(),
            content_type: "text/plain; charset=windows-1252".into(),
            body: vec![0x63, 0x61, 0x66, 0xe9],
        };
        assert_eq!(response.text(), "café");
    }

    async fn serve(response: &'static str) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
            let mut buffer = [0; 2048];
            assert!(stream.read(&mut buffer).await.unwrap() > 0);
            stream.write_all(response.as_bytes()).await.unwrap();
        });
        (url, task)
    }

    #[tokio::test]
    async fn bounded_body_and_public_policy() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let (url, task) = serve("HTTP/1.1 200 OK\r\nContent-Length: 99999999\r\n\r\n").await;
        assert!(
            request(
                Method::GET,
                &url,
                HeaderMap::new(),
                None,
                NetworkPolicy::Any,
                &ctx
            )
            .await
            .unwrap_err()
            .contains("limit")
        );
        task.await.unwrap();
        assert!(
            request(
                Method::GET,
                "http://127.0.0.1:9",
                HeaderMap::new(),
                None,
                NetworkPolicy::PublicOnly,
                &ctx
            )
            .await
            .unwrap_err()
            .contains("private")
        );
    }

    #[tokio::test]
    async fn cancellation_and_chunked_body() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let (url, task) = serve("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/plain\r\n\r\n5\r\nhello\r\n0\r\n\r\n").await;
        let response = request(
            Method::GET,
            &url,
            HeaderMap::new(),
            None,
            NetworkPolicy::Any,
            &ctx,
        )
        .await
        .unwrap();
        assert_eq!(response.text(), "hello");
        task.await.unwrap();
        ctx.cancel_token.cancel();
        assert!(
            request(
                Method::GET,
                "http://127.0.0.1:9",
                HeaderMap::new(),
                None,
                NetworkPolicy::Any,
                &ctx
            )
            .await
            .unwrap_err()
            .contains("cancelled")
        );
    }

    #[tokio::test]
    async fn stalled_body_observes_deadline_and_cancellation() {
        for cancelled in [false, true] {
            let mut ctx = crate::test_support::tool_context(std::env::temp_dir());
            ctx.invocation_deadline = Some(crate::InvocationDeadline::new(
                tokio::time::Instant::now() + Duration::from_millis(80),
            ));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let token = ctx.cancel_token.clone();
            let server = tokio::spawn(async move {
                let (mut socket, _) = mimir_test_support::accept_request(&listener).await;
                let mut buffer = [0; 1024];
                assert!(socket.read(&mut buffer).await.unwrap() > 0);
                socket
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nx")
                    .await
                    .unwrap();
                if cancelled {
                    token.cancel();
                }
                assert_eq!(
                    tokio::time::timeout(Duration::from_secs(2), socket.read(&mut buffer))
                        .await
                        .unwrap()
                        .unwrap(),
                    0
                );
            });
            let error = request(
                Method::GET,
                &url,
                HeaderMap::new(),
                None,
                NetworkPolicy::Any,
                &ctx,
            )
            .await
            .unwrap_err();
            assert!(
                error.contains(if cancelled { "cancelled" } else { "deadline" }),
                "{error}"
            );
            server.await.unwrap();
        }
    }

    #[tokio::test]
    async fn redirects_validate_credentials_and_do_not_forward_headers() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let (url, server) = serve("HTTP/1.1 302 Found\r\nLocation: http://user:secret@example.org\r\nContent-Length: 0\r\n\r\n").await;
        let error = request(
            Method::GET,
            &url,
            HeaderMap::new(),
            None,
            NetworkPolicy::Any,
            &ctx,
        )
        .await
        .unwrap_err();
        assert!(error.contains("Credentials"));
        server.await.unwrap();
        let (url, server) = serve("HTTP/1.1 307 Temporary Redirect\r\nLocation: https://example.org\r\nContent-Length: 0\r\n\r\n").await;
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer test-secret".parse().unwrap());
        let error = request(Method::POST, &url, headers, None, NetworkPolicy::Any, &ctx)
            .await
            .unwrap_err();
        assert!(error.contains("Redirects"));
        assert!(!error.contains("test-secret"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn provider_body_is_encoded_as_json() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut socket, _) = mimir_test_support::accept_request(&listener).await;
            let mut bytes = Vec::new();
            loop {
                let mut chunk = [0; 1024];
                let count = socket.read(&mut chunk).await.unwrap();
                assert!(count > 0);
                bytes.extend_from_slice(&chunk[..count]);
                if bytes.ends_with(br#"{"query":"C++ & Rust"}"#) {
                    break;
                }
                assert!(bytes.len() < 4096);
            }
            let request = String::from_utf8(bytes).unwrap();
            assert!(request.starts_with("POST / HTTP/1.1"));
            assert!(
                request
                    .to_ascii_lowercase()
                    .contains("content-type: application/json")
            );
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
        });
        let body = serde_json::json!({"query": "C++ & Rust"});
        let response = request(
            Method::POST,
            &url,
            HeaderMap::new(),
            Some(body),
            NetworkPolicy::Any,
            &ctx,
        )
        .await
        .unwrap();
        assert_eq!(response.text(), "ok");
        server.await.unwrap();
    }
}
