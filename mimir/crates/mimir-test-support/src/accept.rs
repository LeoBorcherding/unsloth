//! Fake servers must not mistake local port scanners for their client.

use std::{net::SocketAddr, time::Duration};

use tokio::net::{TcpListener, TcpStream};

/// Accept the next connection that sends a request. Connections that close or
/// stay silent without sending anything, or that only send a `HEAD` probe,
/// are dropped: some machines probe freshly bound localhost ports. Connections
/// are classified concurrently, so a silent probe never delays the client.
///
/// # Panics
///
/// Panics when the listener fails or no request arrives within 30 seconds, so
/// a client that never sends fails its test instead of hanging it.
pub async fn accept_request(listener: &TcpListener) -> (TcpStream, SocketAddr) {
    let mut pending = tokio::task::JoinSet::new();
    let accept = async {
        loop {
            tokio::select! {
                accepted = listener.accept() => {
                    let (stream, address) = accepted.expect("accept connection");
                    pending.spawn(async move {
                        (!is_probe(&stream).await).then_some((stream, address))
                    });
                }
                Some(classified) = pending.join_next() => {
                    if let Some(request) = classified.expect("classify connection") {
                        return request;
                    }
                }
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(30), accept)
        .await
        .expect("no request arrived within 30 seconds")
}

async fn is_probe(stream: &TcpStream) -> bool {
    let mut head = [0; 4];
    let peek = async {
        loop {
            match stream.peek(&mut head).await {
                Ok(0) | Err(_) => return true,
                Ok(read) if read >= 4 || !b"HEAD".starts_with(&head[..read]) => {
                    return &head == b"HEAD";
                }
                Ok(_) => tokio::time::sleep(Duration::from_millis(5)).await,
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(5), peek)
        .await
        .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[tokio::test]
    async fn skips_silent_and_head_probes() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let client = tokio::spawn(async move {
            let silent = TcpStream::connect(address).await.unwrap();
            drop(TcpStream::connect(address).await.unwrap());
            let mut probe = TcpStream::connect(address).await.unwrap();
            probe.write_all(b"HEAD / HTTP/1.1\r\n\r\n").await.unwrap();
            let mut real = TcpStream::connect(address).await.unwrap();
            real.write_all(b"GET /real HTTP/1.1\r\n\r\n").await.unwrap();
            (silent, probe, real)
        });
        // The silent connection stays open; it must not delay the real one.
        let (mut stream, _) =
            tokio::time::timeout(Duration::from_secs(2), accept_request(&listener))
                .await
                .expect("a silent probe delayed the request");
        let mut request = [0; 9];
        stream.read_exact(&mut request).await.unwrap();
        assert_eq!(&request, b"GET /real");
        drop(client.await.unwrap());
    }
}
