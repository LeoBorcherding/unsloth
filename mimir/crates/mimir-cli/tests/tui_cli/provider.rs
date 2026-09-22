//! Synchronous loopback provider: each response is released by the PTY test.

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

use super::process::PtyProcess;

const IO_DEADLINE: Duration = Duration::from_secs(30);

pub(super) struct Provider {
    listener: TcpListener,
}

impl Provider {
    pub(super) fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind offline provider");
        listener.set_nonblocking(true).unwrap();
        Self { listener }
    }

    pub(super) fn base_url(&self) -> String {
        format!("http://{}/v1", self.listener.local_addr().unwrap())
    }

    pub(super) fn request(&self, tui: &PtyProcess) -> Request {
        let deadline = Instant::now() + IO_DEADLINE;
        let (mut reader, mut line) = loop {
            assert!(
                Instant::now() < deadline,
                "offline provider request deadline; screen:\n{}",
                tui.screen()
            );
            let stream = match self.listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(error) => panic!("accept offline provider request: {error}"),
            };
            stream.set_read_timeout(Some(IO_DEADLINE)).unwrap();
            stream.set_write_timeout(Some(IO_DEADLINE)).unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 || line.trim().is_empty() {
                // Startup probes connectivity without sending an HTTP request.
                continue;
            }
            if line.starts_with("HEAD / ") {
                // The provider's startup warm-up is not a model interaction.
                loop {
                    line.clear();
                    assert!(reader.read_line(&mut line).unwrap() > 0);
                    if line == "\r\n" {
                        break;
                    }
                }
                reader
                    .get_mut()
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .unwrap();
                continue;
            }
            break (reader, line);
        };
        assert!(
            line.starts_with("POST /v1/chat/completions "),
            "unexpected HTTP request: {line:?}"
        );
        let mut content_length = None;
        loop {
            line.clear();
            assert!(
                reader.read_line(&mut line).unwrap() > 0,
                "incomplete HTTP headers"
            );
            if line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':')
                && name.eq_ignore_ascii_case("content-length")
            {
                content_length = Some(value.trim().parse::<usize>().unwrap());
            }
        }
        let length = content_length.expect("provider request content length");
        assert!(length <= 4 * 1024 * 1024, "provider request exceeded limit");
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        Request {
            stream: reader.into_inner(),
            body: serde_json::from_slice(&body).unwrap(),
        }
    }
}

pub(super) struct Request {
    stream: TcpStream,
    pub(super) body: Value,
}

impl Request {
    pub(super) fn tool(self, id: &str, name: &str, arguments: &Value) {
        assert!(
            self.body["tools"]
                .as_array()
                .is_some_and(|tools| tools.iter().any(|tool| tool["function"]["name"] == name)),
            "tool {name:?} is not advertised: {}",
            self.body
        );
        self.respond(&json!({"choices":[{"delta":{"tool_calls":[{
            "index":0,"id":id,"type":"function",
            "function":{"name":name,"arguments":arguments.to_string()}
        }]},"finish_reason":"tool_calls"}]}));
    }

    pub(super) fn text(self, text: &str) {
        self.respond(&json!({"choices":[{"delta":{"content":text},"finish_reason":"stop"}]}));
    }

    fn respond(mut self, chunk: &Value) {
        let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
        write!(
            self.stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .expect("write offline provider response");
        self.stream.flush().unwrap();
    }
}
