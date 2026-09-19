use futures::{Stream, StreamExt};
use mimir_types::{ProviderFailure, StreamEvent};
use std::{fmt::Display, time::Duration};
use tokio::sync::mpsc;

pub(crate) enum SseRead<T> {
    Item(T),
    End,
    Failed,
}

pub(crate) struct SseByteStream<S> {
    stream: S,
    buffer: Vec<u8>,
    idle_timeout: Duration,
    provider_name: &'static str,
}

impl<S> SseByteStream<S> {
    pub(crate) fn new(stream: S, idle_timeout: Duration, provider_name: &'static str) -> Self {
        Self {
            stream,
            buffer: Vec::new(),
            idle_timeout,
            provider_name,
        }
    }

    pub(crate) async fn next_data_line<B, E>(
        &mut self,
        tx: &mpsc::Sender<StreamEvent>,
    ) -> SseRead<String>
    where
        S: Stream<Item = std::result::Result<B, E>> + Unpin,
        B: AsRef<[u8]>,
        E: Display,
    {
        loop {
            match self.next_segment("\n", tx).await {
                SseRead::Item(line) => {
                    if let Some(data) = line.strip_prefix("data: ") {
                        return SseRead::Item(data.trim().to_string());
                    }
                }
                SseRead::End => return SseRead::End,
                SseRead::Failed => return SseRead::Failed,
            }
        }
    }

    pub(crate) async fn next_event<B, E>(
        &mut self,
        tx: &mpsc::Sender<StreamEvent>,
    ) -> SseRead<String>
    where
        S: Stream<Item = std::result::Result<B, E>> + Unpin,
        B: AsRef<[u8]>,
        E: Display,
    {
        self.next_segment("\n\n", tx).await
    }

    async fn next_segment<B, E>(
        &mut self,
        delimiter: &str,
        tx: &mpsc::Sender<StreamEvent>,
    ) -> SseRead<String>
    where
        S: Stream<Item = std::result::Result<B, E>> + Unpin,
        B: AsRef<[u8]>,
        E: Display,
    {
        loop {
            if let Some(pos) = self
                .buffer
                .windows(delimiter.len())
                .position(|bytes| bytes == delimiter.as_bytes())
            {
                // Decode a complete segment, never an arbitrary network chunk:
                // a UTF-8 character may span any number of incoming chunks.
                let segment = String::from_utf8_lossy(&self.buffer[..pos]).into_owned();
                self.buffer.drain(..pos + delimiter.len());
                return SseRead::Item(segment);
            }

            let next = tokio::select! {
                () = tx.closed() => return SseRead::Failed,
                next = tokio::time::timeout(self.idle_timeout, self.stream.next()) => next,
            };
            let chunk = match next {
                Ok(Some(chunk)) => chunk,
                Ok(None) => return SseRead::End,
                Err(_) => {
                    self.send_error(
                        tx,
                        format!(
                            "{} stream timed out after {}s without provider data",
                            self.provider_name,
                            self.idle_timeout.as_secs()
                        ),
                    )
                    .await;
                    return SseRead::Failed;
                }
            };

            match chunk {
                Ok(bytes) => {
                    self.buffer.extend_from_slice(bytes.as_ref());
                    let mut write = 0;
                    for read in 0..self.buffer.len() {
                        if self.buffer[read] == b'\r' && self.buffer.get(read + 1) == Some(&b'\n') {
                            continue;
                        }
                        self.buffer[write] = self.buffer[read];
                        write += 1;
                    }
                    self.buffer.truncate(write);
                }
                Err(error) => {
                    self.send_error(tx, error.to_string()).await;
                    return SseRead::Failed;
                }
            }
        }
    }

    async fn send_error(&self, tx: &mpsc::Sender<StreamEvent>, message: String) {
        let failure = ProviderFailure::retryable(message, None);
        let _ = tx.send(StreamEvent::Error { failure }).await;
    }
}

macro_rules! drive_sse {
    ($next:expr, $item:ident, $end:expr, $body:block) => {
        loop {
            let $item = match $next.await {
                $crate::sse::SseRead::Item(item) => item,
                $crate::sse::SseRead::End => $end,
                $crate::sse::SseRead::Failed => return,
            };
            $body
        }
    };
}

pub(crate) use drive_sse;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn utf8_survives_every_network_split() {
        let wire = "data: café 🦀 東京\r\n\r\ndata: done\r\n\r\n".as_bytes();
        for split in 1..wire.len() {
            let chunks = [wire[..split].to_vec(), wire[split..].to_vec()];
            let stream = futures::stream::iter(chunks.into_iter().map(Ok::<_, String>));
            let (tx, _rx) = channel();
            let mut reader = SseByteStream::new(stream, Duration::from_secs(1), "test");
            assert!(
                matches!(reader.next_event(&tx).await, SseRead::Item(event) if event == "data: café 🦀 東京"),
                "UTF-8 event corrupted at byte split {split}"
            );
            assert!(
                matches!(reader.next_event(&tx).await, SseRead::Item(event) if event == "data: done")
            );
            assert!(matches!(reader.next_event(&tx).await, SseRead::End));
        }
    }

    #[tokio::test]
    async fn data_lines_preserve_utf8_in_single_byte_chunks() {
        let stream = futures::stream::iter(
            "data: café 🦀\r\ndata: 東京\n"
                .bytes()
                .map(|byte| Ok::<_, String>([byte])),
        );
        let (tx, _rx) = channel();
        let mut reader = SseByteStream::new(stream, Duration::from_secs(1), "test");
        assert!(
            matches!(reader.next_data_line(&tx).await, SseRead::Item(line) if line == "café 🦀")
        );
        assert!(matches!(reader.next_data_line(&tx).await, SseRead::Item(line) if line == "東京"));
        assert!(matches!(reader.next_data_line(&tx).await, SseRead::End));
    }

    fn channel() -> (mpsc::Sender<StreamEvent>, mpsc::Receiver<StreamEvent>) {
        mpsc::channel(4)
    }
    #[tokio::test]
    async fn split_event_delimiters_are_reassembled_matrix() {
        let cases = [
            (
                "split_delimiter_is_reassembled",
                vec![b"data: one\n".to_vec(), b"\n".to_vec()],
                vec!["data: one"],
            ),
            (
                "crlf_delimiter_split_across_chunks_is_reassembled",
                vec![b"data: one\r\n\r".to_vec(), b"\ndata: two\r\n\r\n".to_vec()],
                vec!["data: one", "data: two"],
            ),
        ];

        for (label, chunks, expected_events) in cases {
            let stream = futures::stream::iter(chunks.into_iter().map(Ok::<_, String>));
            let (tx, _rx) = channel();
            let mut reader = SseByteStream::new(stream, Duration::from_secs(1), "test");
            for expected in expected_events {
                assert!(
                    matches!(reader.next_event(&tx).await, SseRead::Item(event) if event == expected),
                    "{label}: expected event {expected:?}"
                );
            }
            assert!(
                matches!(reader.next_event(&tx).await, SseRead::End),
                "{label}: expected stream end after all events"
            );
        }
    }

    #[tokio::test]
    async fn multiple_events_are_returned_in_order() {
        let stream = futures::stream::iter([Ok::<_, String>(b"first\n\nsecond\n\n".to_vec())]);
        let (tx, _rx) = channel();
        let mut reader = SseByteStream::new(stream, Duration::from_secs(1), "test");
        assert!(matches!(reader.next_event(&tx).await, SseRead::Item(event) if event == "first"));
        assert!(matches!(reader.next_event(&tx).await, SseRead::Item(event) if event == "second"));
    }

    #[tokio::test]
    async fn partial_eof_does_not_emit_an_event() {
        let stream = futures::stream::iter([Ok::<_, String>(b"partial".to_vec())]);
        let (tx, _rx) = channel();
        let mut reader = SseByteStream::new(stream, Duration::from_secs(1), "test");
        assert!(matches!(reader.next_event(&tx).await, SseRead::End));
    }

    #[tokio::test]
    async fn source_error_is_forwarded() {
        let stream = futures::stream::iter([Err::<Vec<u8>, _>("source failed")]);
        let (tx, mut rx) = channel();
        let mut reader = SseByteStream::new(stream, Duration::from_secs(1), "test");
        assert!(matches!(reader.next_event(&tx).await, SseRead::Failed));
        assert!(
            matches!(rx.recv().await, Some(StreamEvent::Error { failure }) if failure.message == "source failed" && failure.is_retryable())
        );
    }

    #[tokio::test]
    async fn idle_timeout_is_forwarded_without_real_sleep() {
        let stream = futures::stream::pending::<std::result::Result<Vec<u8>, String>>();
        let (tx, mut rx) = channel();
        let mut reader = SseByteStream::new(stream, Duration::ZERO, "test");
        assert!(matches!(reader.next_event(&tx).await, SseRead::Failed));
        assert!(
            matches!(rx.recv().await, Some(StreamEvent::Error { failure }) if failure.message == "test stream timed out after 0s without provider data")
        );
    }

    #[tokio::test]
    async fn receiver_closure_stops_pending_source() {
        let stream = futures::stream::pending::<std::result::Result<Vec<u8>, String>>();
        let (tx, rx) = channel();
        drop(rx);
        let mut reader = SseByteStream::new(stream, Duration::from_mins(1), "test");
        assert!(matches!(reader.next_event(&tx).await, SseRead::Failed));
    }
}
