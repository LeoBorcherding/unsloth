use cersei_types::{ProviderFailure, ProviderFailureKind, StreamEvent};
use futures::{Stream, StreamExt};
use std::{fmt::Display, time::Duration};
use tokio::sync::mpsc;

pub(crate) enum SseRead<T> {
    Item(T),
    End,
    Failed,
}

pub(crate) struct SseByteStream<S> {
    stream: S,
    buffer: String,
    idle_timeout: Duration,
    provider_name: &'static str,
}

impl<S> SseByteStream<S> {
    pub(crate) fn new(stream: S, idle_timeout: Duration, provider_name: &'static str) -> Self {
        Self {
            stream,
            buffer: String::new(),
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
            if let Some(pos) = self.buffer.find(delimiter) {
                let segment = self.buffer[..pos].to_string();
                self.buffer = self.buffer[pos + delimiter.len()..].to_string();
                return SseRead::Item(segment);
            }

            let chunk = match tokio::time::timeout(self.idle_timeout, self.stream.next()).await {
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
                Ok(bytes) => self
                    .buffer
                    .push_str(&String::from_utf8_lossy(bytes.as_ref())),
                Err(error) => {
                    self.send_error(tx, error.to_string()).await;
                    return SseRead::Failed;
                }
            }
        }
    }

    async fn send_error(&self, tx: &mpsc::Sender<StreamEvent>, message: String) {
        let failure = ProviderFailure::new(ProviderFailureKind::Transport, message, None);
        let _ = tx.send(StreamEvent::Error { failure }).await;
    }
}
