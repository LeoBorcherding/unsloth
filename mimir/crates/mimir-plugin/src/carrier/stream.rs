//! Transfer a host operation's bounded event channel into a component stream.
use mimir_types::metrics::Counter;
use std::{
    pin::Pin,
    task::{Context, Poll},
};
use tokio::sync::mpsc;
use wasmtime::{
    AsContextMut, StoreContextMut,
    component::{Destination, StreamProducer, StreamResult},
};

/// Events from a host channel, each counted as the guest takes it.
pub(super) struct Events<T>(pub(super) mpsc::Receiver<T>, pub(super) &'static Counter);

impl<T: Send + Sync + Unpin + 'static, D> StreamProducer<D> for Events<T> {
    type Item = T;
    type Buffer = Option<T>;

    fn poll_produce<'a>(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        mut store: StoreContextMut<'a, D>,
        mut destination: Destination<'a, T, Option<T>>,
        finish: bool,
    ) -> Poll<wasmtime::Result<StreamResult>> {
        if destination.remaining(store.as_context_mut()) == Some(0) {
            return Poll::Ready(Ok(StreamResult::Completed));
        }
        match self.0.poll_recv(cx) {
            Poll::Ready(Some(event)) => {
                self.1.increment();
                destination.set_buffer(Some(event));
                Poll::Ready(Ok(StreamResult::Completed))
            }
            Poll::Ready(None) => Poll::Ready(Ok(StreamResult::Dropped)),
            Poll::Pending if finish => Poll::Ready(Ok(StreamResult::Cancelled)),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Reserve host channel capacity before lifting a guest's next event.
pub(super) struct EventSink<T> {
    sender: tokio_util::sync::PollSender<T>,
    closed: Option<tokio::sync::oneshot::Sender<()>>,
}

impl<T: Send + 'static> EventSink<T> {
    pub(super) fn new(sender: mpsc::Sender<T>, closed: tokio::sync::oneshot::Sender<()>) -> Self {
        Self {
            sender: tokio_util::sync::PollSender::new(sender),
            closed: Some(closed),
        }
    }
}

impl<T> Drop for EventSink<T> {
    fn drop(&mut self) {
        if let Some(closed) = self.closed.take() {
            let _ = closed.send(());
        }
    }
}

impl<T: wasmtime::component::Lift + Send + 'static, D> wasmtime::component::StreamConsumer<D>
    for EventSink<T>
{
    type Item = T;
    fn poll_consume(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        mut store: StoreContextMut<D>,
        mut source: wasmtime::component::Source<T>,
        finish: bool,
    ) -> Poll<wasmtime::Result<StreamResult>> {
        match self.sender.poll_reserve(cx) {
            Poll::Ready(Ok(())) => {
                let mut value = None;
                source.read(&mut store, &mut value)?;
                if let Some(value) = value {
                    if self.sender.send_item(value).is_err() {
                        return Poll::Ready(Ok(StreamResult::Dropped));
                    }
                } else {
                    self.sender.abort_send();
                }
                Poll::Ready(Ok(StreamResult::Completed))
            }
            Poll::Ready(Err(_)) => Poll::Ready(Ok(StreamResult::Dropped)),
            Poll::Pending if finish => {
                self.sender.abort_send();
                Poll::Ready(Ok(StreamResult::Cancelled))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

pub(super) struct Completion<T>(pub(super) Option<tokio::sync::oneshot::Sender<T>>);

impl<T: wasmtime::component::Lift + Send + 'static, D> wasmtime::component::FutureConsumer<D>
    for Completion<T>
{
    type Item = T;
    fn poll_consume(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
        store: StoreContextMut<D>,
        mut source: wasmtime::component::Source<T>,
        _: bool,
    ) -> Poll<wasmtime::Result<()>> {
        let mut value = None;
        source.read(store, &mut value)?;
        if let Some(value) = value
            && let Some(sender) = self.0.take()
        {
            let _ = sender.send(value);
        }
        Poll::Ready(Ok(()))
    }
}
