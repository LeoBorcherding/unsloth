use std::future::Future;
use std::pin::Pin;

use crate::{BoxError, MountId};

type ApplyFuture<T> =
    Pin<Box<dyn Future<Output = Result<AppliedEffect<T>, BoxError>> + Send + 'static>>;
type Apply<T> = Box<dyn FnOnce(MountId) -> ApplyFuture<T> + Send + 'static>;
type RecoveryFuture = Pin<Box<dyn Future<Output = Result<(), BoxError>> + Send + 'static>>;
type Recover = Box<dyn FnOnce() -> RecoveryFuture + Send + 'static>;

/// An owner-attributed transformation that can only be applied by a scope.
///
/// The operation must return an [`AppliedEffect`] containing the exact inverse
/// for the transformation it accepted. [`ActivationScope::install`](crate::ActivationScope::install)
/// retains that inverse before exposing the output to the component.
pub struct Effect<T> {
    apply: Option<Apply<T>>,
}

impl<T> Effect<T>
where
    T: Send + 'static,
{
    pub fn new<F, Fut>(apply: F) -> Self
    where
        F: FnOnce(MountId) -> Fut + Send + 'static,
        Fut: Future<Output = Result<AppliedEffect<T>, BoxError>> + Send + 'static,
    {
        Self {
            apply: Some(Box::new(move |owner| Box::pin(apply(owner)))),
        }
    }

    pub(crate) async fn apply(mut self, owner: MountId) -> Result<AppliedEffect<T>, BoxError> {
        let apply = self
            .apply
            .take()
            .expect("an Effect is consumed by exactly one installation");
        apply(owner).await
    }
}

/// The observable output and exact asynchronous inverse of an applied effect.
pub struct AppliedEffect<T> {
    pub(crate) output: T,
    pub(crate) recovery: Recovery,
}

impl<T> AppliedEffect<T> {
    pub fn new<F, Fut>(output: T, recover: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), BoxError>> + Send + 'static,
    {
        Self {
            output,
            recovery: Recovery {
                recover: Some(Box::new(move || Box::pin(recover()))),
            },
        }
    }
}

pub(crate) struct Recovery {
    recover: Option<Recover>,
}

impl Recovery {
    pub(crate) async fn run(mut self) -> Result<(), BoxError> {
        let recover = self
            .recover
            .take()
            .expect("a retained recovery is consumed exactly once");
        recover().await
    }
}
