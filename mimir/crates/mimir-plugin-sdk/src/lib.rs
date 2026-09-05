//! Build Mimir plugins as WebAssembly components with ordinary Cargo projects.

#[allow(
    clippy::all,
    clippy::pedantic,
    reason = "wit-bindgen owns generated ABI code"
)]
pub mod bindings {
    include!(concat!(env!("OUT_DIR"), "/sdk_bindings.rs"));
}

#[doc(hidden)]
#[allow(
    clippy::all,
    clippy::pedantic,
    reason = "wit-bindgen owns generated ABI code"
)]
pub mod __exports {
    include!(concat!(env!("OUT_DIR"), "/exports.rs"));
}

include!(concat!(env!("OUT_DIR"), "/export-macro.rs"));

pub use bindings::mimir::plugin_runtime as raw;
pub use schemars;
pub use serde;
pub use serde_json;
pub use wit_bindgen;

/// The canonical component contract, also used to generate host bindings.
pub const WIT: &str = include_str!("../wit/plugin.wit");

/// Generated callback traits for authors using the raw contract directly.
pub mod exports {
    include!(concat!(env!("OUT_DIR"), "/export-aliases.rs"));
}

pub use bindings::{wit_future, wit_stream};
pub use raw::plugin_runtime::CallContext as Context;
mod plugin;
pub use plugin::*;
pub mod json;
mod macros;

/// Drives a callback until it completes or its invocation is cancelled.
#[doc(hidden)]
pub async fn __cancellable<T>(
    context: &Context,
    future: impl std::future::Future<Output = T>,
) -> Option<T> {
    use std::{
        future::{Future, poll_fn},
        pin::pin,
        task::Poll,
    };
    let mut cancelled = pin!(context.cancelled());
    let mut future = pin!(future);
    poll_fn(|cx| {
        if cancelled.as_mut().poll(cx).is_ready() {
            Poll::Ready(None)
        } else {
            future.as_mut().poll(cx).map(Some)
        }
    })
    .await
}
