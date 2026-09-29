//! `mimir-test-support`: shared provider test doubles for crate tests.
//!
//! These doubles were previously reimplemented per test module. They are
//! dev-only dependencies; no production crate depends on this one.

#![warn(clippy::pedantic)]

mod accept;
mod capturing;
mod guest;
pub mod native_vcr;
mod noop;
mod pending;
mod runtime_context;
pub mod transport;

pub use accept::accept_request;
pub use capturing::{CapturingProvider, streaming_text_response_with_input};
pub use guest::{guest, guest_path};
pub use noop::NoopProvider;
pub use pending::PendingProvider;
pub use runtime_context::{RuntimeContextUpdate, current_runtime_context, runtime_context_update};
pub use transport::{
    NormalizationRule, RecordingServer, ReplayServer, TransportError, TransportOptions,
};
