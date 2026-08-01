//! Shared non-interactive Mimir session runtime.

mod events;

mod host;

pub(crate) use events::SessionEventPersistence;
#[cfg(test)]
pub(crate) use host::next_subagent_follow_up_for;

pub(crate) use host::{SessionHost, SessionHostFollowUp, SessionHostOpen};
