//! Policy-free composition primitives for Mimir runtime behavior.
//!
//! Hosts own a [`Context`] and mount native [`Component`] definitions into it.
//! Components receive only an owner-bound [`ActivationScope`], which limits
//! service access to declared requirements and owns every installed [`Effect`]
//! and child mount. Retiring a [`MountHandle`] awaits that owner's recoveries in
//! reverse installation order without restoring or replacing foreign state.

mod context;
mod effect;
mod service;

pub use context::{
    ActivationScope, BoxError, Component, ComponentResult, Context, ContextBuilder, ContextError,
    MountHandle, MountId,
};
pub use effect::{AppliedEffect, Effect};
pub use service::{ComponentSpec, ServiceKey};

#[cfg(test)]
mod tests;
