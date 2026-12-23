//! Policy-free composition primitives for Mimir runtime behavior.
//!
//! Hosts own a [`Context`] and mount native [`Component`] definitions into it.
//! Components receive only an owner-bound [`ActivationScope`], which limits
//! access to declared services, stages declared provisions, and owns every
//! installed [`Effect`] and child mount. Durable mounts react to provider
//! generation changes while exact recovery preserves foreign work.

mod context;
mod effect;
mod service;

pub use context::{
    ActivationScope, BoxError, Component, ComponentResult, Context, ContextDiagnostic,
    ContextError, ContextQuiescenceGuard, DependencyCycle, DiagnosticStage, MountHandle, MountId,
    Retirement, ServiceBorrow, UseGate, UseLease, UseRejected,
};
pub use effect::{AppliedEffect, Effect};
pub use service::{ComponentSpec, ServiceKey};

#[cfg(test)]
mod tests;
