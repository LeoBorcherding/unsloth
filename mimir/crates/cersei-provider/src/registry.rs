//! Provider and model registry data.
//!
//! The registry owns provider metadata, resolves provider/model pairs, and
//! centralizes adapter construction.

mod auth;
mod builder;
mod catalog;
mod registry_impl;
mod spec;

#[cfg(test)]
mod tests;

pub use auth::{AuthStore, OAuthCredential, ProviderCredential, ResolvedAuth};
pub use registry_impl::{ProviderRegistry, estimate_cost, pricing_for_model};
pub use spec::{
    ApiFormat, AuthRequirement, CostEstimate, CredentialKind, HeaderSpec, ModelPricing, ModelRow,
    ModelSpec, ProviderSpec, ResolvedModel, ThinkingLevelMap, TokenPricing,
};
