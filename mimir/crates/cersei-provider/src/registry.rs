//! Provider and model registry data.
//!
//! The registry owns provider metadata, resolves provider/model pairs, and
//! centralizes adapter construction.

mod auth;
mod builder;
mod catalog;
mod models_dev;
mod profiles;

mod registry_impl;
mod spec;

#[cfg(test)]
mod tests;

pub use auth::{AuthStore, OAuthCredential, ProviderCredential, ResolvedAuth};
pub use registry_impl::{ProviderRegistry, estimate_cost, pricing_for_model};
pub use spec::{
    ApiFormat, AuthRequirement, CostEstimate, CredentialKind, HeaderSpec, ModelModality,
    ModelPricing, ModelRow, ModelSpec, ProviderSpec, ReasoningEffort, ResolvedModel,
    ThinkingLevelMap, TokenPricing,
};
