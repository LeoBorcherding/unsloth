//! Mimir-native subagent definitions and model selection.

pub(crate) mod assignment;
pub(crate) mod catalog;
pub(crate) mod definition;
pub(crate) mod model;
pub(crate) mod review_context;

pub(crate) mod prompt;
pub(crate) mod roles;
pub(crate) mod runs;
pub(crate) mod runtime;
#[cfg(test)]
pub(crate) mod test_support;
pub(crate) mod tools;

// Rust guideline compliant 2026-02-21
