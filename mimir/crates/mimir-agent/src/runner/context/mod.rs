mod manager;
mod repair;
#[cfg(test)]
mod tests;
mod visibility;

pub(super) use manager::ContextManager;
#[cfg(test)]
pub(super) use visibility::{ContextVisibilityState, context_visibility_from_details};
pub(super) use visibility::{write_canonical_tool_metadata, write_context_visibility_for_result};

pub(super) fn normalized_path(path: &str, working_dir: &std::path::Path) -> String {
    let resolved = mimir_tools::tool_primitives::fs::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}
