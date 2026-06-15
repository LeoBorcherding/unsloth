//! Codebase-memory sidecar protocol helpers.

use serde_json::Value;

/// Parses the final JSON line from codebase-memory output.
#[must_use]
pub fn parse_last_json_line(output: &str) -> Option<Value> {
    output
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str(line.trim()).ok())
}
