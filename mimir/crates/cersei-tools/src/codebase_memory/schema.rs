use serde_json::{Value, json};

use super::kind::CodebaseToolKind;

#[expect(
    clippy::too_many_lines,
    reason = "codebase mode JSON schemas are literal model-facing contracts"
)]
pub(super) fn input_schema(kind: CodebaseToolKind) -> Value {
    match kind {
        CodebaseToolKind::FindCode => json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Natural-language or keyword search for symbols, routes, concepts, and flows"
                },
                "name_pattern": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Regex against symbol/function/class names"
                },
                "qn_pattern": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Regex against fully qualified names"
                },
                "semantic_query": {
                    "type": "array",
                    "items": { "type": "string", "minLength": 1 },
                    "minItems": 1,
                    "description": "Keyword array for semantic search"
                },
                "label": {
                    "type": "string",
                    "description": "Optional indexed item label such as Function, Method, Class, Route"
                },
                "file_pattern": {
                    "type": "string",
                    "description": "Optional file path regex/pattern for indexed code"
                },
                "relationship": { "type": "string" },
                "limit": { "type": "integer", "minimum": 1 },
                "offset": { "type": "integer", "minimum": 0 },
                "min_degree": { "type": "integer", "minimum": 0 },
                "max_degree": { "type": "integer", "minimum": 0 },
                "exclude_entry_points": { "type": "boolean" },
                "include_connected": { "type": "boolean" }
            },
            "anyOf": [
                { "required": ["query"] },
                { "required": ["name_pattern"] },
                { "required": ["qn_pattern"] },
                { "required": ["semantic_query"] }
            ]
        }),
        CodebaseToolKind::SearchText => json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Exact text or regex pattern to search"
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Preferred workspace-relative file/folder path; converted to an anchored path_filter regex"
                },
                "path_filter": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Advanced explicit regex for workspace-relative file paths; if both path and path_filter are provided, path_filter wins"
                },
                "regex": { "type": "boolean" },
                "mode": {
                    "type": "string",
                    "enum": ["compact", "full", "files"],
                    "description": "Output detail level"
                },
                "file_pattern": {
                    "type": "string",
                    "description": "Optional grep include glob such as *.rs"
                },
                "context": { "type": "integer", "minimum": 0 },
                "limit": { "type": "integer", "minimum": 1 }
            },
            "required": ["pattern"]
        }),
        CodebaseToolKind::OpenSymbol => json!({
            "type": "object",
            "properties": {
                "qualified_name": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Exact value from an `open:` anchor"
                },
                "include_neighbors": {
                    "type": "boolean",
                    "description": "Include nearby graph context"
                }
            },
            "required": ["qualified_name"]
        }),
        CodebaseToolKind::TraceSymbol => json!({
            "type": "object",
            "properties": {
                "function_name": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Function, method, or fully qualified symbol name to trace"
                },
                "mode": {
                    "type": "string",
                    "enum": ["calls", "data_flow", "cross_service"]
                },
                "direction": {
                    "type": "string",
                    "enum": ["inbound", "outbound", "both"]
                },
                "depth": { "type": "integer", "minimum": 1 },
                "parameter_name": { "type": "string" },
                "include_tests": { "type": "boolean" },
                "risk_labels": { "type": "boolean" }
            },
            "required": ["function_name"]
        }),
    }
}
