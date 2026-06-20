use serde_json::{Value, json};

use super::kind::CodebaseToolKind;

#[expect(
    clippy::too_many_lines,
    reason = "Graph Mode JSON schemas are literal model-facing contracts"
)]
pub(super) fn input_schema(kind: CodebaseToolKind) -> Value {
    match kind {
        CodebaseToolKind::FindCodeContext => json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Task-focused code discovery query. Use natural language or key identifiers."
                },
                "why_needed": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Short reason this search is needed. Use first source evidence only before any source was inspected; after that, name the missing fact or delivery step this can change. Do not use for curiosity or broad mapping."
                },
                "intent": {
                    "type": "string",
                    "enum": ["implementation", "test", "route_flow", "literal"],
                    "default": "implementation",
                    "description": "Investigation shape. Use literal when the query itself is exact text."
                },
                "path_filter": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional path scope for literal anchors. Do not rely on it to constrain structural candidates; when a specific source file is known, pass the file path to open_code_context."
                },
                "literal_terms": {
                    "type": "array",
                    "items": { "type": "string", "minLength": 1 },
                    "description": "Optional exact text anchors to search alongside graph candidates."
                },
                "max_candidates": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "default": 5
                }
            },
            "required": ["query", "why_needed"]
        }),
        CodebaseToolKind::ReadCodeContext => json!({
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": { "type": "string", "minLength": 1 },
                    "minItems": 1,
                    "description": "Exact open handles or qualified names returned by find_code_context. A workspace file path such as crates/x/src/file.rs opens the file's module source."
                },
                "why_needed": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Short reason this source open is needed. Use first opened source evidence only before any source was opened; after that, name the missing fact or delivery step this can change. Do not open adjacent targets for curiosity."
                },
                "question": {
                    "type": "string",
                    "description": "Optional planning question to keep the evidence focused."
                },
                "literal_terms": {
                    "type": "array",
                    "items": { "type": "string", "minLength": 1 },
                    "description": "Optional exact text anchors to check while opening source."
                },
                "max_targets": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 6,
                    "default": 4
                }
            },
            "required": ["targets", "why_needed"]
        }),
        CodebaseToolKind::CheckCodeImpact => json!({
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": { "type": "string", "minLength": 1 },
                    "minItems": 1,
                    "description": "Concrete opened symbols, handles, or workspace-relative file paths the plan will modify or directly affect. Prefer symbols when available; use file paths for file-scoped changes."
                },
                "why_needed": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Short reason this impact check is needed. Name the delivery step, modified symbol, or directly affected behavior it can change."
                },
                "checks": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["callers", "same_name", "tests"]
                    },
                    "minItems": 1,
                    "description": "Impact checks to run. Use callers for modified callable symbols, same_name for duplicate/legacy implementations, tests for nearby validation anchors. Keep this to the exact targets that can change the delivery plan."
                },
                "max_targets": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4,
                    "default": 3
                }
            },
            "required": ["targets", "why_needed", "checks"]
        }),
        CodebaseToolKind::FindCode => json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Natural-language or keyword search for symbols, routes, concepts, and flows. Do not combine with name_pattern, qn_pattern, or semantic_query."
                },
                "name_pattern": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Regex against symbol/function/class names. Use this for exact identifiers after discovery; do not combine with query, qn_pattern, or semantic_query."
                },
                "qn_pattern": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Regex against fully qualified names. Do not combine with query, name_pattern, or semantic_query."
                },
                "semantic_query": {
                    "type": "array",
                    "items": { "type": "string", "minLength": 1 },
                    "minItems": 1,
                    "description": "Keyword array for semantic search. Do not combine with query, name_pattern, or qn_pattern."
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
            "oneOf": [
                { "required": ["query"] },
                { "required": ["name_pattern"] },
                { "required": ["qn_pattern"] },
                { "required": ["semantic_query"] }
            ]
        }),
        CodebaseToolKind::FindCallers => json!({
            "type": "object",
            "properties": {
                "function_name": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Exact function, method, or qualified symbol name from opened graph source"
                },
                "depth": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 2
                },
                "include_tests": { "type": "boolean" },
                "risk_labels": {
                    "type": "boolean",
                    "default": true
                }
            },
            "required": ["function_name"]
        }),
        CodebaseToolKind::SearchText => json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Literal text by default. Set regex=true for regex syntax such as |, .*, ^, $, or character classes. Do not use broad text search for symbol discovery; use find_code."
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Preferred workspace-relative file/folder path; converted to an anchored path_filter regex. Use this for follow-up text checks."
                },
                "path_filter": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Advanced explicit regex for workspace-relative file paths; if both path and path_filter are provided, path_filter wins"
                },
                "regex": {
                    "type": "boolean",
                    "description": "When true, pattern is regex. When false, pattern is literal. When omitted, obvious regex syntax may be auto-enabled and reported in output."
                },
                "mode": {
                    "type": "string",
                    "enum": ["compact", "files"],
                    "description": "Use compact for match anchors and snippets; use files only to list matching paths. Open source with open_symbol handles rather than full text output."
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
                    "description": "Include nearby graph context only when adjacent definitions are required"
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
                    "description": "Exact function, method, or fully qualified symbol name to trace. Use find_callers for inbound callers."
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
