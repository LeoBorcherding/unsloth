use std::collections::BTreeSet;

use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::args;
use super::client::CodebaseMemoryClient;
use super::kind::CodebaseToolKind;
use crate::{ToolDisplayKind, ToolPresentation, ToolResult, ToolRetryPolicy};

/// Default number of candidates shown before the model chooses exact targets.
const DEFAULT_FIND_CANDIDATES: u64 = 5;
/// Upper bound chosen to keep one Plan+Graph discovery result compact.
const MAX_FIND_CANDIDATES: u64 = 8;
/// Default number of exact targets inspected in one tool call.
const DEFAULT_INSPECT_TARGETS: u64 = 4;
/// Upper bound chosen to avoid source-heavy Plan+Graph inspection results.
const MAX_INSPECT_TARGETS: u64 = 6;
/// Small literal-term cap prevents turning a composite tool into broad grep.
const MAX_LITERAL_TERMS: usize = 3;
/// Enough lines for most function bodies while avoiding class-sized dumps.
const MAX_SOURCE_SECTION_LINES: usize = 120;
/// Compact side sections should stay smaller than opened source evidence.
const MAX_CONTEXT_SECTION_LINES: usize = 80;
/// Same-name and test checks should be scoped to the first few exact symbols.
const MAX_TARGET_DERIVED_CHECKS: usize = 3;
const TEST_PATH_FILTER: &str = r"(^|/)(tests?|__tests__|specs?)(/|$)|(_test|test_|spec)\.";

#[derive(Debug, Deserialize)]
struct FindCodeContextInput {
    query: String,
    #[serde(default)]
    intent: Option<String>,
    #[serde(default)]
    path_filter: Option<String>,
    #[serde(default)]
    literal_terms: Option<Vec<String>>,
    #[serde(default)]
    max_candidates: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct InspectCodeContextInput {
    targets: Vec<String>,
    #[serde(default)]
    question: Option<String>,
    #[serde(default)]
    literal_terms: Option<Vec<String>>,
    #[serde(default)]
    include_callers: Option<bool>,
    #[serde(default)]
    include_same_name: Option<bool>,
    #[serde(default)]
    include_tests: Option<bool>,
    #[serde(default)]
    max_targets: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContextIntent {
    Implementation,
    Test,
    RouteFlow,
    Literal,
}

impl ContextIntent {
    fn parse(value: Option<&str>) -> Result<Self, String> {
        let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) else {
            return Ok(Self::Implementation);
        };

        match value {
            "implementation" => Ok(Self::Implementation),
            "test" => Ok(Self::Test),
            "route_flow" => Ok(Self::RouteFlow),
            "literal" => Ok(Self::Literal),
            _ => Err("intent must be implementation, test, route_flow, or literal".to_string()),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Implementation => "implementation",
            Self::Test => "test",
            Self::RouteFlow => "route_flow",
            Self::Literal => "literal",
        }
    }
}

pub(super) async fn execute_find_code_context(
    client: &CodebaseMemoryClient<'_>,
    input: Value,
) -> ToolResult {
    let input: FindCodeContextInput = match decode_input(input) {
        Ok(input) => input,
        Err(error) => return contract_error(error),
    };
    let query = match required_string(&input.query, "query") {
        Ok(query) => query,
        Err(error) => return contract_error(error),
    };
    let intent = match ContextIntent::parse(input.intent.as_deref()) {
        Ok(intent) => intent,
        Err(error) => return contract_error(error),
    };
    let max_candidates = capped_u64(
        input.max_candidates,
        DEFAULT_FIND_CANDIDATES,
        MAX_FIND_CANDIDATES,
    );
    let literal_terms = clean_terms(input.literal_terms.as_deref(), MAX_LITERAL_TERMS);

    let mut lines = vec![
        "find_code_context results".to_string(),
        format!("query: {query}"),
        format!("intent: {}", intent.as_str()),
        format!("max_candidates: {max_candidates}"),
    ];
    if let Some(path_filter) = input.path_filter.as_deref().and_then(non_empty) {
        lines.push(format!("path_filter: {path_filter}"));
    }

    let mut calls = Vec::new();
    let mut successes = 0usize;
    if intent != ContextIntent::Literal || literal_terms.is_empty() {
        let mut graph_input = json!({
            "query": query,
            "limit": max_candidates,
        });
        if let Some(path_filter) = input.path_filter.as_deref().and_then(non_empty) {
            graph_input["file_pattern"] = json!(path_filter);
        }
        let result = call_wrapped(client, CodebaseToolKind::FindCode, graph_input).await;
        successes += usize::from(!result.is_error);
        calls.push(json!({"tool": CodebaseToolKind::FindCode.name()}));
        append_result_section(
            &mut lines,
            "Code candidates",
            &result,
            MAX_CONTEXT_SECTION_LINES,
        );
    }

    let mut search_terms = literal_terms;
    if intent == ContextIntent::Literal && search_terms.is_empty() {
        search_terms.push(query.to_string());
    }
    for term in search_terms {
        let result = call_wrapped(
            client,
            CodebaseToolKind::SearchText,
            text_search_input(
                &term,
                input.path_filter.as_deref(),
                Some(max_candidates),
                Some(false),
            ),
        )
        .await;
        successes += usize::from(!result.is_error);
        calls.push(json!({"tool": CodebaseToolKind::SearchText.name(), "pattern": term}));
        append_result_section(
            &mut lines,
            &format!("Literal anchors for {term:?}"),
            &result,
            MAX_CONTEXT_SECTION_LINES,
        );
    }

    lines.push(String::new());
    lines.push(
        "recommended_next: copy selected open: handles above into inspect_code_context.targets."
            .to_string(),
    );
    lines.push("coverage:".to_string());
    lines.push("enough_for_plan: false".to_string());
    lines.push("missing_facts: [\"Inspect exact targets before making modification or blast-radius claims.\"]".to_string());

    composite_result(
        CodebaseToolKind::FindCodeContext,
        client,
        "codebase_find_code_context",
        lines,
        calls,
        successes,
    )
}

pub(super) async fn execute_inspect_code_context(
    client: &CodebaseMemoryClient<'_>,
    input: Value,
) -> ToolResult {
    let input: InspectCodeContextInput = match decode_input(input) {
        Ok(input) => input,
        Err(error) => return contract_error(error),
    };
    let max_targets = capped_u64(
        input.max_targets,
        DEFAULT_INSPECT_TARGETS,
        MAX_INSPECT_TARGETS,
    );
    let targets = clean_targets(&input.targets, max_targets);
    if targets.is_empty() {
        return contract_error("targets is required");
    }
    let include_callers = input.include_callers.unwrap_or(true);
    let include_same_name = input.include_same_name.unwrap_or(true);
    let include_tests = input.include_tests.unwrap_or(true);
    let literal_terms = clean_terms(input.literal_terms.as_deref(), MAX_LITERAL_TERMS);

    let mut lines = vec![
        "inspect_code_context evidence".to_string(),
        format!("targets: {}", targets.len()),
        format!("include_callers: {include_callers}"),
        format!("include_same_name: {include_same_name}"),
        format!("include_tests: {include_tests}"),
    ];
    if let Some(question) = input.question.as_deref().and_then(non_empty) {
        lines.push(format!("question: {question}"));
    }

    let mut calls = Vec::new();
    let mut successes = 0usize;
    let mut opened_successes = 0usize;
    let mut derived_names = BTreeSet::new();
    for target in &targets {
        if let Some(name) = symbol_leaf(target) {
            derived_names.insert(name);
        }

        let open_result = call_wrapped(
            client,
            CodebaseToolKind::OpenSymbol,
            json!({ "qualified_name": target }),
        )
        .await;
        let opened = !open_result.is_error;
        successes += usize::from(opened);
        opened_successes += usize::from(opened);
        calls.push(json!({"tool": CodebaseToolKind::OpenSymbol.name(), "target": target}));
        append_result_section(
            &mut lines,
            &format!("Opened source for {target}"),
            &open_result,
            MAX_SOURCE_SECTION_LINES,
        );

        if include_callers && opened && open_result_label_is_callable(&open_result) {
            let callers_result = call_wrapped(
                client,
                CodebaseToolKind::FindCallers,
                json!({
                    "function_name": target,
                    "depth": 2,
                    "include_tests": include_tests,
                    "risk_labels": true,
                }),
            )
            .await;
            successes += usize::from(!callers_result.is_error);
            calls.push(json!({"tool": CodebaseToolKind::FindCallers.name(), "target": target}));
            append_result_section(
                &mut lines,
                &format!("Inbound callers for {target}"),
                &callers_result,
                MAX_CONTEXT_SECTION_LINES,
            );
        }
    }

    if include_same_name {
        for name in derived_names.iter().take(MAX_TARGET_DERIVED_CHECKS) {
            let same_name_result = call_wrapped(
                client,
                CodebaseToolKind::FindCode,
                json!({
                    "name_pattern": format!("^{}$", regex_escape(name)),
                    "limit": 5,
                }),
            )
            .await;
            successes += usize::from(!same_name_result.is_error);
            calls.push(json!({"tool": CodebaseToolKind::FindCode.name(), "name_pattern": name}));
            append_result_section(
                &mut lines,
                &format!("Same-name check for {name}"),
                &same_name_result,
                MAX_CONTEXT_SECTION_LINES,
            );
        }
    }

    for term in literal_terms {
        let result = call_wrapped(
            client,
            CodebaseToolKind::SearchText,
            text_search_input(&term, None, Some(5), Some(false)),
        )
        .await;
        successes += usize::from(!result.is_error);
        calls.push(json!({"tool": CodebaseToolKind::SearchText.name(), "pattern": term}));
        append_result_section(
            &mut lines,
            &format!("Literal anchors for {term:?}"),
            &result,
            MAX_CONTEXT_SECTION_LINES,
        );
    }

    if include_tests {
        for name in derived_names.iter().take(MAX_TARGET_DERIVED_CHECKS) {
            let result = call_wrapped(
                client,
                CodebaseToolKind::SearchText,
                text_search_input(name, Some(TEST_PATH_FILTER), Some(5), Some(false)),
            )
            .await;
            successes += usize::from(!result.is_error);
            calls.push(json!({"tool": CodebaseToolKind::SearchText.name(), "test_anchor": name}));
            append_result_section(
                &mut lines,
                &format!("Test anchors for {name}"),
                &result,
                MAX_CONTEXT_SECTION_LINES,
            );
        }
    }

    lines.push(String::new());
    lines.push("coverage:".to_string());
    lines.push(format!("enough_for_plan: {}", opened_successes > 0));
    if opened_successes > 0 {
        lines.push("missing_facts: []".to_string());
        lines.push(
            "next: submit_plan unless one missing fact would change a delivery step.".to_string(),
        );
    } else {
        lines.push("missing_facts: [\"No target opened successfully.\"]".to_string());
        lines.push("next: rerun find_code_context and copy exact open: handles.".to_string());
    }

    composite_result(
        CodebaseToolKind::InspectCodeContext,
        client,
        "codebase_inspect_code_context",
        lines,
        calls,
        successes,
    )
}

async fn call_wrapped(
    client: &CodebaseMemoryClient<'_>,
    kind: CodebaseToolKind,
    input: Value,
) -> ToolResult {
    let args = match args::build_args(kind, client, input) {
        Ok(args) => args,
        Err(error) => return contract_error(error),
    };
    client.call(kind, args).await
}

fn composite_result(
    kind: CodebaseToolKind,
    client: &CodebaseMemoryClient<'_>,
    format: &'static str,
    lines: Vec<String>,
    calls: Vec<Value>,
    successes: usize,
) -> ToolResult {
    let content = lines.join("\n");
    let metadata = json!({
        "source": "codebase_memory",
        "tool": kind.name(),
        "mcp_tool": "composite",
        "project": client.project(),
        "format": format,
        "calls": calls,
        "successes": successes,
    });
    let result = if successes == 0 {
        ToolResult::error(content)
    } else {
        ToolResult::success(content)
    };
    result.with_metadata(metadata).with_presentation(
        ToolPresentation::new(ToolDisplayKind::Graph).with_summary(kind.name().to_string()),
    )
}

fn append_result_section(
    lines: &mut Vec<String>,
    title: &str,
    result: &ToolResult,
    max_lines: usize,
) {
    lines.push(String::new());
    lines.push(format!("{title}:"));
    if result.is_error {
        lines.push("status: error".to_string());
    }
    let content = sanitized_composite_content(&result.content);
    append_truncated_lines(lines, &content, max_lines);
}

fn sanitized_composite_content(content: &str) -> String {
    content
        .lines()
        .filter_map(sanitized_composite_line)
        .collect::<Vec<_>>()
        .join("\n")
}

fn sanitized_composite_line(line: &str) -> Option<String> {
    match line.trim() {
        "find_code results"
        | "search_text results"
        | "find_callers trace"
        | "trace_symbol trace"
        | "open_symbol result"
        | "open_symbol compacted" => None,
        text if text.contains("rerun search_text") => {
            Some("More text anchors available; narrow the request if this affects the plan.".into())
        }
        _ => Some(line.to_string()),
    }
}

fn append_truncated_lines(lines: &mut Vec<String>, content: &str, max_lines: usize) {
    let mut count = 0usize;
    for line in content.lines().take(max_lines) {
        lines.push(line.to_string());
        count = count.saturating_add(1);
    }
    if content.lines().count() > count {
        lines.push(format!(
            "... truncated after {max_lines} lines; inspect fewer targets or rerun with narrower input."
        ));
    }
}

fn text_search_input(
    pattern: &str,
    path_filter: Option<&str>,
    limit: Option<u64>,
    regex: Option<bool>,
) -> Value {
    let mut input = json!({
        "pattern": pattern,
        "mode": "compact",
        "context": 1,
    });
    if let Some(limit) = limit {
        input["limit"] = json!(limit);
    }
    if let Some(regex) = regex {
        input["regex"] = json!(regex);
    }
    if let Some(path_filter) = path_filter.and_then(non_empty) {
        input["path_filter"] = json!(path_filter);
    }
    input
}

fn capped_u64(value: Option<u64>, default: u64, max: u64) -> u64 {
    value.unwrap_or(default).clamp(1, max)
}

fn clean_terms(values: Option<&[String]>, max: usize) -> Vec<String> {
    values
        .unwrap_or_default()
        .iter()
        .filter_map(|value| non_empty(value).map(ToString::to_string))
        .take(max)
        .collect()
}

fn clean_targets(values: &[String], max_targets: u64) -> Vec<String> {
    let max_targets = usize::try_from(max_targets).unwrap_or(MAX_INSPECT_TARGETS as usize);
    values
        .iter()
        .filter_map(|value| {
            let value = non_empty(value)?;
            let value = value.strip_prefix("open:").unwrap_or(value).trim();
            non_empty(value).map(ToString::to_string)
        })
        .take(max_targets)
        .collect()
}

fn required_string<'a>(value: &'a str, field: &str) -> Result<&'a str, String> {
    non_empty(value).ok_or_else(|| format!("{field} is required"))
}

fn non_empty(value: &str) -> Option<&str> {
    let value = value.trim();
    (!value.is_empty()).then_some(value)
}

fn open_result_label_is_callable(result: &ToolResult) -> bool {
    result
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get("label"))
        .and_then(Value::as_str)
        .is_some_and(|label| matches!(label, "Function" | "Method"))
}

fn symbol_leaf(target: &str) -> Option<String> {
    target
        .rsplit(|ch: char| matches!(ch, '.' | ':' | '/' | '\\' | '#' | ' '))
        .find_map(non_empty)
        .map(ToString::to_string)
}

fn regex_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        if ".+*?^$()[]{}|\\".contains(ch) {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

fn decode_input<T: DeserializeOwned>(input: Value) -> Result<T, String> {
    serde_json::from_value(input).map_err(|error| format!("Invalid input: {error}"))
}

fn contract_error(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_targets_accepts_open_prefix_and_caps_results() {
        let targets = clean_targets(
            &[
                "open: crate.path.one".to_string(),
                " crate.path.two ".to_string(),
                " ".to_string(),
                "crate.path.three".to_string(),
            ],
            2,
        );

        assert_eq!(targets, vec!["crate.path.one", "crate.path.two"]);
    }

    #[test]
    fn symbol_leaf_extracts_exact_name_for_same_name_checks() {
        assert_eq!(
            symbol_leaf("crates.cersei-agent.src.runner.request.build_completion_request"),
            Some("build_completion_request".to_string())
        );
        assert_eq!(
            symbol_leaf("module::Type::method"),
            Some("method".to_string())
        );
    }

    #[test]
    fn regex_escape_escapes_name_pattern_meta_characters() {
        assert_eq!(regex_escape("foo.bar?"), "foo\\.bar\\?");
    }

    #[test]
    fn composite_content_sanitizes_backend_tool_guidance() {
        let content = sanitized_composite_content(
            "find_code results\nquery: provider\nsearch_text results\nMore text results available; open a returned open_candidate or rerun search_text with path/path_filter. Do not page broad unscoped text results.\n 10 | Use read_file inside this real source string\nfind_callers trace\nCallers:\nNo callers found.",
        );

        assert!(!content.contains("find_code results"));
        assert!(!content.contains("search_text results"));
        assert!(!content.contains("find_callers trace"));
        assert!(!content.contains("rerun search_text"));
        assert!(content.contains("More text anchors available; narrow the request"));
        assert!(content.contains("Use read_file inside this real source string"));
    }
}
