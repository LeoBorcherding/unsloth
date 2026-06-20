use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::args;
use super::client::CodebaseMemoryClient;
use super::kind::CodebaseToolKind;
use crate::{
    RetrievalAnchor, RetrievalKind, RetrievalProfile, ToolDisplayKind, ToolOutputProfile,
    ToolPresentation, ToolResult, ToolRetryPolicy,
};

/// Default number of candidates shown before the model chooses exact targets.
const DEFAULT_FIND_CANDIDATES: u64 = 5;
/// Upper bound chosen to keep one Plan+Graph discovery result compact.
const MAX_FIND_CANDIDATES: u64 = 8;
/// Default number of exact targets opened in one tool call.
const DEFAULT_OPEN_TARGETS: u64 = 4;
/// Upper bound chosen to avoid source-heavy Plan+Graph open results.
const MAX_OPEN_TARGETS: u64 = 6;
/// Default number of exact targets checked for explicit impact.
const DEFAULT_IMPACT_TARGETS: u64 = 3;
/// Upper bound chosen to keep explicit impact checks scoped.
const MAX_IMPACT_TARGETS: u64 = 4;
/// Small literal-term cap prevents turning a composite tool into broad grep.
const MAX_LITERAL_TERMS: usize = 3;
/// Enough lines for most function bodies while avoiding class-sized dumps.
const MAX_SOURCE_SECTION_LINES: usize = 90;
/// Direct file/module opens need room for orientation without dumping large files.
const MAX_MODULE_SOURCE_SECTION_LINES: usize = 120;
/// Compact side sections should stay smaller than opened source evidence.
const MAX_CONTEXT_SECTION_LINES: usize = 60;
/// Enough compact anchors to preserve top search candidates without replaying broad output.
const MAX_FIND_PROFILE_ANCHORS: usize = 12;
const TEST_PATH_FILTER: &str = r"(^|/)(tests?|__tests__|specs?)(/|$)|(_test|test_|spec)\.";

#[derive(Debug, Deserialize)]
struct FindCodeContextInput {
    query: String,
    why_needed: String,
    #[serde(default)]
    intent: Option<String>,
    #[serde(default)]
    path_filter: Option<String>,
    #[serde(default)]
    name_pattern: Option<String>,
    #[serde(default)]
    literal_terms: Option<Vec<String>>,
    #[serde(default)]
    max_candidates: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ReadCodeContextInput {
    targets: Vec<String>,
    why_needed: String,
    #[serde(default)]
    question: Option<String>,
    #[serde(default)]
    max_targets: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct CheckCodeImpactInput {
    targets: Vec<String>,
    why_needed: String,
    checks: Vec<String>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ImpactCheck {
    Callers,
    SameName,
    Tests,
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
    if let Err(error) = required_string(&input.why_needed, "why_needed") {
        return contract_error(error);
    }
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
    let name_pattern = input.name_pattern.as_deref().and_then(non_empty);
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
    if let Some(pattern) = name_pattern {
        lines.push(format!("name_pattern: {pattern:?}"));
    }

    let mut calls = Vec::new();
    let mut successes = 0usize;
    let mut search_profile = SearchProfileAccumulator::default();
    let scoped_file_target = input
        .path_filter
        .as_deref()
        .and_then(|path| module_qualified_name_for_path(client.project(), client.root(), path));
    if let (None, Some(open_target)) = (name_pattern, &scoped_file_target) {
        let file = input.path_filter.as_deref().unwrap_or_default();
        lines.push(String::new());
        lines.push("Known file candidate:".to_string());
        lines.push(format!("file: {file}"));
        lines.push(format!("open: {open_target}"));
        lines.push("next: pass this file path or open handle to open_code_context; if a specific symbol in this file is required, rerun find_code_context with name_pattern and the same path_filter.".to_string());
        calls.push(json!({
            "tool": "derive_file_target",
            "open": open_target,
        }));
        successes = successes.saturating_add(1);
        search_profile.include_known_anchor(RetrievalAnchor {
            label: None,
            read_path: Some(file.to_string()),
            start_line: None,
            end_line: None,
            open_handle: Some(open_target.clone()),
        });
    } else if name_pattern.is_some() || should_call_structural_find(intent) {
        let mut graph_input = if let Some(pattern) = name_pattern {
            json!({
                "name_pattern": pattern,
                "limit": max_candidates,
            })
        } else {
            json!({
                "query": query,
                "limit": max_candidates,
            })
        };
        if let Some(path_filter) = input.path_filter.as_deref().and_then(non_empty) {
            graph_input["file_pattern"] = json!(path_filter);
        }
        let result = call_wrapped(client, CodebaseToolKind::FindCode, graph_input).await;
        successes += usize::from(!result.is_error);
        calls.push(json!({"tool": CodebaseToolKind::FindCode.name()}));
        search_profile.include_result(&result);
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
        search_profile.include_result(&result);
        append_result_section(
            &mut lines,
            &format!("Literal anchors for {term:?}"),
            &result,
            MAX_CONTEXT_SECTION_LINES,
        );
    }

    append_find_coverage(&mut lines);

    composite_result(
        CodebaseToolKind::FindCodeContext,
        client,
        "codebase_find_code_context",
        lines,
        calls,
        successes,
    )
    .with_output_profile(search_profile.into_profile(name_pattern.map_or_else(
        || format!("query={query:?}"),
        |pattern| format!("name_pattern={pattern:?}"),
    )))
}

pub(super) async fn execute_open_code_context(
    client: &CodebaseMemoryClient<'_>,
    input: Value,
) -> ToolResult {
    let input: ReadCodeContextInput = match decode_input(input) {
        Ok(input) => input,
        Err(error) => return contract_error(error),
    };
    if let Err(error) = required_string(&input.why_needed, "why_needed") {
        return contract_error(error);
    }
    let max_targets = capped_u64(input.max_targets, DEFAULT_OPEN_TARGETS, MAX_OPEN_TARGETS);
    let targets = clean_targets(&input.targets, max_targets);
    if targets.is_empty() {
        return contract_error("targets is required");
    }

    let mut lines = vec![
        "open_code_context source evidence".to_string(),
        format!("targets: {}", targets.len()),
    ];
    if let Some(question) = input.question.as_deref().and_then(non_empty) {
        lines.push(format!("question: {question}"));
    }

    let mut calls = Vec::new();
    let mut successes = 0usize;
    let mut opened_successes = 0usize;
    let mut failed_targets = Vec::new();
    let mut source_anchors = Vec::new();
    for target in &targets {
        let module_target = module_qualified_name_for_path(client.project(), client.root(), target);
        let source_section_lines = if module_target.is_some() {
            MAX_MODULE_SOURCE_SECTION_LINES
        } else {
            MAX_SOURCE_SECTION_LINES
        };
        let open_target = module_target.unwrap_or_else(|| target.clone());
        let local_first = (line_suffix_range(target).is_some()
            || resolve_repo_file_path(client.root(), target).is_some())
        .then(|| open_local_file_result(client.root(), target, source_section_lines))
        .flatten();
        let (mut open_result, mut opened_with) = if let Some(file_result) = local_first {
            (file_result, "local_file".to_string())
        } else {
            (
                call_wrapped(
                    client,
                    CodebaseToolKind::OpenSymbol,
                    json!({ "qualified_name": open_target }),
                )
                .await,
                CodebaseToolKind::OpenSymbol.name().to_string(),
            )
        };
        if open_result.is_error
            && let Some(file_result) =
                open_local_file_result(client.root(), target, source_section_lines)
        {
            open_result = file_result;
            opened_with = "local_file".to_string();
        }
        let opened = !open_result.is_error;
        successes += usize::from(opened);
        opened_successes += usize::from(opened);
        if !opened {
            failed_targets.push(target.clone());
        } else {
            source_anchors.extend(source_anchors_from_result(
                &open_result,
                source_section_lines,
            ));
        }
        calls.push(json!({
            "tool": CodebaseToolKind::OpenSymbol.name(),
            "target": target,
            "resolved_target": open_target,
            "opened_with": opened_with,
        }));
        let result_section_lines = if opened_with == "local_file" {
            source_section_lines.saturating_add(4)
        } else {
            source_section_lines
        };
        append_result_section(
            &mut lines,
            &format!("Opened source for {target}"),
            &open_result,
            result_section_lines,
        );
    }

    lines.push(String::new());
    append_open_coverage(&mut lines, opened_successes, &failed_targets);

    composite_result(
        CodebaseToolKind::ReadCodeContext,
        client,
        "codebase_open_code_context",
        lines,
        calls,
        successes,
    )
    .with_output_profile(open_code_context_profile(&targets, &source_anchors))
}

pub(super) async fn execute_check_code_impact(
    client: &CodebaseMemoryClient<'_>,
    input: Value,
) -> ToolResult {
    let input: CheckCodeImpactInput = match decode_input(input) {
        Ok(input) => input,
        Err(error) => return contract_error(error),
    };
    if let Err(error) = required_string(&input.why_needed, "why_needed") {
        return contract_error(error);
    }
    let checks = match clean_impact_checks(&input.checks) {
        Ok(checks) => checks,
        Err(error) => return contract_error(error),
    };
    let max_targets = capped_u64(
        input.max_targets,
        DEFAULT_IMPACT_TARGETS,
        MAX_IMPACT_TARGETS,
    );
    let targets = clean_targets(&input.targets, max_targets);
    if targets.is_empty() {
        return contract_error("targets is required");
    }

    let check_names = checks
        .iter()
        .map(|check| match check {
            ImpactCheck::Callers => "callers",
            ImpactCheck::SameName => "same_name",
            ImpactCheck::Tests => "tests",
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut lines = vec![
        "check_code_impact evidence".to_string(),
        format!("targets: {}", targets.len()),
        format!("checks: {check_names}"),
    ];
    let mut calls = Vec::new();
    let mut successes = 0usize;

    let mut has_symbol_target = false;
    let mut skipped_file_symbol_checks = 0usize;

    for target in &targets {
        let is_file_target = is_plain_file_target(target);
        has_symbol_target |= !is_file_target;
        let impact_target = normalize_impact_target(client.project(), client.root(), target);
        if checks.contains(&ImpactCheck::Callers) {
            let callers_result = call_wrapped(
                client,
                CodebaseToolKind::FindCallers,
                json!({
                    "function_name": &impact_target,
                    "depth": 2,
                    "include_tests": false,
                    "risk_labels": true,
                }),
            )
            .await;
            successes += usize::from(!callers_result.is_error);
            calls.push(json!({
                "tool": CodebaseToolKind::FindCallers.name(),
                "target": target,
                "resolved_target": &impact_target,
            }));
            append_result_section(
                &mut lines,
                &format!("Inbound callers for {impact_target}"),
                &callers_result,
                MAX_CONTEXT_SECTION_LINES,
            );
        }

        if is_file_target {
            skipped_file_symbol_checks += usize::from(checks.contains(&ImpactCheck::SameName));
            skipped_file_symbol_checks += usize::from(checks.contains(&ImpactCheck::Tests));
            continue;
        }

        let Some(name) = symbol_leaf(target) else {
            continue;
        };

        if checks.contains(&ImpactCheck::SameName) {
            let same_name_result = call_wrapped(
                client,
                CodebaseToolKind::FindCode,
                json!({
                    "name_pattern": format!("^{}$", regex_escape(&name)),
                    "limit": 5,
                }),
            )
            .await;
            successes += usize::from(!same_name_result.is_error);
            calls.push(json!({"tool": CodebaseToolKind::FindCode.name(), "name_pattern": &name}));
            append_result_section(
                &mut lines,
                &format!("Same-name check for {name}"),
                &same_name_result,
                MAX_CONTEXT_SECTION_LINES,
            );
        }

        if checks.contains(&ImpactCheck::Tests) {
            let result = call_wrapped(
                client,
                CodebaseToolKind::SearchText,
                text_search_input(&name, Some(TEST_PATH_FILTER), Some(5), Some(false)),
            )
            .await;
            successes += usize::from(!result.is_error);
            calls.push(json!({"tool": CodebaseToolKind::SearchText.name(), "test_anchor": &name}));
            append_result_section(
                &mut lines,
                &format!("Test anchors for {name}"),
                &result,
                MAX_CONTEXT_SECTION_LINES,
            );
        }
    }

    if skipped_file_symbol_checks > 0 {
        lines.push(format!(
            "file_symbol_checks_skipped: {skipped_file_symbol_checks}"
        ));
    }
    lines.push(String::new());
    append_impact_coverage(&mut lines, successes, has_symbol_target);
    let output_profile =
        check_code_impact_profile(&targets, &check_names, successes, has_symbol_target);

    composite_result(
        CodebaseToolKind::CheckCodeImpact,
        client,
        "codebase_check_code_impact",
        lines,
        calls,
        successes,
    )
    .with_output_profile(output_profile)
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

fn source_anchors_from_result(result: &ToolResult, max_lines: usize) -> Vec<RetrievalAnchor> {
    match &result.output_profile {
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Source,
            anchors,
            ..
        }) => anchors
            .iter()
            .cloned()
            .map(|anchor| cap_source_anchor(anchor, max_lines))
            .collect(),
        ToolOutputProfile::Generic
        | ToolOutputProfile::FileRead { .. }
        | ToolOutputProfile::FileChange(_)
        | ToolOutputProfile::Retrieval(_) => Vec::new(),
    }
}

fn cap_source_anchor(mut anchor: RetrievalAnchor, max_lines: usize) -> RetrievalAnchor {
    let Some(start_line) = anchor.start_line else {
        return anchor;
    };
    let Ok(max_lines) = u64::try_from(max_lines) else {
        return anchor;
    };
    let capped_end = start_line.saturating_add(max_lines.saturating_sub(1));
    if anchor
        .end_line
        .is_some_and(|end_line| end_line > capped_end)
    {
        anchor.end_line = Some(capped_end);
    }
    anchor
}

#[derive(Debug, Default)]
struct SearchProfileAccumulator {
    anchors: Vec<RetrievalAnchor>,
    total: u64,
    shown: u64,
    saw_search: bool,
}

impl SearchProfileAccumulator {
    fn include_known_anchor(&mut self, anchor: RetrievalAnchor) {
        self.saw_search = true;
        self.total = self.total.saturating_add(1);
        if self.include_anchor(anchor) {
            self.shown = self.shown.saturating_add(1);
        }
    }

    fn include_result(&mut self, result: &ToolResult) {
        let ToolOutputProfile::Retrieval(profile) = &result.output_profile else {
            return;
        };
        if profile.kind != RetrievalKind::Search {
            return;
        }

        self.saw_search = true;
        let anchor_count = u64::try_from(profile.anchors.len()).unwrap_or(u64::MAX);
        self.total = self
            .total
            .saturating_add(profile.total.unwrap_or(anchor_count));
        for anchor in &profile.anchors {
            if self.include_anchor(anchor.clone()) {
                self.shown = self.shown.saturating_add(1);
            }
        }
    }

    fn include_anchor(&mut self, anchor: RetrievalAnchor) -> bool {
        if is_generated_artifact_anchor(&anchor) {
            return false;
        }
        let Some(compact_line) = anchor.compact_line() else {
            return false;
        };
        if self.anchors.len() >= MAX_FIND_PROFILE_ANCHORS {
            return false;
        }
        if self
            .anchors
            .iter()
            .filter_map(RetrievalAnchor::compact_line)
            .any(|line| line == compact_line)
        {
            return false;
        }
        self.anchors.push(anchor);
        true
    }

    fn into_profile(self, subject: String) -> ToolOutputProfile {
        if !self.saw_search {
            return ToolOutputProfile::Generic;
        }

        let anchor_count = u64::try_from(self.anchors.len()).unwrap_or(u64::MAX);
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject,
            total: Some(if self.total == 0 {
                anchor_count
            } else {
                self.total
            }),
            shown: Some(if self.shown == 0 {
                anchor_count
            } else {
                self.shown
            }),
            anchors: self.anchors,
        })
    }
}

fn open_code_context_profile(targets: &[String], anchors: &[RetrievalAnchor]) -> ToolOutputProfile {
    if anchors.is_empty() {
        return ToolOutputProfile::Generic;
    }

    ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Source,
        subject: targets.join(", "),
        total: Some(u64::try_from(targets.len()).unwrap_or(u64::MAX)),
        shown: Some(u64::try_from(anchors.len()).unwrap_or(u64::MAX)),
        anchors: anchors.to_vec(),
    })
}

fn check_code_impact_profile(
    targets: &[String],
    check_names: &str,
    successes: usize,
    has_symbol_target: bool,
) -> ToolOutputProfile {
    let enough_for_plan = successes > 0 && has_symbol_target;
    let reason = if enough_for_plan {
        "ready"
    } else if has_symbol_target {
        "unresolved_symbol"
    } else {
        "file_target"
    };
    ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Trace,
        subject: format!(
            "targets={}; checks={check_names}; impact_checks_run={successes}; enough_for_plan={enough_for_plan}; reason={reason}",
            targets.join(", ")
        ),
        total: None,
        shown: None,
        anchors: Vec::new(),
    })
}

fn open_local_file_result(root: &Path, target: &str, max_lines: usize) -> Option<ToolResult> {
    let path = resolve_repo_file_path(root, target)?;
    let source = std::fs::read_to_string(&path).ok()?;
    let relative = repo_relative_path(root, &path)?;
    let total_lines = source.lines().count();
    let (requested_start, requested_end) = line_suffix_range(target).unwrap_or((1, None));
    if requested_start == 0 || requested_start > total_lines {
        return None;
    }
    let max_end = requested_start.saturating_add(max_lines.saturating_sub(1));
    let shown_end = requested_end
        .unwrap_or(max_end)
        .min(max_end)
        .min(total_lines);
    let shown_lines = shown_end.saturating_sub(requested_start) + 1;
    let start_line = u64::try_from(requested_start).ok();
    let end_line = u64::try_from(shown_end).ok();

    let mut lines = vec![format!("local file source: {relative}")];
    for (index, line) in source
        .lines()
        .enumerate()
        .skip(requested_start.saturating_sub(1))
        .take(shown_lines)
    {
        lines.push(format!("{:>4} | {line}", index + 1));
    }
    if requested_end.is_some_and(|end| end > shown_end) {
        if shown_end == total_lines {
            lines.push(format!("... reached end of file at line {total_lines}."));
        } else if let Some(end) = requested_end {
            let next_start = shown_end.saturating_add(1);
            lines.push(format!(
                "... truncated requested range after line {shown_end} of {total_lines}; continue with {relative}:{next_start}-{end} if the omitted section can change the plan."
            ));
        }
    } else if requested_end.is_none() && total_lines > shown_end {
        let tail_len = max_lines.max(1);
        let tail_start = total_lines.saturating_sub(tail_len.saturating_sub(1));
        lines.push(format!(
            "... truncated after line {shown_end} of {total_lines}; open tail with {relative}:{tail_start}-{total_lines} if the end of the file can change the plan."
        ));
    }

    let open_handle = if requested_start > 1 || requested_end.is_some() {
        format!("{relative}:{requested_start}-{shown_end}")
    } else {
        relative.clone()
    };
    let anchor = RetrievalAnchor {
        label: Some(format!("{relative} [File]")),
        read_path: Some(path.display().to_string()),
        start_line,
        end_line,
        open_handle: Some(open_handle),
    };

    Some(
        ToolResult::success(lines.join("\n")).with_output_profile(ToolOutputProfile::Retrieval(
            RetrievalProfile {
                kind: RetrievalKind::Source,
                subject: relative,
                total: Some(1),
                shown: Some(1),
                anchors: vec![anchor],
            },
        )),
    )
}

fn resolve_repo_file_path(root: &Path, target: &str) -> Option<PathBuf> {
    let target = non_empty(target)?.trim_matches('`');
    if is_generated_artifact_line(target) {
        return None;
    }
    let target = strip_line_suffix(target);
    let path = resolve_existing_entry_path(root, Path::new(target));
    let path = path.into_owned();
    let path = if path.is_absolute() {
        path
    } else {
        root.join(path)
    };
    if !path.is_file() || repo_relative_path(root, &path).is_none() {
        return None;
    }
    Some(path)
}

fn repo_relative_path(root: &Path, path: &Path) -> Option<String> {
    path.strip_prefix(root)
        .ok()?
        .to_str()
        .map(|path| path.trim_start_matches("./").to_string())
        .filter(|path| !path.is_empty() && !is_generated_artifact_line(path))
}

fn line_suffix_range(target: &str) -> Option<(usize, Option<usize>)> {
    let (_, suffix) = target.rsplit_once(':')?;
    if suffix.is_empty() || !suffix.chars().all(|ch| ch.is_ascii_digit() || ch == '-') {
        return None;
    }
    let (start, end) = match suffix.split_once('-') {
        Some((start, end)) => {
            let start = start.parse::<usize>().ok()?;
            let end = if end.is_empty() {
                None
            } else {
                Some(end.parse::<usize>().ok()?)
            };
            (start, end)
        }
        None => {
            let line = suffix.parse::<usize>().ok()?;
            (line, Some(line))
        }
    };
    if start == 0 || end.is_some_and(|end| end < start) {
        return None;
    }
    Some((start, end))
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
    let mut kept = Vec::new();
    let mut result_item = Vec::new();

    for line in content.lines() {
        if is_result_item_boundary(line) {
            flush_sanitized_result_item(&mut kept, &mut result_item);
        }

        if is_numbered_result_start(line) {
            result_item.push(line.to_string());
            continue;
        }

        if result_item.is_empty() {
            if let Some(line) = sanitized_composite_line(line) {
                kept.push(line);
            }
        } else {
            result_item.push(line.to_string());
        }
    }
    flush_sanitized_result_item(&mut kept, &mut result_item);

    kept.join("\n")
}

fn sanitized_composite_line(line: &str) -> Option<String> {
    match line.trim() {
        "find_code results"
        | "search_text results"
        | "find_callers trace"
        | "trace_symbol trace"
        | "open_symbol result"
        | "open_symbol compacted" => None,
        text if text.contains("Use find_code(") => Some(
            "Graph target not found. Rerun find_code_context with a narrower query and copy an exact returned target into open_code_context.".into(),
        ),
        text if text.contains("copy an exact `open:` handle from find_code or search_text") => {
            Some("Hint: copy an exact returned target from find_code_context.".into())
        }
        text if text.contains("rerun search_text") => {
            Some("More text anchors available; narrow the request if this affects the plan.".into())
        }
        _ => Some(line.to_string()),
    }
}

fn append_open_coverage(
    lines: &mut Vec<String>,
    opened_successes: usize,
    failed_targets: &[String],
) {
    lines.push("coverage:".to_string());
    lines.push(format!("source_targets_opened: {opened_successes}"));
    if opened_successes == 0 {
        lines.push("missing_facts: [\"No target opened successfully.\"]".to_string());
        lines.push("next: rerun find_code_context and copy exact returned targets.".to_string());
        return;
    }

    if failed_targets.is_empty() {
        lines.push("missing_facts: []".to_string());
        lines.push(
            "next: submit_plan if affected files, symbols, and test strategy are defensible; otherwise name the missing fact before another graph call. Use check_code_impact only for symbols the plan will modify or directly affect."
                .to_string(),
        );
        return;
    }

    let missing_facts = failed_targets
        .iter()
        .map(|target| format!("Target did not open: {target}"))
        .collect::<Vec<_>>();
    let missing_facts = serde_json::to_string(&missing_facts)
        .unwrap_or_else(|_| "[\"One or more targets did not open.\"]".to_string());
    lines.push(format!("missing_facts: {missing_facts}"));
    lines.push(
        "next: rerun find_code_context for failed targets only if they can change a delivery step; otherwise submit_plan if opened source supports affected files, symbols, and test strategy. Use check_code_impact only for symbols the plan will modify or directly affect."
            .to_string(),
    );
}

fn append_impact_coverage(lines: &mut Vec<String>, successes: usize, has_symbol_target: bool) {
    lines.push("coverage:".to_string());
    lines.push(format!("impact_checks_run: {successes}"));
    if successes > 0 && has_symbol_target {
        lines.push("enough_for_plan: true".to_string());
        lines.push("missing_facts: []".to_string());
        lines.push(
            "next: submit_plan unless a specific unchecked impact would change a delivery step."
                .to_string(),
        );
    } else if has_symbol_target {
        lines.push("enough_for_plan: false".to_string());
        lines.push(
            "missing_facts: [\"Impact checks did not resolve any concrete target.\"]".to_string(),
        );
        lines.push(
            "next: open the exact target returned by find_code_context, then retry only if impact would change a delivery step."
                .to_string(),
        );
    } else {
        lines.push("enough_for_plan: false".to_string());
        lines.push(
            "missing_facts: [\"Impact checks on file paths do not prove the delivery integration point.\"]"
                .to_string(),
        );
        lines.push(
            "next: open the concrete symbol or source anchor that can change a delivery step, then submit_plan when the plan is defensible."
                .to_string(),
        );
    }
}

fn normalize_impact_target(project: &str, root: &Path, target: &str) -> String {
    let target = target.trim().trim_matches('`');
    if target.starts_with(project) {
        return target.to_string();
    }
    if let Some(module) = module_qualified_name_for_path(project, root, target) {
        return module;
    }
    let dotted = target.replace("::", ".");
    if dotted.contains('.') && !dotted.starts_with(project) {
        return format!("{project}.{dotted}");
    }
    target.to_string()
}

fn is_plain_file_target(target: &str) -> bool {
    let target = target.trim();
    if target.is_empty() {
        return false;
    }
    let path_part = match target.split_once(':') {
        Some((path, suffix)) if suffix.chars().all(|c| c.is_ascii_digit() || c == '-') => {
            return Path::new(path).extension().is_some();
        }
        Some(_) => return false,
        None => target,
    };
    (path_part.contains('/') || path_part.contains('\\'))
        && Path::new(path_part).extension().is_some()
}

fn append_find_coverage(lines: &mut Vec<String>) {
    lines.push(String::new());
    lines.push(
        "recommended_next: open selected handles only if they change a delivery step or are the first opened source evidence; otherwise submit_plan using prior opened source."
            .to_string(),
    );
    lines.push("coverage:".to_string());
    lines.push("source_evidence: candidates_only".to_string());
    lines.push("new_candidates_need_open_before_use: true".to_string());
    lines.push("missing_facts: [\"Open a new candidate only when it can change a delivery step. If prior opened source already supports the plan, submit_plan now.\"]".to_string());
}

fn flush_sanitized_result_item(kept: &mut Vec<String>, result_item: &mut Vec<String>) {
    if result_item.is_empty() {
        return;
    }
    if result_item
        .iter()
        .any(|line| is_generated_artifact_line(line))
    {
        result_item.clear();
        return;
    }
    kept.extend(
        result_item
            .drain(..)
            .filter_map(|line| sanitized_composite_line(&line)),
    );
}

fn is_numbered_result_start(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(number) = trimmed.strip_suffix('.') else {
        return false;
    };
    !number.is_empty() && number.chars().all(|ch| ch.is_ascii_digit())
}

fn is_result_item_boundary(line: &str) -> bool {
    let trimmed = line.trim();
    is_numbered_result_start(trimmed)
        || trimmed.is_empty()
        || trimmed.starts_with("More ")
        || trimmed.starts_with("recommended_next:")
        || trimmed == "coverage:"
}

fn is_generated_artifact_line(line: &str) -> bool {
    let text = line.trim();
    text.contains("/.mimir/")
        || text.contains(".mimir/")
        || text.contains(".mimir.plans")
        || text.contains(".mimir.agent.sessions")
        || text.contains("/.rpiv/")
        || text.contains(".rpiv/")
}

fn is_generated_artifact_anchor(anchor: &RetrievalAnchor) -> bool {
    [
        anchor.label.as_deref(),
        anchor.read_path.as_deref(),
        anchor.open_handle.as_deref(),
    ]
    .into_iter()
    .flatten()
    .any(is_generated_artifact_line)
}

fn append_truncated_lines(lines: &mut Vec<String>, content: &str, max_lines: usize) {
    let mut count = 0usize;
    for line in content.lines().take(max_lines) {
        lines.push(line.to_string());
        count = count.saturating_add(1);
    }
    if content.lines().count() > count {
        lines.push(format!(
            "... truncated after {max_lines} lines; use fewer targets or rerun with narrower input."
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

fn clean_impact_checks(values: &[String]) -> Result<BTreeSet<ImpactCheck>, String> {
    let mut checks = BTreeSet::new();
    for value in values {
        let Some(value) = non_empty(value) else {
            continue;
        };
        let check = match value {
            "callers" => ImpactCheck::Callers,
            "same_name" => ImpactCheck::SameName,
            "tests" => ImpactCheck::Tests,
            _ => return Err("checks must contain only callers, same_name, or tests".to_string()),
        };
        checks.insert(check);
    }
    if checks.is_empty() {
        return Err("checks is required".to_string());
    }
    Ok(checks)
}

const fn should_call_structural_find(intent: ContextIntent) -> bool {
    !matches!(intent, ContextIntent::Literal)
}

fn clean_targets(values: &[String], max_targets: u64) -> Vec<String> {
    let max_targets = usize::try_from(max_targets).unwrap_or(MAX_OPEN_TARGETS as usize);
    values
        .iter()
        .filter_map(|value| {
            let value = non_empty(value)?;
            let value = value.strip_prefix("open:").unwrap_or(value).trim();
            if is_generated_artifact_line(value) {
                return None;
            }
            non_empty(value).map(ToString::to_string)
        })
        .take(max_targets)
        .collect()
}

fn module_qualified_name_for_path(project: &str, root: &Path, target: &str) -> Option<String> {
    let target = non_empty(target)?.trim_matches('`');
    if is_generated_artifact_line(target) {
        return None;
    }
    let target = strip_line_suffix(target);
    let path = resolve_existing_entry_path(root, Path::new(target));
    let path = path.as_ref();
    let relative = path.strip_prefix(root).unwrap_or(path).to_str()?;
    let relative = relative.trim_start_matches("./");
    if !relative.contains('/') && !relative.contains('\\') {
        return None;
    }
    let (module, extension) = relative.rsplit_once('.')?;
    if module.is_empty() || extension.is_empty() {
        return None;
    }
    let module = module.replace(['/', '\\'], ".");
    Some(format!("{project}.{module}"))
}

fn resolve_existing_entry_path<'a>(root: &'a Path, path: &'a Path) -> std::borrow::Cow<'a, Path> {
    let full_path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    };

    if full_path.is_dir() {
        if let Some(entry) = existing_entry_file(&full_path) {
            return std::borrow::Cow::Owned(entry);
        }
    }

    if !full_path.is_file()
        && path.extension().is_some()
        && let Some(stem) = path.file_stem()
    {
        let module_dir = path.with_file_name(stem);
        let full_module_dir = if module_dir.is_absolute() {
            module_dir.clone()
        } else {
            root.join(&module_dir)
        };
        if let Some(entry) = existing_entry_file(&full_module_dir) {
            let entry = if module_dir.is_absolute() {
                entry
            } else if let Some(file_name) = entry.file_name() {
                module_dir.join(file_name)
            } else {
                entry
            };
            return std::borrow::Cow::Owned(entry);
        }
    }

    std::borrow::Cow::Borrowed(path)
}

fn existing_entry_file(dir: &Path) -> Option<std::path::PathBuf> {
    const ENTRY_FILES: &[&str] = &[
        "mod.rs",
        "index.ts",
        "index.tsx",
        "index.js",
        "index.jsx",
        "index.mjs",
        "index.cjs",
        "__init__.py",
        "main.py",
        "main.go",
        "lib.rs",
    ];

    ENTRY_FILES
        .iter()
        .map(|entry| dir.join(entry))
        .find(|entry| entry.is_file())
}

fn strip_line_suffix(target: &str) -> &str {
    let Some((path, suffix)) = target.rsplit_once(':') else {
        return target;
    };
    if suffix.chars().all(|ch| ch.is_ascii_digit() || ch == '-') {
        path
    } else {
        target
    }
}

fn required_string<'a>(value: &'a str, field: &str) -> Result<&'a str, String> {
    non_empty(value).ok_or_else(|| format!("{field} is required"))
}

fn non_empty(value: &str) -> Option<&str> {
    let value = value.trim();
    (!value.is_empty()).then_some(value)
}

fn symbol_leaf(target: &str) -> Option<String> {
    if is_plain_file_target(target) {
        return None;
    }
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
    fn clean_targets_omits_generated_mimir_artifacts() {
        let targets = clean_targets(
            &[
                "open: home-alice-code-cersei..mimir.plans.generated-plan.Goal".to_string(),
                ".rpiv/guidance/crates/cersei-agent/architecture.md".to_string(),
                "home-alice-code-cersei.crates.cersei-agent.src.runner.stop.StopPolicy".to_string(),
            ],
            3,
        );

        assert_eq!(
            targets,
            vec!["home-alice-code-cersei.crates.cersei-agent.src.runner.stop.StopPolicy"]
        );
    }

    #[test]
    fn file_path_targets_resolve_to_module_handles() {
        assert_eq!(
            module_qualified_name_for_path(
                "home-alice-code-cersei",
                Path::new("/home/alice/code/cersei"),
                "crates/cersei-agent/src/auto_dream.rs"
            ),
            Some("home-alice-code-cersei.crates.cersei-agent.src.auto_dream".to_string())
        );
        assert_eq!(
            module_qualified_name_for_path(
                "home-alice-code-cersei",
                Path::new("/home/alice/code/cersei"),
                "/home/alice/code/cersei/crates/cersei-agent/src/lib.rs:58"
            ),
            Some("home-alice-code-cersei.crates.cersei-agent.src.lib".to_string())
        );
        assert_eq!(
            module_qualified_name_for_path(
                "home-alice-code-cersei",
                Path::new("/home/alice/code/cersei"),
                "home-alice-code-cersei.crates.cersei-agent.src.lib.Agent"
            ),
            None
        );
    }

    #[test]
    fn module_path_targets_resolve_to_existing_entry_handles() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root should exist");

        assert_eq!(
            module_qualified_name_for_path(
                "home-alice-code-cersei",
                root,
                "crates/mimir-cli/src/agent"
            ),
            Some("home-alice-code-cersei.crates.mimir-cli.src.agent.mod".to_string())
        );
        assert_eq!(
            module_qualified_name_for_path(
                "home-alice-code-cersei",
                root,
                "crates/mimir-cli/src/session.rs"
            ),
            Some("home-alice-code-cersei.crates.mimir-cli.src.session.mod".to_string())
        );

        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir_all(temp.path().join("src/routes"))
            .expect("routes dir should be created");
        std::fs::write(temp.path().join("src/routes/index.ts"), "")
            .expect("index file should be created");

        assert_eq!(
            module_qualified_name_for_path("project", temp.path(), "src/routes"),
            Some("project.src.routes.index".to_string())
        );
        assert_eq!(
            module_qualified_name_for_path("project", temp.path(), "src/routes.ts"),
            Some("project.src.routes.index".to_string())
        );
    }

    #[test]
    fn local_file_source_result_opens_repo_file_with_source_profile() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir_all(temp.path().join("src")).expect("src dir should be created");
        std::fs::write(
            temp.path().join("src/hono.test.ts"),
            "describe('middleware', () => {\n  it('runs cleanup', () => {})\n})\n",
        )
        .expect("test file should be written");

        let result = open_local_file_result(temp.path(), "src/hono.test.ts", 2)
            .expect("repo file should open");

        assert!(!result.is_error);
        assert!(
            result
                .content
                .contains("local file source: src/hono.test.ts")
        );
        assert!(result.content.contains("   1 | describe('middleware'"));
        assert!(result.content.contains("truncated after line 2 of 3"));
        assert!(
            result
                .content
                .contains("open tail with src/hono.test.ts:2-3")
        );
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Source,
                subject,
                anchors,
                ..
            }) if subject == "src/hono.test.ts"
                && anchors.len() == 1
                && anchors[0].open_handle.as_deref() == Some("src/hono.test.ts")
                && anchors[0].start_line == Some(1)
                && anchors[0].end_line == Some(2)
        ));
    }

    #[test]
    fn local_file_source_result_opens_requested_line_range() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir_all(temp.path().join("src")).expect("src dir should be created");
        std::fs::write(
            temp.path().join("src/hono.test.ts"),
            "line 1\nline 2\nline 3\nline 4\nline 5\n",
        )
        .expect("test file should be written");

        let result = open_local_file_result(temp.path(), "src/hono.test.ts:3-5", 2)
            .expect("repo file range should open");

        assert!(!result.content.contains("line 2"));
        assert!(result.content.contains("   3 | line 3"));
        assert!(result.content.contains("   4 | line 4"));
        assert!(
            result
                .content
                .contains("truncated requested range after line 4 of 5")
        );
        assert!(
            result
                .content
                .contains("continue with src/hono.test.ts:5-5")
        );
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Source,
                anchors,
                ..
            }) if anchors.len() == 1
                && anchors[0].open_handle.as_deref() == Some("src/hono.test.ts:3-4")
                && anchors[0].start_line == Some(3)
                && anchors[0].end_line == Some(4)
        ));
    }

    #[test]
    fn local_file_source_result_reports_eof_for_overlong_range() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir_all(temp.path().join("src")).expect("src dir should be created");
        std::fs::write(
            temp.path().join("src/compose.test.ts"),
            "line 1\nline 2\nline 3\nline 4\nline 5\n",
        )
        .expect("test file should be written");

        let result = open_local_file_result(temp.path(), "src/compose.test.ts:3-10", 20)
            .expect("repo file range should open through EOF");

        assert!(result.content.contains("   5 | line 5"));
        assert!(result.content.contains("reached end of file at line 5"));
        assert!(!result.content.contains("truncated after line 5 of 5"));
    }

    #[test]
    fn local_file_source_result_rejects_generated_and_outside_files() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir_all(temp.path().join(".mimir/plans"))
            .expect("plans dir should be created");
        std::fs::write(temp.path().join(".mimir/plans/generated.md"), "plan")
            .expect("plan file should be written");

        let outside = tempfile::NamedTempFile::new().expect("outside file should be created");

        assert!(open_local_file_result(temp.path(), ".mimir/plans/generated.md", 10).is_none());
        assert!(
            open_local_file_result(temp.path(), &outside.path().display().to_string(), 10)
                .is_none()
        );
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
        assert_eq!(symbol_leaf("crates/cersei-agent/src/auto_dream.rs"), None);
        assert_eq!(symbol_leaf("README.md:370-420"), None);
        assert_eq!(
            symbol_leaf("crates/cersei-agent/src/auto_dream.rs:AutoDream"),
            Some("AutoDream".to_string())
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

    #[test]
    fn composite_content_rewrites_hidden_backend_recovery_tools() {
        let content = sanitized_composite_content(
            "Graph tool failed: MCP error: symbol not found. Use find_code(name_pattern=\"...\") first to discover the exact qualified_name, then pass it to open_symbol.\nHint: copy an exact `open:` handle from find_code or search_text. Do not construct qualified names.",
        );

        assert!(!content.contains("Use find_code("));
        assert!(!content.contains("open_symbol"));
        assert!(!content.contains("search_text"));
        assert!(content.contains("Rerun find_code_context"));
        assert!(content.contains("copy an exact returned target from find_code_context"));
    }

    #[test]
    fn open_coverage_reports_failed_targets_as_missing_facts() {
        let mut lines = Vec::new();
        append_open_coverage(
            &mut lines,
            2,
            &["home-alice-code-cersei.crates.demo.Missing".to_string()],
        );
        let content = lines.join("\n");

        assert!(content.contains("source_targets_opened: 2"));
        assert!(!content.contains("enough_for_plan: true"));
        assert!(content.contains("Target did not open"));
        assert!(content.contains("crates.demo.Missing"));
        assert!(content.contains("rerun find_code_context for failed targets only if"));
        assert!(content.contains("Use check_code_impact only"));
        assert!(!content.contains("missing_facts: []"));
    }

    #[test]
    fn open_coverage_success_points_to_plan_or_impact() {
        let mut lines = Vec::new();
        append_open_coverage(&mut lines, 1, &[]);
        let content = lines.join("\n");

        assert!(content.contains("source_targets_opened: 1"));
        assert!(content.contains("next: submit_plan if affected files"));
        assert!(content.contains("Use check_code_impact only"));
        assert!(!content.contains("enough_for_plan: true"));
    }

    #[test]
    fn open_code_context_profile_preserves_source_anchors() {
        let anchor = RetrievalAnchor {
            label: Some("Provider [Struct] crates/provider.rs:10-80".to_string()),
            read_path: Some("crates/provider.rs".to_string()),
            start_line: Some(10),
            end_line: Some(80),
            open_handle: Some("project.provider.Provider".to_string()),
        };
        let result = ToolResult::success("source").with_output_profile(
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Source,
                subject: "project.provider.Provider".to_string(),
                total: Some(1),
                shown: Some(1),
                anchors: vec![anchor.clone()],
            }),
        );

        let anchors = source_anchors_from_result(&result, 90);
        let profile =
            open_code_context_profile(&["project.provider.Provider".to_string()], &anchors);

        assert_eq!(anchors, vec![anchor.clone()]);
        assert!(matches!(
            profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Source,
                anchors,
                ..
            }) if anchors == vec![anchor]
        ));
    }

    #[test]
    fn source_anchors_from_result_caps_displayed_range() {
        let anchor = RetrievalAnchor {
            label: Some("src/hono.test.ts [Module]".to_string()),
            read_path: Some("src/hono.test.ts".to_string()),
            start_line: Some(1),
            end_line: Some(3760),
            open_handle: Some("project.src.hono.test".to_string()),
        };
        let result = ToolResult::success("source").with_output_profile(
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Source,
                subject: "project.src.hono.test".to_string(),
                total: Some(1),
                shown: Some(1),
                anchors: vec![anchor],
            }),
        );

        let anchors = source_anchors_from_result(&result, 120);

        assert_eq!(anchors.len(), 1);
        assert_eq!(anchors[0].start_line, Some(1));
        assert_eq!(anchors[0].end_line, Some(120));
    }

    #[test]
    fn find_code_context_profile_preserves_search_anchors() {
        let anchor = RetrievalAnchor {
            label: Some("Provider [Struct] crates/provider.rs:10-80".to_string()),
            read_path: Some("crates/provider.rs".to_string()),
            start_line: Some(10),
            end_line: Some(80),
            open_handle: Some("project.provider.Provider".to_string()),
        };
        let generated_anchor = RetrievalAnchor {
            label: Some(".mimir/plans/generated-plan.md [Module]".to_string()),
            read_path: Some(".mimir/plans/generated-plan.md".to_string()),
            start_line: Some(1),
            end_line: None,
            open_handle: Some("project..mimir.plans.generated-plan".to_string()),
        };
        let result = ToolResult::success("search").with_output_profile(
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Search,
                subject: "query=\"provider\"".to_string(),
                total: Some(7),
                shown: Some(3),
                anchors: vec![anchor.clone(), generated_anchor, anchor.clone()],
            }),
        );

        let mut profile = SearchProfileAccumulator::default();
        profile.include_result(&result);
        let profile = profile.into_profile("query=\"provider\"".to_string());

        assert!(matches!(
            profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Search,
                subject,
                total: Some(7),
                shown: Some(1),
                anchors,
            }) if subject == "query=\"provider\"" && anchors == vec![anchor]
        ));
    }

    #[test]
    fn find_code_context_profile_preserves_empty_search_queries() {
        let result = ToolResult::success("search").with_output_profile(
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Search,
                subject: "query=\"missing\"".to_string(),
                total: Some(0),
                shown: Some(0),
                anchors: Vec::new(),
            }),
        );

        let mut profile = SearchProfileAccumulator::default();
        profile.include_result(&result);
        let profile = profile.into_profile("query=\"missing\"".to_string());

        assert!(matches!(
            profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Search,
                subject,
                total: Some(0),
                shown: Some(0),
                anchors,
            }) if subject == "query=\"missing\"" && anchors.is_empty()
        ));
    }

    #[test]
    fn impact_coverage_points_to_submit_after_explicit_check() {
        let mut lines = Vec::new();
        append_impact_coverage(&mut lines, 2, true);
        let content = lines.join("\n");

        assert!(content.contains("impact_checks_run: 2"));
        assert!(!content.contains("impact_checks_skipped"));
        assert!(content.contains("enough_for_plan: true"));
        assert!(content.contains("next: submit_plan unless"));
    }

    #[test]
    fn impact_coverage_does_not_submit_only_for_file_targets() {
        let mut lines = Vec::new();
        append_impact_coverage(&mut lines, 1, false);
        let content = lines.join("\n");

        assert!(content.contains("impact_checks_run: 1"));
        assert!(content.contains("enough_for_plan: false"));
        assert!(content.contains("file paths do not prove"));
        assert!(!content.contains("next: submit_plan unless"));
    }

    #[test]
    fn impact_coverage_reports_unresolved_symbol_targets() {
        let mut lines = Vec::new();
        append_impact_coverage(&mut lines, 0, true);
        let content = lines.join("\n");

        assert!(content.contains("impact_checks_run: 0"));
        assert!(content.contains("enough_for_plan: false"));
        assert!(content.contains("did not resolve any concrete target"));
        assert!(!content.contains("file paths do not prove"));
    }

    #[test]
    fn check_code_impact_profile_compacts_to_impact_status() {
        let profile = check_code_impact_profile(
            &["crates/cersei-agent/src/auto_dream.rs".to_string()],
            "callers",
            1,
            false,
        );

        assert!(matches!(
            &profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Trace,
                ..
            })
        ));
        let compact = profile
            .compact_replacement(CodebaseToolKind::CheckCodeImpact.name(), 3)
            .expect("impact profile should have compact replacement");

        assert!(compact.contains("check_code_impact compacted"));
        assert!(compact.contains("crates/cersei-agent/src/auto_dream.rs"));
        assert!(compact.contains("impact_checks_run=1"));
        assert!(compact.contains("enough_for_plan=false"));
        assert!(compact.contains("reason=file_target"));
        assert!(!compact.contains("[truncated"));
    }

    #[test]
    fn impact_targets_normalize_project_relative_symbols() {
        let project = "home-alice-code-cersei";
        let root = Path::new("/home/alice/code/cersei");

        assert_eq!(
            normalize_impact_target(
                project,
                root,
                "crates.cersei-agent.src.auto_dream.AutoDream.should_consolidate"
            ),
            "home-alice-code-cersei.crates.cersei-agent.src.auto_dream.AutoDream.should_consolidate"
        );
        assert_eq!(
            normalize_impact_target(
                project,
                root,
                "home-alice-code-cersei.crates.cersei-agent.src.auto_dream.AutoDream.new"
            ),
            "home-alice-code-cersei.crates.cersei-agent.src.auto_dream.AutoDream.new"
        );
    }

    #[test]
    fn plain_file_target_detection_keeps_symbol_targets() {
        assert!(is_plain_file_target(
            "crates/cersei-agent/src/auto_dream.rs"
        ));
        assert!(is_plain_file_target("src/hono.test.ts:700-800"));
        assert!(is_plain_file_target("README.md:370-420"));
        assert!(!is_plain_file_target(
            "crates/cersei-agent/src/auto_dream.rs:AutoDream"
        ));
        assert!(!is_plain_file_target(
            "home-alice-code-cersei.crates.cersei-agent.src.auto_dream.AutoDream.new"
        ));
    }

    #[test]
    fn find_coverage_does_not_force_followup_open() {
        let mut lines = Vec::new();
        append_find_coverage(&mut lines);
        let content = lines.join("\n");

        assert!(content.contains("open selected handles only if they change a delivery step"));
        assert!(content.contains("otherwise submit_plan using prior opened source"));
        assert!(content.contains("If prior opened source already supports the plan"));
        assert!(content.contains("source_evidence: candidates_only"));
        assert!(!content.contains("enough_for_plan: false"));
        assert!(!content.contains("copy selected open: handles"));
    }

    #[test]
    fn literal_intent_skips_structural_find() {
        assert!(!should_call_structural_find(ContextIntent::Literal));
        assert!(should_call_structural_find(ContextIntent::Implementation));
        assert!(should_call_structural_find(ContextIntent::RouteFlow));
        assert!(should_call_structural_find(ContextIntent::Test));
    }

    #[test]
    fn composite_content_omits_generated_mimir_artifact_results() {
        let content = sanitized_composite_content(
            "search_text results\npattern: \"auto_dream\"\n1.\nname: Goal\nkind: Section\nfile: .mimir/plans/generated-add-auto-dream.md:7-8\nmatch_line: 8\nopen_candidate: home-alice-code-cersei..mimir.plans.generated-add-auto-dream.Goal (open before using identifiers)\n2.\nname: setup\nkind: Function\nfile: crates/cersei-agent/src/auto_dream.rs:42-75\nmatch_line: 48\nopen_candidate: home-alice-code-cersei.crates.cersei-agent.src.auto_dream.setup (open before using identifiers)\nMore text results available; open a returned open_candidate or rerun search_text with path/path_filter.",
        );

        assert!(!content.contains(".mimir"));
        assert!(!content.contains("generated-add-auto-dream"));
        assert!(!content.contains("name: Goal"));
        assert!(content.contains("name: setup"));
        assert!(content.contains("crates/cersei-agent/src/auto_dream.rs"));
        assert!(content.contains("More text anchors available; narrow the request"));
    }
}
