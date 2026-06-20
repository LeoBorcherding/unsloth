use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use std::path::Path;

use super::client::CodebaseMemoryClient;
use super::kind::CodebaseToolKind;
use super::project::anchored_path_filter;

#[derive(Debug, Deserialize)]
pub(super) struct GraphInput {
    #[serde(default)]
    pub(super) query: Option<String>,
    #[serde(default)]
    pub(super) name_pattern: Option<String>,
    #[serde(default)]
    pub(super) qn_pattern: Option<String>,
    #[serde(default)]
    pub(super) semantic_query: Option<Vec<String>>,
    #[serde(default)]
    pub(super) label: Option<String>,
    #[serde(default)]
    pub(super) file_pattern: Option<String>,
    #[serde(default)]
    pub(super) relationship: Option<String>,
    #[serde(default)]
    pub(super) limit: Option<u64>,
    #[serde(default)]
    pub(super) offset: Option<u64>,
    #[serde(default)]
    pub(super) min_degree: Option<u64>,
    #[serde(default)]
    pub(super) max_degree: Option<u64>,
    #[serde(default)]
    pub(super) exclude_entry_points: Option<bool>,
    #[serde(default)]
    pub(super) include_connected: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(super) struct TextInput {
    pub(super) pattern: String,
    #[serde(default)]
    pub(super) path: Option<String>,
    #[serde(default)]
    pub(super) path_filter: Option<String>,
    #[serde(default)]
    pub(super) regex: Option<bool>,
    #[serde(default)]
    pub(super) mode: Option<String>,
    #[serde(default)]
    pub(super) file_pattern: Option<String>,
    #[serde(default)]
    pub(super) context: Option<u64>,
    #[serde(default)]
    pub(super) limit: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub(super) struct TraceInput {
    pub(super) function_name: String,
    #[serde(default)]
    pub(super) mode: Option<String>,
    #[serde(default)]
    pub(super) direction: Option<String>,
    #[serde(default)]
    pub(super) depth: Option<u64>,
    #[serde(default)]
    pub(super) parameter_name: Option<String>,
    #[serde(default)]
    pub(super) include_tests: Option<bool>,
    #[serde(default)]
    pub(super) risk_labels: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(super) struct CallersInput {
    pub(super) function_name: String,
    #[serde(default)]
    pub(super) depth: Option<u64>,
    #[serde(default)]
    pub(super) include_tests: Option<bool>,
    #[serde(default)]
    pub(super) risk_labels: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(super) struct OpenInput {
    #[serde(default)]
    pub(super) qualified_name: Option<String>,
    #[serde(default)]
    pub(super) file_path: Option<String>,
    #[serde(default)]
    pub(super) include_neighbors: Option<bool>,
}

pub(super) fn build_args(
    kind: CodebaseToolKind,
    client: &CodebaseMemoryClient<'_>,
    input: Value,
) -> Result<Value, String> {
    match kind {
        CodebaseToolKind::FindCodeContext
        | CodebaseToolKind::ReadCodeContext
        | CodebaseToolKind::CheckCodeImpact => {
            Err("composite Plan+Graph tools build their internal graph arguments directly".into())
        }
        CodebaseToolKind::FindCode => graph_args(client.project(), &decode_input(input)?),
        CodebaseToolKind::FindCallers => callers_args(client.project(), &decode_input(input)?),
        CodebaseToolKind::SearchText => {
            text_args(client.project(), client.root(), &decode_input(input)?)
        }
        CodebaseToolKind::OpenSymbol => open_args(client.project(), &decode_input(input)?),
        CodebaseToolKind::TraceSymbol => trace_args(client.project(), &decode_input(input)?),
    }
}

fn decode_input<T: DeserializeOwned>(input: Value) -> Result<T, String> {
    serde_json::from_value(input).map_err(|error| format!("Invalid input: {error}"))
}

struct McpArgs {
    inner: Map<String, Value>,
}

impl McpArgs {
    fn new(project: &str) -> Self {
        let mut inner = Map::new();
        inner.insert("project".to_string(), Value::String(project.to_string()));
        Self { inner }
    }

    fn string(&mut self, key: &str, value: impl Into<String>) {
        self.inner
            .insert(key.to_string(), Value::String(value.into()));
    }

    fn optional_string(&mut self, key: &str, value: Option<&str>) {
        if let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) {
            self.string(key, value);
        }
    }

    fn optional_u64(&mut self, key: &str, value: Option<u64>) {
        if let Some(value) = value {
            self.inner.insert(key.to_string(), Value::from(value));
        }
    }

    fn optional_bool(&mut self, key: &str, value: Option<bool>) {
        if let Some(value) = value {
            self.inner.insert(key.to_string(), Value::from(value));
        }
    }

    fn optional_strings(&mut self, key: &str, values: Option<&[String]>) {
        let Some(values) = values else {
            return;
        };
        let values = values
            .iter()
            .filter_map(|value| {
                let value = value.trim();
                (!value.is_empty()).then(|| Value::String(value.to_string()))
            })
            .collect::<Vec<_>>();
        if !values.is_empty() {
            self.inner.insert(key.to_string(), Value::Array(values));
        }
    }

    fn contains_key(&self, key: &str) -> bool {
        self.inner.contains_key(key)
    }

    fn finish(self) -> Value {
        Value::Object(self.inner)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextSearchMode {
    Compact,
    Files,
}

impl TextSearchMode {
    fn parse_optional(mode: Option<&str>) -> Result<Option<Self>, String> {
        let Some(mode) = mode.map(str::trim).filter(|mode| !mode.is_empty()) else {
            return Ok(None);
        };
        match mode {
            "compact" | "content" | "text" | "full" => Ok(Some(Self::Compact)),
            "files" => Ok(Some(Self::Files)),
            _ => Err("mode must be compact or files".to_string()),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Files => "files",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceDirection {
    Inbound,
    Outbound,
    Both,
}

impl TraceDirection {
    fn parse_optional(direction: Option<&str>) -> Result<Option<Self>, String> {
        let Some(direction) = direction
            .map(str::trim)
            .filter(|direction| !direction.is_empty())
        else {
            return Ok(None);
        };
        match direction.to_ascii_lowercase().as_str() {
            "inbound" | "caller" | "callers" => Ok(Some(Self::Inbound)),
            "outbound" | "callee" | "callees" => Ok(Some(Self::Outbound)),
            "both" => Ok(Some(Self::Both)),
            _ => Err("direction must be inbound, outbound, or both".to_string()),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Inbound => "inbound",
            Self::Outbound => "outbound",
            Self::Both => "both",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceMode {
    Calls,
    DataFlow,
    CrossService,
}

impl TraceMode {
    fn parse_optional(mode: Option<&str>) -> Result<Option<Self>, String> {
        let Some(mode) = mode.map(str::trim).filter(|mode| !mode.is_empty()) else {
            return Ok(None);
        };
        match mode {
            "calls" => Ok(Some(Self::Calls)),
            "data_flow" => Ok(Some(Self::DataFlow)),
            "cross_service" => Ok(Some(Self::CrossService)),
            _ => Err("mode must be calls, data_flow, or cross_service".to_string()),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Calls => "calls",
            Self::DataFlow => "data_flow",
            Self::CrossService => "cross_service",
        }
    }
}

pub(super) fn graph_args(project: &str, input: &GraphInput) -> Result<Value, String> {
    let mut args = McpArgs::new(project);
    args.optional_string("query", input.query.as_deref());
    args.optional_string("name_pattern", input.name_pattern.as_deref());
    args.optional_string("qn_pattern", input.qn_pattern.as_deref());
    args.optional_string("label", input.label.as_deref());
    args.optional_string("file_pattern", input.file_pattern.as_deref());
    if let Some(relationship) = normalized_graph_relationship(input.relationship.as_deref()) {
        args.string("relationship", relationship);
    }
    args.optional_u64("limit", input.limit);
    args.optional_u64("offset", input.offset);
    args.optional_u64("min_degree", input.min_degree);
    args.optional_u64("max_degree", input.max_degree);
    args.optional_bool("exclude_entry_points", input.exclude_entry_points);
    args.optional_bool("include_connected", input.include_connected);
    args.optional_strings("semantic_query", input.semantic_query.as_deref());

    let primary_modes = ["query", "name_pattern", "qn_pattern", "semantic_query"]
        .into_iter()
        .filter(|key| args.contains_key(key))
        .collect::<Vec<_>>();
    match primary_modes.as_slice() {
        [] => {
            return Err(
                "query, name_pattern, qn_pattern, or semantic_query is required".to_string(),
            );
        }
        [_] => {}
        modes => {
            return Err(format!(
                "find_code accepts exactly one primary search mode; got {}. Use label, file_pattern, relationship, limit, or offset as filters, or make a second exact-symbol call.",
                modes.join(", ")
            ));
        }
    }

    Ok(args.finish())
}

pub(super) fn text_args(project: &str, root: &Path, input: &TextInput) -> Result<Value, String> {
    let pattern = input.pattern.trim();
    if pattern.is_empty() {
        return Err("pattern is required".to_string());
    }
    let mode = TextSearchMode::parse_optional(input.mode.as_deref())?;

    let mut args = McpArgs::new(project);
    args.string("pattern", pattern);
    args.optional_bool("regex", input.regex);
    args.optional_string("mode", mode.map(TextSearchMode::as_str));
    args.optional_string("file_pattern", input.file_pattern.as_deref());
    args.optional_u64("context", input.context);
    args.optional_u64("limit", input.limit);

    if let Some(path_filter) = input
        .path_filter
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
    {
        args.string("path_filter", path_filter);
    } else if let Some(path) = input
        .path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
    {
        args.string("path_filter", anchored_path_filter(root, path));
    }

    Ok(args.finish())
}

pub(super) fn text_pattern_has_regex_syntax(pattern: &str) -> bool {
    pattern.contains('|')
        || pattern.contains(".*")
        || pattern.contains("\\d")
        || pattern.contains("\\w")
        || pattern.contains("\\s")
        || pattern.starts_with('^')
        || pattern.ends_with('$')
        || contains_regex_char_class(pattern)
}

pub(super) fn trace_args(project: &str, input: &TraceInput) -> Result<Value, String> {
    let function_name = input.function_name.trim();
    if function_name.is_empty() {
        return Err("function_name is required".to_string());
    }
    let direction = TraceDirection::parse_optional(input.direction.as_deref())?;
    let mode = TraceMode::parse_optional(input.mode.as_deref())?;

    let mut args = McpArgs::new(project);
    args.string("function_name", function_name);
    args.optional_string("mode", mode.map(TraceMode::as_str));
    args.optional_string("direction", direction.map(TraceDirection::as_str));
    args.optional_u64("depth", input.depth);
    args.optional_string("parameter_name", input.parameter_name.as_deref());
    args.optional_bool("include_tests", input.include_tests);
    args.optional_bool("risk_labels", input.risk_labels);
    Ok(args.finish())
}

pub(super) fn callers_args(project: &str, input: &CallersInput) -> Result<Value, String> {
    let function_name = input.function_name.trim();
    if function_name.is_empty() {
        return Err("function_name is required".to_string());
    }

    let mut args = McpArgs::new(project);
    args.string("function_name", function_name);
    args.string("mode", TraceMode::Calls.as_str());
    args.string("direction", TraceDirection::Inbound.as_str());
    args.optional_u64("depth", Some(input.depth.unwrap_or(2)));
    args.optional_bool("include_tests", input.include_tests);
    args.optional_bool("risk_labels", Some(input.risk_labels.unwrap_or(true)));
    Ok(args.finish())
}

pub(super) fn open_args(project: &str, input: &OpenInput) -> Result<Value, String> {
    let qualified_name = input
        .qualified_name
        .as_deref()
        .map(str::trim)
        .filter(|qualified_name| !qualified_name.is_empty())
        .ok_or_else(|| open_handle_required_error(input.file_path.as_deref()))?;

    let mut args = McpArgs::new(project);
    args.string("qualified_name", qualified_name);
    args.optional_bool("include_neighbors", input.include_neighbors);
    Ok(args.finish())
}

fn normalized_graph_relationship(relationship: Option<&str>) -> Option<String> {
    let relationship = relationship?.trim();
    (!relationship.is_empty()).then(|| relationship.to_ascii_uppercase())
}

fn contains_regex_char_class(pattern: &str) -> bool {
    let mut open = false;
    for ch in pattern.chars() {
        match ch {
            '[' => open = true,
            ']' if open => return true,
            _ => {}
        }
    }
    false
}

fn open_handle_required_error(file_path: Option<&str>) -> String {
    if let Some(file_path) = file_path.map(str::trim).filter(|path| !path.is_empty()) {
        return format!(
            "qualified_name is required; got file_path={file_path}. Copy an exact `open:` handle from find_code/search_text."
        );
    }
    "qualified_name is required; copy an exact `open:` handle from find_code or search_text."
        .to_string()
}
