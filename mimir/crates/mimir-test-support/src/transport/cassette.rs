//! Reviewable cassette data and deterministic recording sanitization.

use std::{
    collections::{HashMap, HashSet},
    io::{Read, Write},
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use regex::Regex;
use serde::{Deserialize, Serialize};

use super::{Result, TransportError};

pub(crate) const CASSETTE_VERSION: u32 = 1;

/// Matching and sanitization policy shared by recording and replay.
#[derive(Clone, Debug)]
pub struct TransportOptions {
    /// Headers compared exactly after sanitization. Names are case-insensitive.
    pub relevant_headers: Vec<String>,
    /// Headers whose presence is matched but whose secret value is never recorded.
    pub secret_headers: Vec<String>,
    /// Optional header used only by the recorder to select a conversation lane.
    /// It is removed before forwarding upstream.
    pub lane_header: String,
    /// Ordered, explicitly documented normalization rules.
    pub normalization_rules: Vec<NormalizationRule>,
}

impl Default for TransportOptions {
    fn default() -> Self {
        Self {
            relevant_headers: vec![
                "accept".into(),
                "content-type".into(),
                "content-encoding".into(),
                "openai-beta".into(),
                "originator".into(),
                "user-agent".into(),
                "session-id".into(),
                "session_id".into(),
                "thread-id".into(),
                "x-client-request-id".into(),
                "x-codex-turn-state".into(),
                "x-prompt-cache-key".into(),
                "prompt-cache-key".into(),
                "x-stainless-helper-method".into(),
                "sec-websocket-protocol".into(),
            ],
            secret_headers: vec![
                "authorization".into(),
                "cookie".into(),
                "set-cookie".into(),
                "x-api-key".into(),
                "api-key".into(),
                "chatgpt-account-id".into(),
            ],
            lane_header: "x-mimir-cassette-lane".into(),
            normalization_rules: vec![
                NormalizationRule::new("provider-id", r"\b(?:resp|msg|call|fc)_[A-Za-z0-9]{20,}\b"),
                NormalizationRule::new(
                    "sandbox-root",
                    r"/tmp/mimir-(?:repository|recording|replay)(?:-[A-Za-z0-9._-]+)?",
                ),
            ],
        }
    }
}

/// One textual normalization rule.
///
/// Rules created by [`NormalizationRule::new`] map each distinct match to a
/// stable per-lane token. Rules created by [`NormalizationRule::replace`]
/// replace every match with one explicit value and do not allocate identity
/// counters.
#[derive(Clone, Debug)]
pub struct NormalizationRule {
    /// Human-readable name persisted with the cassette.
    pub name: String,
    /// Regex matching the complete volatile value.
    pub pattern: String,
    /// Explicit replacement template, or `None` for bijective tokenization.
    pub replacement: Option<String>,
}

impl NormalizationRule {
    /// Construct an explicitly named normalization rule.
    #[must_use]
    pub fn new(name: impl Into<String>, pattern: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            pattern: pattern.into(),
            replacement: None,
        }
    }

    /// Construct a regex rule replacing every match with one explicit value.
    #[must_use]
    pub fn replace(
        name: impl Into<String>,
        pattern: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            pattern: pattern.into(),
            replacement: Some(replacement.into()),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Cassette {
    pub version: u32,
    pub upstream: String,
    pub normalization: Vec<NormalizationManifest>,
    pub interactions: Vec<Interaction>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct NormalizationManifest {
    pub name: String,
    pub pattern: String,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Interaction {
    pub lane: String,
    pub sequence: usize,
    pub request: RecordedRequest,
    pub response: RecordedResponse,
    pub transport: Transport,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Transport {
    Http,
    WebSocket,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedRequest {
    pub method: String,
    pub endpoint: String,
    pub query: Option<String>,
    pub headers: Vec<RecordedHeader>,
    pub body: RecordedBody,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedResponse {
    pub status: u16,
    pub headers: Vec<RecordedHeader>,
    pub body: RecordedBody,
    pub outcome: Outcome,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub websocket: Vec<WsEvent>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedHeader {
    pub name: String,
    pub value: String,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedBody {
    /// Decoded and sanitized bytes. UTF-8 remains readable; only binary chunks use base64.
    pub chunks: Vec<RecordedChunk>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_content_encoding: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "encoding", content = "data", rename_all = "snake_case")]
pub(crate) enum RecordedChunk {
    Utf8(String),
    Base64(String),
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Outcome {
    Complete,
    ClientCancelled,
    UpstreamError,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct WsEvent {
    pub direction: Direction,
    pub message: WsMessage,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Direction {
    Client,
    Server,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub(crate) enum WsMessage {
    Text(String),
    Binary(String),
    Ping(String),
    Pong(String),
    Close(Option<RecordedClose>),
    Disconnect(WsDisconnect),
}

/// Terminal transport boundary observed without a WebSocket close frame.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WsDisconnect {
    /// The underlying transport reached EOF without a WebSocket close frame.
    Eof,
    /// The peer reset or broke the transport without a closing handshake.
    Reset,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct RecordedClose {
    pub code: u16,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Normalizer {
    rules: Vec<CompiledRule>,
    lanes: HashMap<String, LaneValues>,
}

#[derive(Clone, Debug)]
struct CompiledRule {
    name: String,
    regex: Regex,

    replacement: Option<String>,
}

#[derive(Clone, Debug, Default)]
struct LaneValues {
    by_value: Vec<HashMap<String, String>>,
    identities: HashMap<String, String>,
    secrets: HashSet<String>,
    documents: HashMap<String, AnchorDocument>,
    next_document: usize,
}

#[derive(Clone, Debug)]
struct AnchorDocument {
    index: usize,
    by_value: HashMap<String, String>,
}

impl Normalizer {
    pub fn new(rules: &[NormalizationRule]) -> Result<Self> {
        let rules = rules
            .iter()
            .map(|rule| {
                Ok(CompiledRule {
                    name: rule.name.clone(),
                    regex: Regex::new(&rule.pattern).map_err(|error| {
                        TransportError::Configuration(format!(
                            "invalid normalization rule {:?}: {error}",
                            rule.name
                        ))
                    })?,
                    replacement: rule.replacement.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            rules,
            lanes: HashMap::new(),
        })
    }

    pub fn identity(&mut self, lane: &str, value: &str) -> String {
        let values = &mut self.lanes.entry(lane.to_string()).or_default().identities;
        if let Some(token) = values.get(value) {
            return token.clone();
        }
        let token = format!("<wire-id:{}>", values.len() + 1);
        values.insert(value.to_string(), token.clone());
        token
    }

    pub fn secret(&mut self, lane: &str, value: &str) {
        if !value.is_empty() {
            self.lanes
                .entry(lane.to_string())
                .or_default()
                .secrets
                .insert(value.to_string());
        }
    }

    pub fn scrub(&mut self, lane: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        let text = checked_utf8(bytes)?;
        Ok(self.scrub_text(lane, text).into_bytes())
    }

    pub fn scrub_request(&mut self, lane: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        let text = String::from_utf8(self.scrub(lane, bytes)?)
            .map_err(|error| TransportError::UnsafeRecording(error.to_string()))?;
        let text =
            rewrite_json_string_literals(&text, |value| self.normalize_host_output(lane, value));
        Ok(
            rewrite_json_string_literals(&text, |value| self.normalize_edit_arguments(lane, value))
                .into_bytes(),
        )
    }

    pub fn scrub_response(&mut self, lane: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        let text = String::from_utf8(self.scrub(lane, bytes)?)
            .map_err(|error| TransportError::UnsafeRecording(error.to_string()))?;
        Ok(
            rewrite_json_string_literals(&text, |value| self.normalize_edit_arguments(lane, value))
                .into_bytes(),
        )
    }

    pub fn restore_response(&mut self, lane: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        let text = checked_utf8(bytes)?;
        let text = rewrite_json_string_literals(&text, |value| {
            self.restore_edit_arguments(lane, value)
                .or_else(|| self.restore_host_output(lane, value))
        });
        Ok(self.restore_text(lane, text).into_bytes())
    }

    fn scrub_text(&mut self, lane: &str, mut text: String) -> String {
        if let Some(lane_values) = self.lanes.get(lane) {
            let mut identities = lane_values.identities.iter().collect::<Vec<_>>();
            identities.sort_by_key(|(value, _)| std::cmp::Reverse(value.len()));
            for (value, token) in identities {
                text = text.replace(value, token);
            }
            let mut secrets = lane_values.secrets.iter().collect::<Vec<_>>();
            secrets.sort_by_key(|value| std::cmp::Reverse(value.len()));
            for secret in secrets {
                text = text.replace(secret, "<redacted>");
            }
        }
        let lane_values = self.lanes.entry(lane.to_string()).or_default();
        lane_values
            .by_value
            .resize_with(self.rules.len(), HashMap::new);
        for (rule_index, rule) in self.rules.iter().enumerate() {
            if let Some(replacement) = &rule.replacement {
                text = rule
                    .regex
                    .replace_all(&text, replacement.as_str())
                    .into_owned();
                continue;
            }
            let values = &mut lane_values.by_value[rule_index];
            text = rule
                .regex
                .replace_all(&text, |captures: &regex::Captures<'_>| {
                    let value = captures.get(0).expect("whole regex match").as_str();
                    if let Some(token) = values.get(value) {
                        return token.clone();
                    }
                    let token = format!("<{}:{}>", rule.name, values.len() + 1);
                    values.insert(value.to_string(), token.clone());
                    token
                })
                .into_owned();
        }
        scrub_known_secrets(&text)
    }

    fn restore_text(&mut self, lane: &str, mut text: String) -> String {
        let lane_values = self.lanes.entry(lane.to_string()).or_default();
        restore_tokens(&mut text, "wire-id", &mut lane_values.identities);
        lane_values
            .by_value
            .resize_with(self.rules.len(), HashMap::new);
        for (rule_index, rule) in self.rules.iter().enumerate() {
            if rule.replacement.is_none() {
                restore_tokens(&mut text, &rule.name, &mut lane_values.by_value[rule_index]);
            }
        }
        text
    }

    fn normalize_host_output(&mut self, lane: &str, value: &str) -> Option<String> {
        let spans = document_spans(value);
        if spans.is_empty() {
            return None;
        }
        let mut rewritten = String::with_capacity(value.len());
        let mut cursor = 0;
        let lane_values = self.lanes.entry(lane.to_string()).or_default();
        for span in spans {
            rewritten.push_str(&value[cursor..span.body_start]);
            let document = lane_values.document_mut(&span.path);
            rewritten.push_str(&normalize_anchor_lines(
                &value[span.body_start..span.end],
                document,
            ));
            cursor = span.end;
        }
        rewritten.push_str(&value[cursor..]);
        (rewritten != value).then_some(rewritten)
    }

    fn restore_host_output(&self, lane: &str, value: &str) -> Option<String> {
        let spans = document_spans(value);
        if spans.is_empty() {
            return None;
        }
        let lane_values = self.lanes.get(lane)?;
        let anchor = Regex::new(r"(?m)^<tool-anchor:\d+:\d+>§[^\r\n]*")
            .expect("static normalized anchored-line regex");
        let mut rewritten = value.to_string();
        let mut changed = false;
        for span in spans.into_iter().rev() {
            let Some(document) = lane_values.document_for_path(&span.path) else {
                continue;
            };
            let body = &rewritten[span.body_start..span.end];
            let restored = anchor
                .replace_all(body, |captures: &regex::Captures<'_>| {
                    let value = captures.get(0).expect("whole anchor match").as_str();
                    document.restore(value).unwrap_or_else(|| value.to_string())
                })
                .into_owned();
            if restored != body {
                rewritten.replace_range(span.body_start..span.end, &restored);
                changed = true;
            }
        }
        changed.then_some(rewritten)
    }

    fn normalize_edit_arguments(&self, lane: &str, value: &str) -> Option<String> {
        self.rewrite_edit_arguments(lane, value, false)
    }

    fn restore_edit_arguments(&self, lane: &str, value: &str) -> Option<String> {
        self.rewrite_edit_arguments(lane, value, true)
    }

    fn rewrite_edit_arguments(&self, lane: &str, value: &str, restore: bool) -> Option<String> {
        let parsed: serde_json::Value = serde_json::from_str(value).ok()?;
        let files = parsed.get("files")?.as_array()?;
        if files.is_empty() {
            return None;
        }
        let ranges = edit_file_object_ranges(value)?;
        if ranges.len() != files.len() {
            return None;
        }
        let lane_values = self.lanes.get(lane)?;
        let mut rewritten = value.to_string();
        let mut changed = false;
        for (range, file) in ranges.into_iter().zip(files).rev() {
            let path = file.get("path")?.as_str()?;
            file.get("edits")?.as_array()?;
            let Some(document) = lane_values.document_for_path(path) else {
                continue;
            };
            let replacement = rewrite_anchor_fields(&rewritten[range.clone()], document, restore);
            if replacement != rewritten[range.clone()] {
                rewritten.replace_range(range, &replacement);
                changed = true;
            }
        }
        changed.then_some(rewritten)
    }
}

impl LaneValues {
    fn document_mut(&mut self, path: &str) -> &mut AnchorDocument {
        if !self.documents.contains_key(path) {
            self.next_document += 1;
            self.documents.insert(
                path.to_string(),
                AnchorDocument {
                    index: self.next_document,
                    by_value: HashMap::new(),
                },
            );
        }
        self.documents
            .get_mut(path)
            .expect("document was inserted above")
    }

    fn document_for_path(&self, path: &str) -> Option<&AnchorDocument> {
        if let Some(document) = self.documents.get(path) {
            return Some(document);
        }
        let suffix = format!("/{}", path.trim_start_matches("./"));
        let mut matches = self
            .documents
            .iter()
            .filter(|(candidate, _)| candidate.ends_with(&suffix));
        let (_, document) = matches.next()?;
        matches.next().is_none().then_some(document)
    }
}

impl AnchorDocument {
    fn learn(&mut self, value: &str) -> String {
        if let Some(token) = self.by_value.get(value) {
            return token.clone();
        }
        let content = value
            .split_once('§')
            .expect("anchored line contains the delimiter")
            .1;
        let token = format!(
            "<tool-anchor:{}:{}>§{content}",
            self.index,
            self.by_value.len() + 1
        );
        self.by_value.insert(value.to_string(), token.clone());
        token
    }

    fn normalize(&self, value: &str) -> Option<String> {
        self.by_value.get(value).cloned()
    }

    fn restore(&self, token: &str) -> Option<String> {
        self.by_value
            .iter()
            .find_map(|(value, candidate)| (candidate == token).then(|| value.clone()))
    }
}

struct DocumentSpan {
    path: String,
    body_start: usize,
    end: usize,
}

fn checked_utf8(bytes: &[u8]) -> Result<String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| {
        TransportError::UnsafeRecording(
            "non-UTF-8 body cannot be safely inspected; refusing candidate export".into(),
        )
    })
}

fn document_spans(value: &str) -> Vec<DocumentSpan> {
    let header = Regex::new(
        r"(?m)^--- (?P<path>[^\r\n]+) ---\r?\n\[File Hash: [^\r\n]+\]\r?\n(?:\[Lines:[^\r\n]*\]\r?\n)?",
    )
    .expect("static anchored-document header regex");
    let matches = header.captures_iter(value).collect::<Vec<_>>();
    matches
        .iter()
        .enumerate()
        .map(|(index, captures)| DocumentSpan {
            path: captures["path"].to_string(),
            body_start: captures.get(0).expect("whole header match").end(),
            end: matches
                .get(index + 1)
                .and_then(|next| next.get(0))
                .map_or(value.len(), |next| next.start()),
        })
        .collect()
}

fn normalize_anchor_lines(value: &str, document: &mut AnchorDocument) -> String {
    let anchor = Regex::new(r"(?m)^[A-Z][A-Za-z]*§[^\r\n]*").expect("static anchored-line regex");
    anchor
        .replace_all(value, |captures: &regex::Captures<'_>| {
            document.learn(captures.get(0).expect("whole anchor match").as_str())
        })
        .into_owned()
}

fn rewrite_json_string_literals(
    text: &str,
    mut rewrite: impl FnMut(&str) -> Option<String>,
) -> String {
    let bytes = text.as_bytes();
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0;
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'"' {
            index += 1;
            continue;
        }
        let start = index;
        let Some(end) = json_string_end(bytes, start) else {
            break;
        };
        let literal = &text[start..end];
        if let Ok(value) = serde_json::from_str::<String>(literal)
            && let Some(rewritten) = rewrite(&value)
            && rewritten != value
        {
            output.push_str(&text[cursor..start]);
            output.push_str(
                &serde_json::to_string(&rewritten)
                    .expect("rewritten JSON string should always serialize"),
            );
            cursor = end;
        }
        index = end;
    }
    output.push_str(&text[cursor..]);
    output
}

fn json_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut index = start + 1;
    while index < bytes.len() {
        match bytes[index] {
            b'\\' => index += 2,
            b'"' => return Some(index + 1),
            _ => index += 1,
        }
    }
    None
}

fn edit_file_object_ranges(value: &str) -> Option<Vec<std::ops::Range<usize>>> {
    let files = Regex::new(r#""files"\s*:\s*\["#)
        .expect("static edit-file arguments regex")
        .find(value)?;
    let array_start = files.end() - 1;
    let bytes = value.as_bytes();
    let mut ranges = Vec::new();
    let mut index = array_start + 1;
    while index < bytes.len() {
        match bytes[index] {
            b'"' => index = json_string_end(bytes, index)?,
            b'{' => {
                let start = index;
                let end = json_container_end(bytes, start)?;
                ranges.push(start..end);
                index = end;
            }
            b']' => break,
            _ => index += 1,
        }
    }
    Some(ranges)
}

fn json_container_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut index = start;
    while index < bytes.len() {
        match bytes[index] {
            b'"' => index = json_string_end(bytes, index)?,
            b'{' | b'[' => {
                depth += 1;
                index += 1;
            }
            b'}' | b']' => {
                depth = depth.checked_sub(1)?;
                index += 1;
                if depth == 0 {
                    return Some(index);
                }
            }
            _ => index += 1,
        }
    }
    None
}

fn rewrite_anchor_fields(value: &str, document: &AnchorDocument, restore: bool) -> String {
    let field =
        Regex::new(r#"(?P<prefix>"(?:anchor|end_anchor)"\s*:\s*)(?P<value>"(?:\\.|[^"\\])*")"#)
            .expect("static edit-file anchor-field regex");
    field
        .replace_all(value, |captures: &regex::Captures<'_>| {
            let encoded = captures
                .name("value")
                .expect("anchor value capture")
                .as_str();
            let Ok(decoded) = serde_json::from_str::<String>(encoded) else {
                return captures[0].to_string();
            };
            let replacement = if restore {
                document.restore(&decoded)
            } else {
                document.normalize(&decoded)
            };
            let Some(replacement) = replacement else {
                return captures[0].to_string();
            };
            format!(
                "{}{}",
                captures
                    .name("prefix")
                    .expect("anchor prefix capture")
                    .as_str(),
                serde_json::to_string(&replacement)
                    .expect("normalized anchor string should always serialize")
            )
        })
        .into_owned()
}

fn restore_tokens(text: &mut String, name: &str, values: &mut HashMap<String, String>) {
    let token_pattern = format!(r"<{}:(\d+)>", regex::escape(name));
    let token_regex = Regex::new(&token_pattern).expect("escaped token name is a valid regex");
    let mut observed = token_regex
        .captures_iter(text)
        .map(|captures| {
            let token = captures
                .get(0)
                .expect("whole token match")
                .as_str()
                .to_string();
            let index = captures[1]
                .parse::<usize>()
                .expect("token index is numeric");
            (token, index)
        })
        .collect::<Vec<_>>();
    observed.sort();
    observed.dedup();

    let mut substitutions = Vec::new();
    for (token, index) in observed {
        if let Some(actual) = values
            .iter()
            .find_map(|(value, candidate)| (candidate == &token).then(|| value.clone()))
        {
            if actual != token {
                substitutions.push((token, actual));
            }
            continue;
        }
        for reserved in 1..=index {
            let placeholder = format!("<{name}:{reserved}>");
            if !values.values().any(|value| value == &placeholder) {
                values.insert(placeholder.clone(), placeholder);
            }
        }
    }
    substitutions.sort_by_key(|(token, _)| std::cmp::Reverse(token.len()));
    for (token, actual) in substitutions {
        *text = text.replace(&token, &actual);
    }
}

pub(crate) fn manifests(options: &TransportOptions) -> Vec<NormalizationManifest> {
    options
        .normalization_rules
        .iter()
        .map(|rule| NormalizationManifest {
            name: rule.name.clone(),
            pattern: rule.pattern.clone(),

            replacement: rule.replacement.clone(),
        })
        .collect()
}

pub(crate) fn scrub_upstream_url(raw: &str, options: &TransportOptions) -> Result<String> {
    let mut url = reqwest::Url::parse(raw)
        .map_err(|error| TransportError::Configuration(format!("invalid upstream URL: {error}")))?;
    if !url.username().is_empty() {
        url.set_username("<redacted>").map_err(|()| {
            TransportError::Configuration("cannot sanitize upstream userinfo".into())
        })?;
    }
    if url.password().is_some() {
        url.set_password(Some("<redacted>")).map_err(|()| {
            TransportError::Configuration("cannot sanitize upstream password".into())
        })?;
    }
    if let Some(query) = url.query().map(str::to_owned) {
        let mut normalizer = Normalizer::new(&options.normalization_rules)?;
        let query = scrub_query(Some(&query), &mut normalizer, "upstream")?
            .expect("present query remains present");
        url.set_query(Some(&query));
    }
    Ok(url.to_string().trim_end_matches('/').to_string())
}

pub(crate) fn decode_body(bytes: &[u8], encoding: Option<&str>) -> Result<Vec<u8>> {
    let Some(encoding) = encoding.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(bytes.to_vec());
    };
    match encoding.to_ascii_lowercase().as_str() {
        "identity" => Ok(bytes.to_vec()),
        "zstd" => zstd::stream::decode_all(bytes).map_err(TransportError::Decode),
        "gzip" => {
            let mut reader = flate2::read::GzDecoder::new(bytes);
            let mut output = Vec::new();
            reader
                .read_to_end(&mut output)
                .map_err(TransportError::Decode)?;
            Ok(output)
        }
        "deflate" => {
            let mut reader = flate2::read::ZlibDecoder::new(bytes);
            let mut output = Vec::new();
            reader
                .read_to_end(&mut output)
                .map_err(TransportError::Decode)?;
            Ok(output)
        }
        other => Err(TransportError::UnsafeRecording(format!(
            "unsupported content-encoding {other:?}; refusing to persist undecoded bytes"
        ))),
    }
}

pub(crate) fn encode_body(bytes: &[u8], encoding: Option<&str>) -> Result<Vec<u8>> {
    match encoding.map(str::trim).filter(|value| !value.is_empty()) {
        None | Some("identity") => Ok(bytes.to_vec()),
        Some(value) if value.eq_ignore_ascii_case("zstd") => {
            zstd::stream::encode_all(bytes, 3).map_err(TransportError::Decode)
        }
        Some(value) if value.eq_ignore_ascii_case("gzip") => {
            let mut encoder =
                flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            encoder.write_all(bytes).map_err(TransportError::Decode)?;
            encoder.finish().map_err(TransportError::Decode)
        }
        Some(value) if value.eq_ignore_ascii_case("deflate") => {
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            encoder.write_all(bytes).map_err(TransportError::Decode)?;
            encoder.finish().map_err(TransportError::Decode)
        }
        Some(other) => Err(TransportError::UnsafeRecording(format!(
            "unsupported content-encoding {other:?}"
        ))),
    }
}

pub(crate) fn recorded_body(
    decoded: &[u8],
    original_lengths: &[usize],
    original_content_encoding: Option<String>,
) -> RecordedBody {
    let lengths = redistributed_lengths(decoded.len(), original_lengths);
    let mut offset = 0;
    let chunks = lengths
        .into_iter()
        .map(|length| {
            let end = offset + length;
            let bytes = &decoded[offset..end];
            offset = end;
            String::from_utf8(bytes.to_vec()).map_or_else(
                |_| RecordedChunk::Base64(BASE64.encode(bytes)),
                RecordedChunk::Utf8,
            )
        })
        .collect();
    RecordedBody {
        chunks,
        original_content_encoding,
    }
}

pub(crate) fn body_bytes(body: &RecordedBody) -> Result<Vec<Vec<u8>>> {
    body.chunks
        .iter()
        .map(|chunk| match chunk {
            RecordedChunk::Utf8(text) => Ok(text.as_bytes().to_vec()),
            RecordedChunk::Base64(bytes) => BASE64.decode(bytes).map_err(|error| {
                TransportError::Cassette(format!("invalid base64 body chunk: {error}"))
            }),
        })
        .collect()
}

pub(crate) fn relevant_headers(
    headers: &http::HeaderMap,
    options: &TransportOptions,
) -> Vec<RecordedHeader> {
    let mut selected = Vec::new();
    for (name, value) in headers {
        let name_text = name.as_str().to_ascii_lowercase();
        let secret = options
            .secret_headers
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(&name_text));
        let relevant = secret
            || options
                .relevant_headers
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&name_text));
        if relevant {
            selected.push(RecordedHeader {
                name: name_text.clone(),
                value: if secret {
                    "<redacted>".into()
                } else {
                    value.to_str().map_or_else(
                        |_| format!("base64:{}", BASE64.encode(value.as_bytes())),
                        str::to_owned,
                    )
                },
            });
        }
    }
    selected
}

pub(crate) fn response_headers(
    headers: &http::HeaderMap,
    options: &TransportOptions,
) -> Vec<RecordedHeader> {
    let mut selected = relevant_headers(headers, options);
    for name in ["content-type", "content-encoding", "retry-after"] {
        if !selected.iter().any(|header| header.name == name) {
            for value in headers.get_all(name) {
                selected.push(RecordedHeader {
                    name: name.into(),
                    value: value.to_str().unwrap_or("<non-utf8>").to_string(),
                });
            }
        }
    }
    selected
}

pub(crate) fn lane_keys(
    headers: &http::HeaderMap,
    body: &[u8],
    options: &TransportOptions,
) -> Vec<String> {
    let mut keys = Vec::new();
    if let Some(value) = headers
        .get(&options.lane_header)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
    {
        keys.push(format!("explicit:{value}"));
    }
    for name in [
        "session-id",
        "session_id",
        "thread-id",
        "x-prompt-cache-key",
        "prompt-cache-key",
    ] {
        if let Some(value) = headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty())
        {
            keys.push(format!("wire:{value}"));
        }
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return keys;
    };
    if let Some(initial) = initial_user_content(&value) {
        keys.push(format!("initial-user:{initial}"));
    }
    for key in ["prompt_cache_key", "session_id", "conversation_id"] {
        if let Some(value) = value.get(key).and_then(serde_json::Value::as_str) {
            keys.push(format!("wire:{value}"));
        }
    }
    if let Some(previous) = value
        .get("previous_response_id")
        .and_then(serde_json::Value::as_str)
    {
        keys.push(format!("wire:{previous}"));
    }
    keys.sort();
    keys.dedup();
    keys
}

fn initial_user_content(value: &serde_json::Value) -> Option<String> {
    for key in ["messages", "input", "contents"] {
        let Some(items) = value.get(key).and_then(serde_json::Value::as_array) else {
            continue;
        };
        if let Some(item) = items.iter().find(|item| {
            item.get("role")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|role| role.eq_ignore_ascii_case("user"))
        }) {
            return serde_json::to_string(item.get("content").unwrap_or(item)).ok();
        }
    }
    None
}

pub(crate) fn scrub_query(
    raw: Option<&str>,
    normalizer: &mut Normalizer,
    lane: &str,
) -> Result<Option<String>> {
    raw.map(|raw| {
        raw.split('&')
            .map(|part| {
                let (key, value) = part.split_once('=').unwrap_or((part, ""));
                let decoded_key = percent_decode(key)
                    .to_ascii_lowercase()
                    .replace(['_', '-'], "");
                if matches!(
                    decoded_key.as_str(),
                    "authorization"
                        | "accesstoken"
                        | "refreshtoken"
                        | "apikey"
                        | "key"
                        | "token"
                        | "password"
                        | "secret"
                        | "clientsecret"
                        | "accountid"
                        | "email"
                ) {
                    normalizer.secret(lane, value);
                    Ok(format!("{key}=<redacted>"))
                } else {
                    let scrubbed = normalizer.scrub(lane, value.as_bytes())?;
                    Ok(format!("{key}={}", String::from_utf8_lossy(&scrubbed)))
                }
            })
            .collect::<Result<Vec<_>>>()
            .map(|parts| parts.join("&"))
    })
    .transpose()
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex(bytes[index + 1]), hex(bytes[index + 2]))
        {
            output.push((high << 4) | low);
            index += 3;
        } else {
            output.push(if bytes[index] == b'+' {
                b' '
            } else {
                bytes[index]
            });
            index += 1;
        }
    }
    String::from_utf8_lossy(&output).into_owned()
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn redistributed_lengths(new_len: usize, original: &[usize]) -> Vec<usize> {
    if original.is_empty() {
        return if new_len == 0 {
            Vec::new()
        } else {
            vec![new_len]
        };
    }
    let total = original.iter().sum::<usize>();
    if total == 0 {
        return vec![0; original.len()];
    }
    let mut consumed = 0;
    let mut output = Vec::with_capacity(original.len());
    for (index, length) in original.iter().enumerate() {
        let next = if index + 1 == original.len() {
            new_len
        } else {
            ((consumed + length) * new_len) / total
        };
        output.push(next.saturating_sub(output.iter().sum()));
        consumed += length;
    }
    output
}

fn scrub_known_secrets(text: &str) -> String {
    const FIELDS: &str = r"authorization|access[_-]?token|refresh[_-]?token|api[_-]?key|cookie|set[_-]?cookie|account[_-]?id|email|password|client[_-]?secret|secret";
    let normal = Regex::new(&format!(
        r#"(?i)(\"(?:{FIELDS})\"\s*:\s*)\"(?:\\.|[^\"\\])*\""#
    ))
    .expect("static secret-field regex");
    let mut scrubbed = normal.replace_all(text, "$1\"<redacted>\"").into_owned();
    let escaped = Regex::new(&format!(
        r#"(?i)(\\\"(?:{FIELDS})\\\"\s*:\s*\\\")(?:\\\\.|[^\"\\])*(\\\")"#
    ))
    .expect("static escaped secret-field regex");
    scrubbed = escaped
        .replace_all(&scrubbed, "$1<redacted>$2")
        .into_owned();
    let bearer =
        Regex::new(r"(?i)\bBearer[ \t]+[A-Za-z0-9._~+/=-]{8,}").expect("static bearer regex");
    scrubbed = bearer
        .replace_all(&scrubbed, "Bearer <redacted>")
        .into_owned();
    let api_key = Regex::new(r"\bsk-[A-Za-z0-9_-]{8,}\b").expect("static API-key regex");
    scrubbed = api_key.replace_all(&scrubbed, "<redacted>").into_owned();

    let wrapped =
        Regex::new(r"base64:([A-Za-z0-9+/]+={0,2})").expect("static base64 wrapper regex");
    wrapped
        .replace_all(&scrubbed, |captures: &regex::Captures<'_>| {
            let encoded = captures.get(1).expect("base64 capture").as_str();
            let Ok(decoded) = BASE64.decode(encoded) else {
                return captures[0].to_string();
            };
            let Ok(decoded) = String::from_utf8(decoded) else {
                return captures[0].to_string();
            };
            format!("base64:{}", BASE64.encode(scrub_known_secrets(&decoded)))
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_ids_bijectively_and_scrubs_nested_base64() {
        let mut normalizer =
            Normalizer::new(&TransportOptions::default().normalization_rules).unwrap();
        let encoded = BASE64.encode(br#"{"api_key":"secret"}"#);
        let input = format!(
            r#"{{"id":"resp_abcdefghijklmnopqrstuvwxyz1","again":"resp_abcdefghijklmnopqrstuvwxyz1","other":"resp_abcdefghijklmnopqrstuvwxyz2","wrapped":"base64:{encoded}"}}"#
        );
        let scrubbed =
            String::from_utf8(normalizer.scrub("root", input.as_bytes()).unwrap()).unwrap();
        assert!(scrubbed.contains("<provider-id:1>"));
        assert!(scrubbed.contains("<provider-id:2>"));
        assert_eq!(scrubbed.matches("<provider-id:1>").count(), 2);
        assert!(!scrubbed.contains("secret"));
    }

    #[test]
    fn explicit_replacement_does_not_consume_bijective_counters() {
        let rules = vec![
            NormalizationRule::replace("clock", r"tick-\d+", "<clock>"),
            NormalizationRule::new("identity", r"id-\d+"),
        ];
        let mut normalizer = Normalizer::new(&rules).unwrap();
        let scrubbed = normalizer
            .scrub("root", b"tick-1 id-7 tick-2 id-8 id-7")
            .unwrap();
        assert_eq!(
            String::from_utf8(scrubbed).unwrap(),
            "<clock> <identity:1> <clock> <identity:2> <identity:1>"
        );
        let next = normalizer.scrub("root", b"tick-3 id-9").unwrap();
        assert_eq!(String::from_utf8(next).unwrap(), "<clock> <identity:3>");

        let options = TransportOptions {
            normalization_rules: rules,
            ..TransportOptions::default()
        };
        assert_eq!(
            manifests(&options)[0].replacement.as_deref(),
            Some("<clock>")
        );
        assert_eq!(manifests(&options)[1].replacement, None);
    }

    #[test]
    fn default_normalization_does_not_rewrite_source_symbols() {
        let mut normalizer =
            Normalizer::new(&TransportOptions::default().normalization_rules).unwrap();
        let source = b"response_content call_provider message_history";
        assert_eq!(normalizer.scrub("root", source).unwrap(), source);
    }

    #[test]
    fn natural_session_lane_is_available_without_an_http_body() {
        let mut headers = http::HeaderMap::new();
        headers.insert("session-id", http::HeaderValue::from_static("session-root"));
        assert_eq!(
            lane_keys(&headers, &[], &TransportOptions::default()),
            vec!["wire:session-root"]
        );
    }

    #[test]
    fn utf8_recording_chunks_stay_reviewable() {
        let body = recorded_body(b"data: hello\n\n", &[6, 7], None);
        assert!(matches!(body.chunks[0], RecordedChunk::Utf8(_)));
        assert!(matches!(body.chunks[1], RecordedChunk::Utf8(_)));
    }

    #[test]
    fn zstd_is_decoded_before_scrubbing() {
        let compressed =
            zstd::stream::encode_all(&br#"{"authorization":"secret"}"#[..], 3).unwrap();
        let decoded = decode_body(&compressed, Some("zstd")).unwrap();
        let mut normalizer = Normalizer::new(&[]).unwrap();
        let scrubbed = normalizer.scrub("root", &decoded).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&scrubbed).unwrap()["authorization"],
            "<redacted>"
        );
    }

    fn wire_string(value: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({ "value": value })).unwrap()
    }

    fn wire_value(bytes: &[u8]) -> String {
        serde_json::from_slice::<serde_json::Value>(bytes).unwrap()["value"]
            .as_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn anchors_are_document_scoped_and_restore_in_edit_arguments() {
        let options = TransportOptions::default();
        let mut recording = Normalizer::new(&options.normalization_rules).unwrap();
        let recorded_output = concat!(
            "Beacon§schema example outside a document\n",
            "--- /tmp/mimir-recording-a/repository/src/left.rs ---\n",
            "[File Hash: left]\n",
            "[Lines: 1-2]\n",
            "Beacon§same word, left file\n",
            "Cedar§left tail\n",
            "--- /tmp/mimir-recording-a/repository/src/right.rs ---\n",
            "[File Hash: right]\n",
            "[Lines: 1-1]\n",
            "Beacon§same word, right file\n",
        );
        let recorded_output = recording
            .scrub_request("lane", &wire_string(recorded_output))
            .unwrap();
        let recorded_text = wire_value(&recorded_output);
        assert!(recorded_text.contains("Beacon§schema example outside a document"));
        assert!(
            recorded_text.contains("<tool-anchor:1:1>§same word, left file"),
            "{recorded_text:?}"
        );
        assert!(recorded_text.contains("<tool-anchor:2:1>§same word, right file"));

        let recorded_arguments = serde_json::json!({
            "files": [
                {
                    "path": "/tmp/mimir-recording-a/repository/src/left.rs",
                    "edits": [{
                        "edit_type": "replace",
                        "anchor": "Beacon§same word, left file",
                        "end_anchor": "Cedar§left tail",
                        "text": "left"
                    }]
                },
                {
                    "path": "/tmp/mimir-recording-a/repository/src/right.rs",
                    "edits": [{
                        "edit_type": "replace",
                        "anchor": "Beacon§same word, right file",
                        "end_anchor": "Beacon§same word, right file",
                        "text": "right"
                    }]
                }
            ]
        })
        .to_string();
        let normalized_arguments = recording
            .scrub_response("lane", &wire_string(&recorded_arguments))
            .unwrap();
        let normalized_arguments_text = wire_value(&normalized_arguments);
        assert!(normalized_arguments_text.contains("<tool-anchor:1:1>§same word, left file"));
        assert!(normalized_arguments_text.contains("<tool-anchor:2:1>§same word, right file"));

        let actual_output = recorded_text
            .replace("/tmp/mimir-recording-a", "/tmp/mimir-replay-z")
            .replace("<sandbox-root:1>", "/tmp/mimir-replay-z")
            .replace("<tool-anchor:1:1>", "Aspen")
            .replace("<tool-anchor:1:2>", "Birch")
            .replace("<tool-anchor:2:1>", "Aspen");
        let mut replay = Normalizer::new(&options.normalization_rules).unwrap();
        let actual_normalized = replay
            .scrub_request("lane", &wire_string(&actual_output))
            .unwrap();
        assert_eq!(actual_normalized, recorded_output);

        let restored = replay
            .restore_response("lane", &normalized_arguments)
            .unwrap();
        let restored = wire_value(&restored);
        assert!(restored.contains("/tmp/mimir-replay-z/repository/src/left.rs"));
        assert!(restored.contains("\"anchor\":\"Aspen§same word, left file\""));
        assert!(restored.contains("\"end_anchor\":\"Birch§left tail\""));
        assert!(restored.contains("\"anchor\":\"Aspen§same word, right file\""));
    }

    #[test]
    fn changed_or_reordered_anchored_source_does_not_match() {
        let options = TransportOptions::default();
        let recorded = concat!(
            "--- /tmp/mimir-recording-a/repository/src/lib.rs ---\n",
            "[File Hash: one]\n",
            "[Lines: 1-2]\n",
            "Beacon§first\n",
            "Cedar§second\n",
        );
        let mut recording = Normalizer::new(&options.normalization_rules).unwrap();
        let expected = recording
            .scrub_request("lane", &wire_string(recorded))
            .unwrap();

        for actual in [
            concat!(
                "--- /tmp/mimir-replay-z/repository/src/lib.rs ---\n",
                "[File Hash: two]\n",
                "[Lines: 1-2]\n",
                "Aspen§changed\n",
                "Birch§second\n",
            ),
            concat!(
                "--- /tmp/mimir-replay-z/repository/src/lib.rs ---\n",
                "[File Hash: two]\n",
                "[Lines: 1-2]\n",
                "Aspen§second\n",
                "Birch§first\n",
            ),
        ] {
            let mut replay = Normalizer::new(&options.normalization_rules).unwrap();
            let actual = replay.scrub_request("lane", &wire_string(actual)).unwrap();
            assert_ne!(actual, expected);
        }
    }

    #[test]
    fn learned_paths_child_handles_and_provider_ids_restore_in_responses() {
        let mut options = TransportOptions::default();
        options
            .normalization_rules
            .push(NormalizationRule::new("child-handle", r"child-\d+"));
        let provider_recorded = "resp_abcdefghijklmnopqrstuvwxyz123456";
        let provider_replay = "resp_zyxwvutsrqponmlkjihgfedcba654321";
        let mut recording = Normalizer::new(&options.normalization_rules).unwrap();
        let expected_request = recording
            .scrub_request(
                "lane",
                format!(
                    "path=/tmp/mimir-recording-a/repository child=child-17 provider={provider_recorded}"
                )
                .as_bytes(),
            )
            .unwrap();
        let recorded_response = recording
            .scrub_response(
                "lane",
                format!("continue /tmp/mimir-recording-a/repository child-17 {provider_recorded}")
                    .as_bytes(),
            )
            .unwrap();

        let mut replay = Normalizer::new(&options.normalization_rules).unwrap();
        let actual_request = replay
            .scrub_request(
                "lane",
                format!(
                    "path=/tmp/mimir-replay-z/repository child=child-991 provider={provider_replay}"
                )
                .as_bytes(),
            )
            .unwrap();
        assert_eq!(actual_request, expected_request);
        let restored = replay.restore_response("lane", &recorded_response).unwrap();
        let restored = String::from_utf8(restored).unwrap();
        assert_eq!(
            restored,
            format!("continue /tmp/mimir-replay-z/repository child-991 {provider_replay}")
        );
    }

    #[test]
    fn unsupported_encoding_is_refused() {
        let error = decode_body(b"secret", Some("br")).unwrap_err();
        assert!(error.to_string().contains("refusing"));
    }
}
