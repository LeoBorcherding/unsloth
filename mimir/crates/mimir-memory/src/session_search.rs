//! Full-text search over saved session journals.

use std::{
    collections::HashMap,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::SystemTime,
};

use mimir_types::{
    ContentBlock, Message, MessageContent, MimirError, Result, ToolResultContent, ToolResultMessage,
};
use tokio_util::sync::CancellationToken;

use crate::session_tree::SessionEntry;

/// Covers the journal's ~20k-character head/tail tool excerpt; bounds large exact reads.
const TOOL_RESULT_LIMIT: usize = 64 * 1024;
/// Tool arguments longer than this are file contents or patches, not search targets.
const TOOL_ARGUMENT_LIMIT: usize = 2 * 1024;
const EXCERPT_BEFORE: usize = 40;
const EXCERPT_AFTER: usize = 80;
const FOCUS_CANDIDATES: usize = 256;
/// Indexing is CPU-bound JSON parsing; more threads than this compete with the TUI.
const MAX_INDEX_THREADS: usize = 8;

#[must_use]
pub fn search_terms(query: &str) -> Vec<String> {
    query.split_whitespace().map(fold).collect()
}

/// Lowercases only to a single char of the same UTF-8 length, so byte offsets survive.
#[must_use]
pub fn fold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for character in text.chars() {
        if character.is_ascii() {
            folded.push(character.to_ascii_lowercase());
            continue;
        }
        let mut lower = character.to_lowercase();
        match (lower.next(), lower.next()) {
            (Some(single), None) if single.len_utf8() == character.len_utf8() => {
                folded.push(single);
            }
            _ => folded.push(character),
        }
    }
    folded
}

#[must_use]
pub fn fields_match(fields: &[&str], terms: &[String]) -> bool {
    let fields = fields.iter().map(|field| fold(field)).collect::<Vec<_>>();
    terms
        .iter()
        .all(|term| fields.iter().any(|field| field.contains(term.as_str())))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSearchCandidate {
    pub id: String,
    pub path: PathBuf,
    pub fields: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSearchMatch {
    pub id: String,
    pub excerpt: String,
}

/// Journal text is cached until the file's length or modification time changes.
#[derive(Debug, Default)]
pub struct SessionSearch {
    cache: Mutex<HashMap<PathBuf, Indexed>>,
}

#[derive(Debug)]
struct Indexed {
    len: u64,
    modified: Option<SystemTime>,
    text: Arc<SearchableText>,
}

#[derive(Debug, Default)]
struct SearchableText {
    original: String,
    folded: String,
}

impl SessionSearch {
    /// Candidates whose fields already match are left to the caller.
    ///
    /// # Errors
    /// Returns [`MimirError::Cancelled`] when `cancellation` fires.
    pub async fn search(
        self: &Arc<Self>,
        candidates: Vec<SessionSearchCandidate>,
        terms: Vec<String>,
        cancellation: &CancellationToken,
    ) -> Result<Vec<SessionSearchMatch>> {
        let search = Arc::clone(self);
        let cancellation = cancellation.clone();
        tokio::task::spawn_blocking(move || {
            let pending = candidates
                .into_iter()
                .filter_map(|candidate| {
                    let fields = candidate
                        .fields
                        .iter()
                        .map(|field| fold(field))
                        .collect::<Vec<_>>();
                    let missing = terms
                        .iter()
                        .filter(|term| !fields.iter().any(|field| field.contains(term.as_str())))
                        .cloned()
                        .collect::<Vec<_>>();
                    (!missing.is_empty()).then_some((candidate.id, candidate.path, missing))
                })
                .collect::<Vec<_>>();
            let paths = pending
                .iter()
                .map(|(_, path, _)| path.as_path())
                .collect::<Vec<_>>();
            let texts = search.texts(&paths, &cancellation)?;
            Ok(pending
                .into_iter()
                .zip(texts)
                .filter_map(|((id, _, missing), text)| {
                    let excerpt = text?.excerpt(&missing)?;
                    Some(SessionSearchMatch { id, excerpt })
                })
                .collect())
        })
        .await
        .map_err(|error| MimirError::Config(format!("Session search task failed: {error}")))?
    }

    fn texts(
        &self,
        paths: &[&Path],
        cancellation: &CancellationToken,
    ) -> Result<Vec<Option<Arc<SearchableText>>>> {
        let workers = std::thread::available_parallelism()
            .map_or(1, NonZeroUsize::get)
            .min(MAX_INDEX_THREADS)
            .min(paths.len())
            .max(1);
        let next = AtomicUsize::new(0);
        let mut texts = vec![None; paths.len()];
        std::thread::scope(|scope| {
            let workers = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut read = Vec::new();
                        while !cancellation.is_cancelled() {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(path) = paths.get(index) else {
                                break;
                            };
                            read.push((index, self.text(path)));
                        }
                        read
                    })
                })
                .collect::<Vec<_>>();
            for worker in workers {
                for (index, text) in worker.join().expect("session search worker panicked") {
                    texts[index] = text;
                }
            }
        });
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        Ok(texts)
    }

    fn text(&self, path: &Path) -> Option<Arc<SearchableText>> {
        let metadata = std::fs::metadata(path).ok()?;
        let (len, modified) = (metadata.len(), metadata.modified().ok());
        let cached = self
            .cache
            .lock()
            .expect("session search cache poisoned")
            .get(path)
            .and_then(|indexed| {
                (indexed.len == len && indexed.modified == modified)
                    .then(|| Arc::clone(&indexed.text))
            });
        if cached.is_some() {
            return cached;
        }
        let text = Arc::new(SearchableText::read(path).ok()?);
        self.cache
            .lock()
            .expect("session search cache poisoned")
            .insert(
                path.to_path_buf(),
                Indexed {
                    len,
                    modified,
                    text: Arc::clone(&text),
                },
            );
        Some(text)
    }
}

impl SearchableText {
    fn read(path: &Path) -> std::io::Result<Self> {
        let journal = std::fs::read_to_string(path)?;
        let mut original = String::new();
        for line in journal.lines() {
            // The header and other records carry no conversation text.
            let Ok(entry) = serde_json::from_str::<SessionEntry>(line) else {
                continue;
            };
            if let Some(message) = entry.message() {
                push_message(&mut original, message);
            }
            // Plugin-invoked and nested tools are recorded only as tool entries.
            if let Some(start) = entry.tool_started() {
                push_arguments(&mut original, &start.input);
            }
            if let Some(result) = entry.tool_finished() {
                push_tool_result(&mut original, result);
            }
        }
        let folded = fold(&original);
        Ok(Self { original, folded })
    }

    fn excerpt(&self, terms: &[String]) -> Option<String> {
        if terms.is_empty() || !terms.iter().all(|term| self.folded.contains(term.as_str())) {
            return None;
        }
        let (start, end) = self.focus(terms);
        let from = floor_boundary(&self.original, start.saturating_sub(EXCERPT_BEFORE));
        let to = ceil_boundary(&self.original, end.saturating_add(EXCERPT_AFTER));
        let body = self.original[from..to]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let lead = if from > 0 { "…" } else { "" };
        let tail = if to < self.original.len() { "…" } else { "" };
        Some(format!("{lead}{body}{tail}"))
    }

    /// The phrase, else the first term with the others nearby, else the first term.
    fn focus(&self, terms: &[String]) -> (usize, usize) {
        let phrase = terms.join(" ");
        if terms.len() > 1
            && let Some(start) = self.folded.find(&phrase)
        {
            return (start, start + phrase.len());
        }
        let first = terms[0].as_str();
        let mut occurrences = self.folded.match_indices(first).map(|(start, _)| start);
        let fallback = occurrences.next().unwrap_or_default();
        let together = std::iter::once(fallback)
            .chain(occurrences)
            .take(FOCUS_CANDIDATES)
            .find(|&start| {
                let from = floor_boundary(&self.folded, start.saturating_sub(EXCERPT_BEFORE));
                let to = ceil_boundary(&self.folded, start + first.len() + EXCERPT_AFTER);
                terms[1..]
                    .iter()
                    .all(|term| self.folded[from..to].contains(term.as_str()))
            });
        let start = together.unwrap_or(fallback);
        (start, start + first.len())
    }
}

fn push_message(text: &mut String, message: &Message) {
    match message {
        Message::User(user) => push_content(text, &user.content),
        Message::Assistant(assistant) => push_content(text, &assistant.content),
        Message::ToolResult(result) => push_tool_result(text, result),
        // Runtime context is generated, not part of the conversation.
        Message::System(_) => {}
    }
}

fn push_tool_result(text: &mut String, result: &ToolResultMessage) {
    match &result.content {
        ToolResultContent::Text(output) => push_capped(text, output, TOOL_RESULT_LIMIT),
        ToolResultContent::Blocks(blocks) => {
            for block in blocks {
                if let ContentBlock::Text { text: output, .. } = block {
                    push_capped(text, output, TOOL_RESULT_LIMIT);
                }
            }
        }
    }
}

fn push_content(text: &mut String, content: &MessageContent) {
    match content {
        MessageContent::Text(value) => push(text, value),
        MessageContent::Blocks(blocks) => {
            for block in blocks {
                match block {
                    ContentBlock::Text { text: value, .. }
                    | ContentBlock::DisplayText { text: value } => push(text, value),
                    ContentBlock::ToolCall { arguments, .. } => push_arguments(text, arguments),
                    // Model context repeats the display text; reasoning is not what the user saw.
                    ContentBlock::ModelContext { .. }
                    | ContentBlock::Image { .. }
                    | ContentBlock::Thinking { .. }
                    | ContentBlock::RedactedThinking { .. } => {}
                }
            }
        }
    }
}

fn push_arguments(text: &mut String, arguments: &serde_json::Value) {
    match arguments {
        serde_json::Value::String(value) if value.len() <= TOOL_ARGUMENT_LIMIT => push(text, value),
        serde_json::Value::Array(values) => {
            for value in values {
                push_arguments(text, value);
            }
        }
        serde_json::Value::Object(fields) => {
            for value in fields.values() {
                push_arguments(text, value);
            }
        }
        _ => {}
    }
}

fn push_capped(text: &mut String, value: &str, limit: usize) {
    push(
        text,
        &value[..floor_boundary(value, limit.min(value.len()))],
    );
}

fn push(text: &mut String, value: &str) {
    if !value.trim().is_empty() {
        text.push_str(value);
        text.push('\n');
    }
}

fn floor_boundary(text: &str, mut index: usize) -> usize {
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn line(kind: &str, payload: serde_json::Value) -> String {
        json!({
            "id": uuid::Uuid::new_v4().to_string(),
            "parentId": null,
            "timestamp": "2026-11-18T20:00:00.000Z",
            "type": kind,
            "payload": payload,
        })
        .to_string()
    }

    fn user(text: &str) -> String {
        line("message", json!({"role": "user", "content": text}))
    }

    fn journal(dir: &Path, name: &str, lines: &[String]) -> PathBuf {
        let path = dir.join(name);
        let header = json!({"type": "session", "version": 11, "id": name, "timestamp": "2026-11-18T20:00:00.000Z", "cwd": "/w", "origin": null});
        let body = std::iter::once(header.to_string())
            .chain(lines.iter().cloned())
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&path, body).unwrap();
        path
    }

    fn candidate(id: &str, path: &Path, title: &str) -> SessionSearchCandidate {
        SessionSearchCandidate {
            id: id.to_string(),
            path: path.to_path_buf(),
            fields: vec![title.to_string(), id.to_string()],
        }
    }

    async fn found(
        search: &Arc<SessionSearch>,
        candidates: &[SessionSearchCandidate],
        query: &str,
    ) -> Vec<(String, String)> {
        search
            .search(
                candidates.to_vec(),
                search_terms(query),
                &CancellationToken::new(),
            )
            .await
            .unwrap()
            .into_iter()
            .map(|found| (found.id, found.excerpt))
            .collect()
    }

    #[tokio::test]
    async fn conversation_text_matches_every_term_with_an_excerpt() {
        let dir = tempfile::tempdir().unwrap();
        let parser = journal(
            dir.path(),
            "parser.jsonl",
            &[
                line(
                    "message",
                    json!({"role": "user", "content": [
                        {"type": "displayText", "text": "Why does Tokenize() hang?"},
                        {"type": "modelContext", "text": "<issue_description>secret-wrapper</issue_description>"}
                    ]}),
                ),
                line(
                    "message",
                    json!({"role": "system", "content": [{"type": "modelContext", "text": "runtime zebra"}]}),
                ),
                line(
                    "message",
                    json!({"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "private plan", "signature": "", "kind": "summary", "durationMs": 1},
                        {"type": "toolCall", "id": "call", "name": "read_file", "arguments": {"path": "src/lexer.rs"}}
                    ]}),
                ),
                line(
                    "message",
                    json!({"role": "toolResult", "toolCallId": "call", "toolName": "read_file", "content": "fn tokenize() { loop {} }", "isError": false}),
                ),
            ],
        );
        let other = journal(dir.path(), "other.jsonl", &[user("Rename the CLI flags")]);
        let search = Arc::new(SessionSearch::default());
        let candidates = [
            candidate("parser", &parser, "Untitled"),
            candidate("other", &other, "Untitled"),
        ];

        assert_eq!(
            found(&search, &candidates, "TOKENIZE hang").await,
            [(
                "parser".to_string(),
                "Why does Tokenize() hang? src/lexer.rs fn tokenize() { loop {} }".to_string()
            )]
        );
        assert_eq!(
            found(&search, &candidates, "lexer.rs loop").await.len(),
            1,
            "tool arguments and results count"
        );
        assert!(
            found(&search, &candidates, "tokenize rename")
                .await
                .is_empty(),
            "every term must occur"
        );
        assert!(
            found(&search, &candidates, "secret-wrapper")
                .await
                .is_empty(),
            "model context is skipped"
        );
        assert!(
            found(&search, &candidates, "zebra").await.is_empty(),
            "system context is skipped"
        );
        assert!(
            found(&search, &candidates, "private plan").await.is_empty(),
            "reasoning is skipped"
        );
        assert_eq!(found(&search, &candidates, "cli").await[0].0, "other");
    }

    #[tokio::test]
    async fn plugin_tool_records_are_searched() {
        let dir = tempfile::tempdir().unwrap();
        let entry = |entry: SessionEntry| serde_json::to_string(&entry).unwrap();
        let start = mimir_types::ToolInvocationStart {
            tool_call_id: "call".to_string(),
            tool_name: "plugin_lookup".to_string(),
            input: json!({"query": "glacier-input"}),
            invocation: mimir_types::ToolInvocation {
                id: "invocation".to_string(),
                start: mimir_types::ToolPresentation::new(
                    mimir_types::ToolDisplayKind::Generic,
                    "Lookup",
                ),
            },
        };
        let result = ToolResultMessage {
            tool_call_id: "call".to_string(),
            tool_name: "plugin_lookup".to_string(),
            invocation_id: Some("invocation".to_string()),
            presentation: None,
            display_content: Vec::new(),
            content: ToolResultContent::Text("found glacier-output".to_string()),
            is_error: false,
            details: serde_json::Value::Null,
            outcome: None,
        };
        let path = journal(
            dir.path(),
            "s.jsonl",
            &[
                entry(SessionEntry::new_tool_started(
                    "a".into(),
                    None,
                    "2026-11-18T20:00:00.000Z".into(),
                    start,
                )),
                entry(SessionEntry::new_tool_finished(
                    "b".into(),
                    Some("a".into()),
                    "2026-11-18T20:00:01.000Z".into(),
                    result,
                )),
            ],
        );
        let search = Arc::new(SessionSearch::default());
        let candidates = [candidate("s", &path, "Untitled")];

        assert_eq!(found(&search, &candidates, "glacier-input").await.len(), 1);
        assert_eq!(found(&search, &candidates, "glacier-output").await.len(), 1);
    }

    #[tokio::test]
    async fn fields_and_conversation_together_supply_the_terms() {
        let dir = tempfile::tempdir().unwrap();
        let path = journal(dir.path(), "s.jsonl", &[user("the lexer loops forever")]);
        let search = Arc::new(SessionSearch::default());
        let candidates = [candidate("s", &path, "Parser bug")];

        let matches = found(&search, &candidates, "parser lexer").await;
        assert_eq!(
            matches.len(),
            1,
            "the title has parser, the conversation lexer"
        );
        assert!(matches[0].1.contains("lexer"));
        assert!(
            found(&search, &candidates, "bug parser").await.is_empty(),
            "a match the title already makes is left to the picker"
        );
        assert!(fields_match(
            &["Parser bug", "s"],
            &search_terms("BUG parser")
        ));
        assert!(!fields_match(
            &["Parser bug", "s"],
            &search_terms("bug lexer")
        ));
    }

    #[tokio::test]
    async fn non_ascii_text_matches_case_insensitively() {
        let dir = tempfile::tempdir().unwrap();
        let path = journal(
            dir.path(),
            "s.jsonl",
            &[user("Über die Straße. ПРИВЕТ мир")],
        );
        let search = Arc::new(SessionSearch::default());
        let candidates = [candidate("s", &path, "Untitled")];

        for query in ["Über", "über", "ÜBER", "straße", "привет", "Привет МИР"] {
            assert_eq!(found(&search, &candidates, query).await.len(), 1, "{query}");
        }
        assert_eq!(
            fold("İstanbul ΣΑΣ").len(),
            "İstanbul ΣΑΣ".len(),
            "byte offsets are kept"
        );
    }

    #[tokio::test]
    async fn cached_text_follows_journal_changes() {
        let dir = tempfile::tempdir().unwrap();
        let path = journal(dir.path(), "s.jsonl", &[user("first topic")]);
        let search = Arc::new(SessionSearch::default());
        let candidates = [candidate("s", &path, "Untitled")];

        assert_eq!(found(&search, &candidates, "first").await.len(), 1);
        journal(dir.path(), "s.jsonl", &[user("a much longer second topic")]);
        assert!(found(&search, &candidates, "first").await.is_empty());
        assert_eq!(found(&search, &candidates, "second").await.len(), 1);
    }

    #[test]
    fn excerpts_center_on_terms_found_together() {
        let text = |original: &str| SearchableText {
            folded: fold(original),
            original: original.to_string(),
        };
        let filler = "x ".repeat(200);
        let spread = text(&format!(
            "parser alone {filler} the parser and the lexer meet {filler}"
        ));
        let excerpt = spread.excerpt(&search_terms("parser lexer")).unwrap();
        assert!(excerpt.contains("parser and the lexer"), "{excerpt}");

        let phrase = text(&format!(
            "lexer first {filler} then parser lexer as a phrase"
        ));
        let excerpt = phrase.excerpt(&search_terms("parser lexer")).unwrap();
        assert!(excerpt.contains("parser lexer as a phrase"), "{excerpt}");

        let cut = text(&format!("{}needle{}", "é".repeat(60), "界".repeat(60)));
        let excerpt = cut.excerpt(&search_terms("needle")).unwrap();
        assert!(
            excerpt.starts_with('…') && excerpt.ends_with('…'),
            "{excerpt}"
        );
    }

    #[tokio::test]
    async fn parallel_indexing_keeps_candidate_order() {
        let dir = tempfile::tempdir().unwrap();
        let candidates = (0..40)
            .map(|index| {
                let path = journal(
                    dir.path(),
                    &format!("{index}.jsonl"),
                    &[user(&format!("shared word {index}"))],
                );
                candidate(&index.to_string(), &path, "Untitled")
            })
            .collect::<Vec<_>>();
        let search = Arc::new(SessionSearch::default());

        let ids = found(&search, &candidates, "shared")
            .await
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            (0..40).map(|index| index.to_string()).collect::<Vec<_>>()
        );
    }
}
