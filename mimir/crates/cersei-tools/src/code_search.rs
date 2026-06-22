//! `search_code` tool: BM25 code search with optional vector reranking.
//!
//! Two modes:
//! 1. BM25 only (default): tantivy full-text search. No API calls.
//! 2. `semantic-code-search`: BM25 candidates merged with HNSW vector k-NN
//!    search backed by `cersei-embeddings`.

use crate::{
    PermissionLevel, RetrievalAnchor, RetrievalProfile, Tool, ToolCategory, ToolContext,
    ToolOutputProfile, ToolResult, ToolUseScope,
};
use async_trait::async_trait;
#[cfg(feature = "semantic-code-search")]
use cersei_embeddings::{EmbeddingProvider, Metric, VectorIndex};
use serde::Deserialize;
#[cfg(feature = "semantic-code-search")]
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
#[cfg(feature = "semantic-code-search")]
use std::sync::Arc;
use std::sync::{LazyLock, Mutex};
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Field, STORED, STRING, Schema, TEXT, Value};
use tantivy::{Index, IndexReader, ReloadPolicy, TantivyDocument, doc};

// ─── Config ────────────────────────────────────────────────────────────────

const CHUNK_LINES: usize = 50;
const CHUNK_OVERLAP: usize = 10;
const BM25_CANDIDATES: usize = 20;
#[cfg(feature = "semantic-code-search")]
const VECTOR_CANDIDATES: usize = 20;
const DEFAULT_RESULTS: usize = 10;
#[cfg(feature = "semantic-code-search")]
const CHUNK_EMBED_CHARS: usize = 500;

const INDEXED_EXTENSIONS: &[&str] = &[
    "bash", "c", "cc", "cpp", "cs", "css", "go", "h", "hh", "hpp", "htm", "html", "java", "js",
    "json", "jsx", "kt", "lua", "md", "mjs", "proto", "py", "rb", "rs", "sass", "scss", "sh",
    "sql", "swift", "toml", "ts", "tsx", "txt", "xml", "yaml", "yml", "zsh", "cjs", "graphql",
    "gql", "jsonc", "ml", "mli", "f90", "f95", "cobol", "cbl", "ocaml",
];

// ─── Chunk metadata ────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct ChunkMeta {
    path: String,
    start_line: usize,
    end_line: usize,
    content: String,
}

// ─── Cached index ──────────────────────────────────────────────────────────

struct CachedIndex {
    working_dir: PathBuf,
    // BM25
    bm25_index: Index,
    reader: IndexReader,
    path_field: Field,
    content_field: Field,
    lines_field: Field,
    // Vector (optional)
    #[cfg(feature = "semantic-code-search")]
    vector_index: Option<VectorIndex>,
    #[cfg(feature = "semantic-code-search")]
    chunks: Vec<ChunkMeta>, // chunk_id (vector key) → metadata
}

static INDEX_CACHE: LazyLock<Mutex<Option<CachedIndex>>> = LazyLock::new(|| Mutex::new(None));

// ─── Indexing ──────────────────────────────────────────────────────────────

fn should_index(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| INDEXED_EXTENSIONS.contains(&ext.to_lowercase().as_str()))
}

fn chunk_file(path: &Path, content: &str) -> Vec<ChunkMeta> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return vec![];
    }
    let path_str = path.display().to_string();
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < lines.len() {
        let end = (start + CHUNK_LINES).min(lines.len());
        let chunk_content = lines[start..end].join("\n");
        if !chunk_content.trim().is_empty() {
            chunks.push(ChunkMeta {
                path: path_str.clone(),
                content: chunk_content,
                start_line: start + 1,
                end_line: end,
            });
        }
        if end >= lines.len() {
            break;
        }
        start += CHUNK_LINES - CHUNK_OVERLAP;
    }
    chunks
}

fn build_bm25_index(
    chunks: &[ChunkMeta],
) -> Result<(Index, IndexReader, Field, Field, Field), String> {
    let mut schema_builder = Schema::builder();
    let path_field = schema_builder.add_text_field("path", STRING | STORED);
    let content_field = schema_builder.add_text_field("content", TEXT | STORED);
    let lines_field = schema_builder.add_text_field("lines", STRING | STORED);
    let schema = schema_builder.build();

    let index = Index::create_in_ram(schema);
    let mut writer = index
        .writer(50_000_000)
        .map_err(|e| format!("Writer error: {e}"))?;

    for chunk in chunks {
        writer
            .add_document(doc!(
                path_field => chunk.path.clone(),
                content_field => chunk.content.clone(),
                lines_field => format!("{}:{}", chunk.start_line, chunk.end_line),
            ))
            .map_err(|e| format!("Add doc error: {e}"))?;
    }

    writer.commit().map_err(|e| format!("Commit error: {e}"))?;

    let reader = index
        .reader_builder()
        .reload_policy(ReloadPolicy::Manual)
        .try_into()
        .map_err(|e| format!("Reader error: {e}"))?;

    Ok((index, reader, path_field, content_field, lines_field))
}

fn collect_chunks(working_dir: &Path) -> Vec<ChunkMeta> {
    let mut all_chunks = Vec::new();
    for entry in walkdir::WalkDir::new(working_dir)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_str().unwrap_or("");
            !name.starts_with('.')
                && name != "node_modules"
                && name != "target"
                && name != "__pycache__"
                && name != ".venv"
                && name != "venv"
        })
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() || !should_index(entry.path()) {
            continue;
        }
        if let Ok(meta) = entry.path().metadata()
            && meta.len() > 500_000
        {
            continue;
        }
        if let Ok(content) = std::fs::read_to_string(entry.path()) {
            all_chunks.extend(chunk_file(entry.path(), &content));
        }
    }
    all_chunks
}

fn build_index(working_dir: &Path, embeddings: Option<&[Vec<f32>]>) -> Result<CachedIndex, String> {
    let chunks = collect_chunks(working_dir);
    let file_count = chunks
        .iter()
        .map(|c| &c.path)
        .collect::<std::collections::HashSet<_>>()
        .len();
    tracing::info!(
        "search_code: indexed {file_count} files, {} chunks",
        chunks.len()
    );

    let (bm25_index, reader, path_field, content_field, lines_field) = build_bm25_index(&chunks)?;

    #[cfg(feature = "semantic-code-search")]
    let vector_index = if let Some(embs) = embeddings {
        if !embs.is_empty() && !embs[0].is_empty() {
            match VectorIndex::from_vectors(embs, Metric::Cosine) {
                Ok(idx) => Some(idx),
                Err(e) => {
                    tracing::warn!("Vector index failed, BM25 only: {e}");
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };
    #[cfg(not(feature = "semantic-code-search"))]
    let _ = embeddings;

    Ok(CachedIndex {
        working_dir: working_dir.to_path_buf(),
        bm25_index,
        reader,
        path_field,
        content_field,
        lines_field,
        #[cfg(feature = "semantic-code-search")]
        vector_index,
        #[cfg(feature = "semantic-code-search")]
        chunks,
    })
}

// ─── Search ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct SearchResult {
    path: String,
    content: String,
    start_line: usize,
    end_line: usize,
    #[cfg(feature = "semantic-code-search")]
    bm25_score: f32,
    #[cfg(feature = "semantic-code-search")]
    vector_score: f32,
    final_score: f32,
}

fn bm25_search(
    cached: &CachedIndex,
    query: &str,
    limit: usize,
) -> Result<Vec<SearchResult>, String> {
    let searcher = cached.reader.searcher();
    let qp = QueryParser::for_index(&cached.bm25_index, vec![cached.content_field]);
    let parsed = qp
        .parse_query(query)
        .map_err(|e| format!("Query parse: {e}"))?;
    let top = searcher
        .search(&parsed, &TopDocs::with_limit(limit).order_by_score())
        .map_err(|e| format!("Search: {e}"))?;

    let mut results = Vec::new();
    for (score, addr) in top {
        let doc: TantivyDocument = searcher.doc(addr).map_err(|e| format!("Doc: {e}"))?;
        let path = doc
            .get_first(cached.path_field)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let content = doc
            .get_first(cached.content_field)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let lines = doc
            .get_first(cached.lines_field)
            .and_then(|v| v.as_str())
            .unwrap_or("0:0")
            .to_string();
        let (start, end) = lines.split_once(':').map_or((0, 0), |(s, e)| {
            (s.parse().unwrap_or(0), e.parse().unwrap_or(0))
        });
        results.push(SearchResult {
            path,
            content,
            start_line: start,
            end_line: end,
            #[cfg(feature = "semantic-code-search")]
            bm25_score: score,
            #[cfg(feature = "semantic-code-search")]
            vector_score: 0.0,
            final_score: score,
        });
    }
    Ok(results)
}

#[cfg(feature = "semantic-code-search")]
fn vector_search(
    cached: &CachedIndex,
    query_embedding: &[f32],
    limit: usize,
) -> Result<Vec<SearchResult>, String> {
    let vi = cached.vector_index.as_ref().ok_or("No vector index")?;
    let hits = vi
        .search(query_embedding, limit)
        .map_err(|e| format!("Vector search: {e}"))?;

    let mut results = Vec::new();
    for hit in hits {
        let key = hit.key as usize;
        if key < cached.chunks.len() {
            let chunk = &cached.chunks[key];
            results.push(SearchResult {
                path: chunk.path.clone(),
                content: chunk.content.clone(),
                start_line: chunk.start_line,
                end_line: chunk.end_line,
                bm25_score: 0.0,
                vector_score: hit.similarity,
                final_score: hit.similarity * 100.0,
            });
        }
    }
    Ok(results)
}

#[cfg(feature = "semantic-code-search")]
fn merge_results(
    bm25: Vec<SearchResult>,
    vector: Vec<SearchResult>,
    limit: usize,
) -> Vec<SearchResult> {
    let mut merged: HashMap<String, SearchResult> = HashMap::new();

    // Normalize BM25 scores to 0-1 range
    let max_bm25 = bm25
        .iter()
        .map(|r| r.bm25_score)
        .fold(0.0f32, f32::max)
        .max(1.0);

    for mut r in bm25 {
        let key = format!("{}:{}:{}", r.path, r.start_line, r.end_line);
        r.bm25_score /= max_bm25; // normalize to 0-1
        merged.insert(key, r);
    }

    for r in vector {
        let key = format!("{}:{}:{}", r.path, r.start_line, r.end_line);
        if let Some(existing) = merged.get_mut(&key) {
            existing.vector_score = r.vector_score;
        } else {
            merged.insert(key, r);
        }
    }

    // Blend: 60% BM25 + 40% vector
    let mut results: Vec<SearchResult> = merged
        .into_values()
        .map(|mut r| {
            r.final_score = r.bm25_score * 0.6 + r.vector_score * 0.4;
            r
        })
        .collect();

    results.sort_by(|a, b| {
        b.final_score
            .partial_cmp(&a.final_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    results.truncate(limit);
    results
}

// ─── Tool implementation ───────────────────────────────────────────────────

pub struct CodeSearchTool {
    #[cfg(feature = "semantic-code-search")]
    embedding_provider: Option<Arc<dyn EmbeddingProvider>>,
}

impl CodeSearchTool {
    /// BM25-only search. No network, no API key required.
    #[must_use]
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "semantic-code-search")]
            embedding_provider: None,
        }
    }

    /// Enable hybrid BM25 + vector search using the given embedding provider.
    ///
    /// Use [`cersei_embeddings::auto_from_model`] to construct a provider
    /// from an LLM model string, or build one explicitly with
    /// [`cersei_embeddings::GeminiEmbeddings`] / [`cersei_embeddings::OpenAiEmbeddings`].
    #[cfg(feature = "semantic-code-search")]
    pub fn with_embeddings(provider: Arc<dyn EmbeddingProvider>) -> Self {
        Self {
            embedding_provider: Some(provider),
        }
    }
}

impl Default for CodeSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Deserialize)]
struct SearchInput {
    query: String,
    path: Option<String>,
    limit: Option<usize>,
}

fn resolve_search_dir(input: &SearchInput, ctx: &ToolContext) -> Result<PathBuf, String> {
    let search_dir = input.path.as_ref().map_or_else(
        || ctx.working_dir.clone(),
        |path| crate::permissions::resolve_path(path, &ctx.working_dir),
    );
    if search_dir.exists() {
        return Ok(search_dir);
    }

    let requested = input.path.as_deref().unwrap_or(".");
    Err(crate::path_guidance::missing_path_error(
        "Search directory",
        "path",
        requested,
        &search_dir,
        &ctx.working_dir,
    ))
}

fn index_needs_build(search_dir: &Path) -> bool {
    let cache = INDEX_CACHE.lock().unwrap();
    cache
        .as_ref()
        .is_none_or(|cached| cached.working_dir != search_dir)
}

#[cfg(feature = "semantic-code-search")]
async fn rebuild_index_if_needed(tool: &CodeSearchTool, search_dir: &Path) -> Result<(), String> {
    if !index_needs_build(search_dir) {
        return Ok(());
    }

    let chunks = collect_chunks(search_dir);
    let chunk_texts: Vec<String> = chunks
        .iter()
        .map(|c| c.content.chars().take(CHUNK_EMBED_CHARS).collect())
        .collect();

    let embeddings = if let Some(provider) = &tool.embedding_provider {
        if chunk_texts.is_empty() {
            None
        } else {
            match provider.embed_batch(&chunk_texts).await {
                Ok(embs) => Some(embs),
                Err(e) => {
                    tracing::warn!("Embedding failed, BM25 only: {e}");
                    None
                }
            }
        }
    } else {
        None
    };

    let index_result = build_index(search_dir, embeddings.as_deref());

    let index = index_result.map_err(|e| format!("Index error: {e}"))?;
    *INDEX_CACHE.lock().unwrap() = Some(index);
    Ok(())
}

#[cfg(not(feature = "semantic-code-search"))]
fn rebuild_index_if_needed(search_dir: &Path) -> Result<(), String> {
    if !index_needs_build(search_dir) {
        return Ok(());
    }

    let embeddings: Option<&[Vec<f32>]> = None;
    let index = build_index(search_dir, embeddings).map_err(|e| format!("Index error: {e}"))?;
    *INDEX_CACHE.lock().unwrap() = Some(index);
    Ok(())
}

fn cached_bm25_results(query: &str) -> Result<(Vec<SearchResult>, bool), String> {
    let cache = INDEX_CACHE.lock().unwrap();
    let Some(cached) = cache.as_ref() else {
        return Err("No index available".to_string());
    };
    let bm25 =
        bm25_search(cached, query, BM25_CANDIDATES).map_err(|e| format!("BM25 error: {e}"))?;
    #[cfg(feature = "semantic-code-search")]
    let has_vector = cached.vector_index.is_some();
    #[cfg(not(feature = "semantic-code-search"))]
    let has_vector = false;
    Ok((bm25, has_vector))
}

#[cfg(feature = "semantic-code-search")]
async fn final_search_results(
    tool: &CodeSearchTool,
    query: &str,
    bm25_results: Vec<SearchResult>,
    has_vector: bool,
    limit: usize,
) -> Vec<SearchResult> {
    if has_vector && let Some(provider) = &tool.embedding_provider {
        return match provider.embed(query).await {
            Ok(query_emb) => {
                let vec_results = {
                    let cache = INDEX_CACHE.lock().unwrap();
                    let Some(cached) = cache.as_ref() else {
                        return Vec::new();
                    };
                    vector_search(cached, &query_emb, VECTOR_CANDIDATES).unwrap_or_default()
                };
                merge_results(bm25_results, vec_results, limit)
            }
            Err(e) => {
                tracing::warn!("Query embedding failed, BM25 only: {e}");
                truncate_results(bm25_results, limit)
            }
        };
    }

    truncate_results(bm25_results, limit)
}

#[cfg(not(feature = "semantic-code-search"))]
fn final_search_results(bm25_results: Vec<SearchResult>, limit: usize) -> Vec<SearchResult> {
    truncate_results(bm25_results, limit)
}

fn truncate_results(mut results: Vec<SearchResult>, limit: usize) -> Vec<SearchResult> {
    results.truncate(limit);
    results
}

fn format_search_results(results: &[SearchResult]) -> String {
    let mut output = String::new();
    for (i, result) in results.iter().enumerate() {
        let _ = write!(
            output,
            "── Result {} ── {}:{}-{} (score: {:.2})\n{}\n\n",
            i + 1,
            result.path,
            result.start_line,
            result.end_line,
            result.final_score,
            result.content
        );
    }
    output
}

fn successful_search_result(
    query: &str,
    requested_path: &str,
    working_dir: &Path,
    results: &[SearchResult],
) -> ToolResult {
    ToolResult::success(format_search_results(results)).with_output_profile(
        search_code_output_profile(query, requested_path, working_dir, results),
    )
}

fn search_code_output_profile(
    query: &str,
    requested_path: &str,
    working_dir: &Path,
    results: &[SearchResult],
) -> ToolOutputProfile {
    let anchors = results
        .iter()
        .map(|result| {
            let path = display_path_hint(Path::new(&result.path), working_dir);
            RetrievalAnchor {
                label: Some(format!(
                    "{}:{}-{}",
                    path, result.start_line, result.end_line
                )),
                read_path: Some(path),
                start_line: usize_to_u64(result.start_line),
                end_line: usize_to_u64(result.end_line),
            }
        })
        .collect();

    ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: format!("query=\"{query}\"; path=\"{requested_path}\""),
        total: None,
        shown: usize_to_u64(results.len()),
        anchors,
    })
}

fn display_path_hint(path: &Path, working_dir: &Path) -> String {
    path.strip_prefix(working_dir)
        .unwrap_or(path)
        .display()
        .to_string()
}

fn usize_to_u64(value: usize) -> Option<u64> {
    u64::try_from(value).ok()
}

#[async_trait]
impl Tool for CodeSearchTool {
    fn name(&self) -> &str {
        crate::tool_names::CODE_SEARCH
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::FileContentSearch
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Code search across the codebase. Use natural language queries about behavior, \
         patterns, or concepts. Returns relevant code snippets with file paths and line numbers. \
         This is your DEFAULT tool for discovering code -- use it before search_contents_by_grep when you need to \
         understand how something works rather than find an exact string."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::AllModes
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::FileSystem
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query about code behavior, patterns, or concepts."
                },
                "path": { "type": "string", "description": crate::path_guidance::DIRECTORY_PATH_DESCRIPTION },
                "limit": { "type": "integer", "description": "Max results (default: 10)." }
            },
            "required": ["query"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Search code semantically in default mode.",
            "Use search_code in default mode to find relevant implementations, behavior, and concepts before editing. It is the default discovery tool for behavior. Use path and limit filters for large projects. It returns paths and snippets; open exact files before making changes.",
            &[
                r#"{"query":"where plan mode filters visible tools","path":"crates/cersei-agent/src","limit":10}"#,
            ],
            "If results are too broad, add concrete identifiers or a path. If you need exact strings or regex, use search_contents_by_grep. If you only need paths, use search_paths_by_glob.",
        )
    }

    async fn execute(&self, input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
        let input: SearchInput = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let search_dir = match resolve_search_dir(&input, ctx) {
            Ok(search_dir) => search_dir,
            Err(error) => return ToolResult::error(error),
        };
        let limit = input.limit.unwrap_or(DEFAULT_RESULTS);

        #[cfg(feature = "semantic-code-search")]
        let rebuild_result = rebuild_index_if_needed(self, &search_dir).await;
        #[cfg(not(feature = "semantic-code-search"))]
        let rebuild_result = rebuild_index_if_needed(&search_dir);
        if let Err(error) = rebuild_result {
            return ToolResult::error(error);
        }

        let (bm25_results, has_vector) = match cached_bm25_results(&input.query) {
            Ok(results) => results,
            Err(error) => return ToolResult::error(error),
        };
        #[cfg(feature = "semantic-code-search")]
        let results =
            final_search_results(self, &input.query, bm25_results, has_vector, limit).await;
        #[cfg(not(feature = "semantic-code-search"))]
        let results = {
            let _ = has_vector;
            final_search_results(bm25_results, limit)
        };

        if results.is_empty() {
            return ToolResult::success(format!(
                "No results found for query: {}\nSearch directory: {}\nHint: Try different search terms or use search_contents_by_grep for exact patterns, then copy returned paths exactly.",
                input.query,
                search_dir.display()
            ));
        }

        let requested_path = input.path.as_deref().unwrap_or(".");
        successful_search_result(&input.query, requested_path, &ctx.working_dir, &results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn missing_search_dir_reports_cwd_and_requested_path() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = CodeSearchTool::new()
            .execute(
                serde_json::json!({
                    "query": "session memory",
                    "path": "crates/cerei"
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("Requested path: crates/cerei"));
        assert!(result.content.contains("Working directory:"));
        assert!(result.content.contains("copy the exact returned path"));
    }

    #[test]
    fn successful_results_carry_retrieval_profile_without_reformatting() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let result_path = temp.path().join("src/lib.rs");
        let result = SearchResult {
            path: result_path.display().to_string(),
            content: "fn retrieval_anchor() {}".to_string(),
            start_line: 7,
            end_line: 8,
            #[cfg(feature = "semantic-code-search")]
            bm25_score: 1.0,
            #[cfg(feature = "semantic-code-search")]
            vector_score: 0.0,
            final_score: 3.5,
        };
        let formatted = format_search_results(std::slice::from_ref(&result));
        let tool_result =
            successful_search_result("retrieval anchor", "src", temp.path(), &[result]);

        assert_eq!(tool_result.content, formatted);
        let ToolOutputProfile::Retrieval(profile) = tool_result.output_profile else {
            panic!("search_code success should be profiled as retrieval");
        };
        assert_eq!(profile.subject, "query=\"retrieval anchor\"; path=\"src\"");
        assert_eq!(profile.total, None);
        assert_eq!(profile.shown, Some(1));
        assert_eq!(profile.anchors.len(), 1);
        assert_eq!(profile.anchors[0].read_path.as_deref(), Some("src/lib.rs"));
        assert_eq!(profile.anchors[0].start_line, Some(7));
        assert_eq!(profile.anchors[0].end_line, Some(8));
    }
}
