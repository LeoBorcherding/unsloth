//! Whole-symbol replacement tool backed by local tree-sitter analysis.

use crate::permissions::{PathAccess, PermissionTarget};
use crate::tool_primitives::code_intel::{self, SymbolLookupError};
use crate::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileContextSource, PermissionLevel,
    PermissionPreview, Tool, ToolCategory, ToolContext, ToolDisplayKind, ToolDisplayLabels,
    ToolOutputProfile, ToolPresentation, ToolResult, ToolRetryPolicy,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};

pub struct ReplaceSymbolTool;

const FILE_CHANGE_CONTEXT_LINES: usize = 3;
const TEMP_FILE_MARKER: &str = ".replace_symbol.";

#[async_trait]
impl Tool for ReplaceSymbolTool {
    fn name(&self) -> &str {
        crate::tool_names::REPLACE_SYMBOL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FileChange
    }

    fn presentation(&self) -> ToolPresentation {
        replace_symbol_presentation()
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Replace complete functions, classes, types, or other symbols using local tree-sitter analysis."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Write
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::FileSystem
    }

    fn permission_targets(&self, input: &Value, ctx: &ToolContext) -> Vec<PermissionTarget> {
        let Some(replacements) = input.get("replacements").and_then(Value::as_array) else {
            return vec![PermissionTarget::category(ToolCategory::FileSystem)];
        };
        let targets = replacements
            .iter()
            .filter_map(|replacement| replacement.get("path").and_then(Value::as_str))
            .map(|path| {
                PermissionTarget::path_in_workdir(path, PathAccess::Write, &ctx.working_dir)
            })
            .collect::<Vec<_>>();
        if targets.is_empty() {
            vec![PermissionTarget::category(ToolCategory::FileSystem)]
        } else {
            targets
        }
    }

    fn permission_preview(&self, input: &Value, ctx: &ToolContext) -> Option<PermissionPreview> {
        let request = parse_input(input.clone()).ok()?;
        let batch = resolve_batch(request, ctx).ok()?;
        let profile = batch.file_change_profile();
        (!profile.files.is_empty()).then_some(PermissionPreview::FileChange(profile))
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "replacements": {
                    "type": "array",
                    "description": "Symbol replacements to resolve before any file is written.",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "path": { "type": "string", "description": crate::path_guidance::FILE_PATH_DESCRIPTION },
                            "symbol": {
                                "type": "string",
                                "description": "Symbol name or suffix-qualified name. Rust :: separators and dotted names are both accepted."
                            },
                            "type": {
                                "type": "string",
                                "description": "Optional symbol type filter: function, method, struct, class, interface, trait, enum, module, type, const."
                            },
                            "text": {
                                "type": "string",
                                "description": "Complete replacement text for the symbol, including signature and body."
                            }
                        },
                        "required": ["path", "symbol", "text"]
                    }
                }
            },
            "required": ["replacements"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Replace complete source-code symbols.",
            "Use replace_symbol when replacing a whole function, method, class, struct, enum, module, type, interface, trait, or constant in Rust, TypeScript/JavaScript, Python, or Go. Resolve by symbol name, suffix-qualified name, or Rust :: syntax. Short names use the first compatible parser-order match; use a suffix-qualified symbol when targeting a specific nested or member symbol. Overlapping replacement ranges are rejected before any file is written. Writes are committed atomically per file; a later file write failure is not rolled back across earlier files.",
            &[
                r#"{"replacements":[{"path":"src/lib.rs","symbol":"Config::load","type":"function","text":"pub fn load() -> Self {\n    Self::default()\n}"}]}"#,
                r#"{"replacements":[{"path":"src/app.ts","symbol":"App.render","type":"method","text":"render() {\n  return null;\n}"}]}"#,
            ],
            "If a symbol is missing, read_file the file or search_code for the exact containing symbol and retry with a suffix-qualified symbol plus type.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let request = match parse_input(input) {
            Ok(request) => request,
            Err(error) => {
                return ToolResult::error(error)
                    .with_retry_policy(ToolRetryPolicy::ContractRejected)
                    .with_presentation(replace_symbol_presentation());
            }
        };

        let batch = match resolve_batch(request, ctx) {
            Ok(batch) => batch,
            Err(error) => {
                return ToolResult::error(error)
                    .with_retry_policy(ToolRetryPolicy::ContractRejected)
                    .with_presentation(replace_symbol_presentation());
            }
        };

        for file in &batch.files {
            let _mimir_write = ctx
                .tool_runtime
                .begin_mimir_file_write(&ctx.session_id, &file.path);
            if let Err(error) = write_file_atomically(&file.path, &file.after).await {
                return ToolResult::error(crate::path_guidance::path_io_error(
                    "Failed to write symbol replacement",
                    &error,
                    "path",
                    &file.display_path,
                    &file.path,
                    &ctx.working_dir,
                ))
                .with_presentation(replace_symbol_presentation());
            }
            ctx.tool_runtime.record_file_context(
                &ctx.session_id,
                &file.path,
                &file.after,
                FileContextSource::MimirEdited,
            );
        }

        let profile = batch.file_change_profile();
        ToolResult::success(batch.success_content())
            .with_output_profile(ToolOutputProfile::FileChange(profile))
            .with_presentation(replace_symbol_presentation())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct ReplaceSymbolInput {
    replacements: Vec<ReplacementInput>,
}

#[derive(Debug, Clone, Deserialize)]
struct ReplacementInput {
    path: String,
    symbol: String,
    text: String,
    #[serde(rename = "type")]
    symbol_type: Option<String>,
}

#[derive(Debug)]
struct PendingFile {
    display_path: String,
    path: PathBuf,
    replacements: Vec<IndexedReplacement>,
}

#[derive(Debug, Clone)]
struct IndexedReplacement {
    index: usize,
    input: ReplacementInput,
}

#[derive(Debug)]
struct ResolvedBatch {
    files: Vec<ResolvedFile>,
}

#[derive(Debug)]
struct ResolvedFile {
    display_path: String,
    path: PathBuf,
    before: String,
    after: String,
    replacements: Vec<ResolvedReplacement>,
}

#[derive(Debug, Clone)]
struct ResolvedReplacement {
    index: usize,
    symbol: String,
    range: Range<usize>,
    text: String,
}

fn replace_symbol_presentation() -> ToolPresentation {
    ToolPresentation::new(ToolDisplayKind::FileChange).with_labels(
        ToolDisplayLabels::new()
            .running("Replacing symbols")
            .success("Replaced symbols")
            .error("Symbol replace failed"),
    )
}

fn parse_input(input: Value) -> Result<ReplaceSymbolInput, String> {
    serde_json::from_value(input).map_err(|error| format!("Invalid input: {error}"))
}

fn resolve_batch(request: ReplaceSymbolInput, ctx: &ToolContext) -> Result<ResolvedBatch, String> {
    if request.replacements.is_empty() {
        return Err("replace_symbol requires at least one replacement".to_string());
    }

    let mut pending_by_path = BTreeMap::<PathBuf, PendingFile>::new();
    for (index, input) in request.replacements.into_iter().enumerate() {
        if input.path.trim().is_empty() {
            return Err(format!("replacement {index}: path must not be empty"));
        }
        if input.symbol.trim().is_empty() {
            return Err(format!("replacement {index}: symbol must not be empty"));
        }
        let path = crate::permissions::resolve_path(&input.path, &ctx.working_dir);
        let entry = pending_by_path
            .entry(path.clone())
            .or_insert_with(|| PendingFile {
                display_path: input.path.clone(),
                path,
                replacements: Vec::new(),
            });
        entry.replacements.push(IndexedReplacement { index, input });
    }

    let mut files = Vec::new();
    for pending in pending_by_path.into_values() {
        if !pending.path.exists() {
            return Err(crate::path_guidance::missing_path_error(
                "File",
                "path",
                &pending.display_path,
                &pending.path,
                &ctx.working_dir,
            ));
        }
        let before = std::fs::read_to_string(&pending.path).map_err(|error| {
            crate::path_guidance::path_io_error(
                "Failed to read file before symbol replacement",
                &error,
                "path",
                &pending.display_path,
                &pending.path,
                &ctx.working_dir,
            )
        })?;
        let intel = code_intel::analyze_file(&pending.path, &before).ok_or_else(|| {
            format!(
                "replace_symbol does not support this file type: {}. Supported source files: Rust, TypeScript/JavaScript, Python, and Go.",
                pending.display_path
            )
        })?;

        let mut replacements = Vec::new();
        for replacement in pending.replacements {
            let symbol = code_intel::resolve_symbol(
                &intel.symbols,
                &replacement.input.symbol,
                replacement.input.symbol_type.as_deref(),
            )
            .map_err(|error| {
                format_symbol_error(&pending.display_path, replacement.index, &error)
            })?;
            replacements.push(ResolvedReplacement {
                index: replacement.index,
                symbol: symbol.qualified_name(),
                range: symbol.replacement_range.clone(),
                text: replacement.input.text,
            });
        }

        reject_overlapping_replacements(&pending.display_path, &replacements)?;
        let after = apply_replacements(&before, &replacements);
        files.push(ResolvedFile {
            display_path: pending.display_path,
            path: pending.path,
            before,
            after,
            replacements,
        });
    }

    Ok(ResolvedBatch { files })
}

fn format_symbol_error(path: &str, index: usize, error: &SymbolLookupError) -> String {
    format!("replacement {index} in {path}: {error}")
}

fn reject_overlapping_replacements(
    display_path: &str,
    replacements: &[ResolvedReplacement],
) -> Result<(), String> {
    let mut sorted = replacements.to_vec();
    sorted.sort_by_key(|replacement| replacement.range.start);
    for pair in sorted.windows(2) {
        let current = &pair[0];
        let next = &pair[1];
        if next.range.start < current.range.end {
            return Err(format!(
                "Overlapping replacements in {display_path}: replacement {} (`{}`) overlaps replacement {} (`{}`).",
                current.index, current.symbol, next.index, next.symbol
            ));
        }
    }
    Ok(())
}

fn apply_replacements(source: &str, replacements: &[ResolvedReplacement]) -> String {
    let mut output = source.to_string();
    let mut descending = replacements.to_vec();
    descending.sort_by_key(|replacement| Reverse(replacement.range.start));
    for replacement in descending {
        output.replace_range(replacement.range, &replacement.text);
    }
    output
}

async fn write_file_atomically(path: &Path, content: &str) -> Result<(), std::io::Error> {
    let temp_path = temp_sibling_path(path);
    if let Err(error) = tokio::fs::write(&temp_path, content).await {
        let _ = tokio::fs::remove_file(&temp_path).await;
        return Err(error);
    }
    if let Err(error) = tokio::fs::rename(&temp_path, path).await {
        let _ = tokio::fs::remove_file(&temp_path).await;
        return Err(error);
    }
    Ok(())
}

fn temp_sibling_path(path: &Path) -> PathBuf {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path.file_name().map_or_else(
        || "target".to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    parent.join(format!(
        ".{file_name}{TEMP_FILE_MARKER}{}.tmp",
        uuid::Uuid::new_v4()
    ))
}

impl ResolvedBatch {
    fn file_change_profile(&self) -> FileChangeProfile {
        FileChangeProfile {
            files: self
                .files
                .iter()
                .filter(|file| file.before != file.after)
                .map(|file| {
                    FileChangeFile::from_text_diff(
                        file.display_path.clone(),
                        FileChangeStatus::Updated,
                        &file.before,
                        &file.after,
                        Some(u64::try_from(file.replacements.len()).unwrap_or(u64::MAX)),
                        FILE_CHANGE_CONTEXT_LINES,
                    )
                })
                .collect(),
        }
    }

    fn success_content(&self) -> String {
        let replacement_count = self
            .files
            .iter()
            .map(|file| file.replacements.len())
            .sum::<usize>();
        let mut lines = vec![format!(
            "Replaced {replacement_count} symbol(s) across {} file(s):",
            self.files.len()
        )];
        for file in &self.files {
            let symbols = file
                .replacements
                .iter()
                .map(|replacement| replacement.symbol.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!("  {}: {symbols}", file.display_path));
        }
        lines.push("Any existing hash anchors for these symbols are now stale.".to_string());
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_no_replace_symbol_temps(dir: &std::path::Path) {
        let leftovers = std::fs::read_dir(dir)
            .expect("directory should be readable")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(TEMP_FILE_MARKER))
            .collect::<Vec<_>>();
        assert!(leftovers.is_empty(), "unexpected temp files: {leftovers:?}");
    }

    #[tokio::test]
    async fn replace_symbol_single_replacement() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("src/lib.rs");
        std::fs::create_dir_all(path.parent().expect("path should have parent"))
            .expect("parent dir should be created");
        std::fs::write(&path, "fn greet() {\n    println!(\"old\");\n}\n")
            .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [{
                        "path": "src/lib.rs",
                        "symbol": "greet",
                        "type": "function",
                        "text": "fn greet() {\n    println!(\"new\");\n}\n"
                    }]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(
            result
                .content
                .contains("Any existing hash anchors for these symbols are now stale.")
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("fixture should be readable"),
            "fn greet() {\n    println!(\"new\");\n}\n"
        );
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::FileChange(_)
        ));
        let records = ctx.tool_runtime.drain_file_context_records(&ctx.session_id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].path, path);
        assert_eq!(records[0].source, FileContextSource::MimirEdited);
        assert!(!records[0].requires_reread);
    }

    #[tokio::test]
    async fn replace_symbol_tsx_component_replacement() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("src/View.tsx");
        std::fs::create_dir_all(path.parent().expect("path should have parent"))
            .expect("parent dir should be created");
        std::fs::write(
            &path,
            "import React from \"react\";\n\nexport const Card = () => <section className=\"old\" />;\n",
        )
        .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [{
                        "path": "src/View.tsx",
                        "symbol": "Card",
                        "type": "function",
                        "text": "export const Card = () => <section className=\"new\" />;\n"
                    }]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(&path).expect("fixture should be readable"),
            "import React from \"react\";\n\nexport const Card = () => <section className=\"new\" />;\n"
        );
        assert_no_replace_symbol_temps(path.parent().expect("path should have parent"));
    }

    #[tokio::test]
    async fn replace_symbol_jsx_function_replacement() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("Button.jsx");
        std::fs::write(
            &path,
            "export function Button() {\n  return <button>Old</button>;\n}\n",
        )
        .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [{
                        "path": "Button.jsx",
                        "symbol": "Button",
                        "type": "function",
                        "text": "export function Button() {\n  return <button>New</button>;\n}\n"
                    }]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(&path).expect("fixture should be readable"),
            "export function Button() {\n  return <button>New</button>;\n}\n"
        );
    }

    #[tokio::test]
    async fn replace_symbol_plain_typescript_and_javascript_still_work() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let ts_path = temp.path().join("worker.ts");
        let js_path = temp.path().join("worker.js");
        std::fs::write(
            &ts_path,
            "export function run(value: number) {\n  return value + 1;\n}\n",
        )
        .expect("typescript fixture should be written");
        std::fs::write(
            &js_path,
            "function greet(name) {\n  return `hi ${name}`;\n}\n",
        )
        .expect("javascript fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [
                        {
                            "path": "worker.ts",
                            "symbol": "run",
                            "type": "function",
                            "text": "export function run(value: number) {\n  return value + 2;\n}\n"
                        },
                        {
                            "path": "worker.js",
                            "symbol": "greet",
                            "type": "function",
                            "text": "function greet(name) {\n  return `hello ${name}`;\n}\n"
                        }
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(&ts_path).expect("typescript fixture should be readable"),
            "export function run(value: number) {\n  return value + 2;\n}\n"
        );
        assert_eq!(
            std::fs::read_to_string(&js_path).expect("javascript fixture should be readable"),
            "function greet(name) {\n  return `hello ${name}`;\n}\n"
        );
    }

    #[tokio::test]
    async fn replace_symbol_multi_symbol_same_file() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("lib.rs");
        std::fs::write(&path, "fn one() -> i32 { 1 }\nfn two() -> i32 { 2 }\n")
            .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [
                        {
                            "path": "lib.rs",
                            "symbol": "one",
                            "text": "fn one() -> i32 { 10 }\n"
                        },
                        {
                            "path": "lib.rs",
                            "symbol": "two",
                            "text": "fn two() -> i32 { 20 }\n"
                        }
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(&path).expect("fixture should be readable"),
            "fn one() -> i32 { 10 }\nfn two() -> i32 { 20 }\n"
        );
    }

    #[tokio::test]
    async fn replace_symbol_multi_file_batch() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let rust_path = temp.path().join("lib.rs");
        let py_path = temp.path().join("model.py");
        std::fs::write(&rust_path, "fn one() -> i32 { 1 }\n").expect("rust fixture");
        std::fs::write(&py_path, "def train():\n    return 1\n").expect("python fixture");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [
                        {
                            "path": "lib.rs",
                            "symbol": "one",
                            "text": "fn one() -> i32 { 2 }\n"
                        },
                        {
                            "path": "model.py",
                            "symbol": "train",
                            "text": "def train():\n    return 2\n"
                        }
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(&rust_path).expect("rust fixture should be readable"),
            "fn one() -> i32 { 2 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(&py_path).expect("python fixture should be readable"),
            "def train():\n    return 2\n"
        );
    }

    #[tokio::test]
    async fn replace_symbol_rejects_missing_symbol_atomically() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("lib.rs");
        let original = "fn one() -> i32 { 1 }\n";
        std::fs::write(&path, original).expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [
                        {
                            "path": "lib.rs",
                            "symbol": "one",
                            "text": "fn one() -> i32 { 2 }\n"
                        },
                        {
                            "path": "lib.rs",
                            "symbol": "missing",
                            "text": "fn missing() {}\n"
                        }
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert_eq!(
            std::fs::read_to_string(&path).expect("fixture should be readable"),
            original
        );
    }

    #[tokio::test]
    async fn replace_symbol_uses_first_matching_symbol() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("lib.rs");
        std::fs::write(
            &path,
            "mod a {\n    pub fn run() {}\n}\nmod b {\n    pub fn run() {}\n}\n",
        )
        .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [{
                        "path": "lib.rs",
                        "symbol": "run",
                        "text": "    pub fn run() { println!(\"new\"); }\n"
                    }]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(&path).expect("fixture should be readable"),
            "mod a {\n    pub fn run() { println!(\"new\"); }\n}\nmod b {\n    pub fn run() {}\n}\n"
        );
    }

    #[tokio::test]
    async fn replace_symbol_rejects_overlapping_ranges() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("lib.rs");
        std::fs::write(&path, "mod a {\n    pub fn run() {}\n}\n")
            .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReplaceSymbolTool
            .execute(
                serde_json::json!({
                    "replacements": [
                        {
                            "path": "lib.rs",
                            "symbol": "a",
                            "type": "module",
                            "text": "mod a {}\n"
                        },
                        {
                            "path": "lib.rs",
                            "symbol": "a.run",
                            "type": "function",
                            "text": "pub fn run() { println!(\"new\"); }\n"
                        }
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("Overlapping replacements"));
    }

    #[test]
    fn replace_symbol_permission_preview_renders_diff() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("lib.rs");
        std::fs::write(&path, "fn greet() {\n    println!(\"old\");\n}\n")
            .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let preview = ReplaceSymbolTool
            .permission_preview(
                &serde_json::json!({
                    "replacements": [{
                        "path": "lib.rs",
                        "symbol": "greet",
                        "text": "fn greet() {\n    println!(\"new\");\n}\n"
                    }]
                }),
                &ctx,
            )
            .expect("preview should be generated");

        let PermissionPreview::FileChange(profile) = preview;
        let file = profile
            .files
            .first()
            .expect("profile should include a file");
        assert_eq!(file.path, "lib.rs");
        assert_eq!(file.additions, 1);
        assert_eq!(file.deletions, 1);
    }
}
