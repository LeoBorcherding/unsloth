//! `edit_notebook` tool: edit Jupyter/IPython notebook cells.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolContract, ToolDisplayKind, ToolResult,
};

pub struct NotebookEditTool;

#[async_trait]
impl Tool for NotebookEditTool {
    fn name(&self) -> &str {
        crate::tool_names::NOTEBOOK_EDIT
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FileChange
    }

    fn description(&self) -> &str {
        "Edit a Jupyter notebook (.ipynb) cell by index. Can replace cell source or change cell type."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Write
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::FileSystem
    }

    fn permission_targets(
        &self,
        input: &Value,
        ctx: &ToolContext,
    ) -> Vec<crate::permissions::PermissionTarget> {
        input
            .get("file_path")
            .and_then(Value::as_str)
            .map(|path| {
                vec![crate::permissions::PermissionTarget::path_in_workdir(
                    path,
                    crate::permissions::PathAccess::Write,
                    &ctx.working_dir,
                )]
            })
            .unwrap_or_else(|| {
                vec![crate::permissions::PermissionTarget::category(
                    ToolCategory::FileSystem,
                )]
            })
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": crate::path_guidance::NOTEBOOK_PATH_DESCRIPTION },
                "cell_index": { "type": "integer", "description": "0-based cell index to edit" },
                "new_source": { "type": "string", "description": "New cell source content" },
                "cell_type": { "type": "string", "description": "Optional: 'code' or 'markdown'" }
            },
            "required": ["file_path", "cell_index", "new_source"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Edit one Jupyter notebook cell.",
            "Capability: replaces one cell in a .ipynb file addressed by zero-based cell_index. Inputs are file_path, cell_index, full new_source, and optional cell_type changed to code or markdown. The tool rewrites that cell only and expects a known cell index.",
            &[
                r#"{"file_path":"notebooks/demo.ipynb","cell_index":2,"new_source":"print(\"ok\")","cell_type":"code"}"#,
            ],
            "If the cell index is out of range, inspect the notebook structure first. If JSON parsing fails, repair the notebook outside this tool or use file tools with care.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            file_path: String,
            cell_index: usize,
            new_source: String,
            cell_type: Option<String>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        let path = crate::permissions::resolve_path(&input.file_path, &ctx.working_dir);
        if !path.exists() {
            return ToolResult::error(crate::path_guidance::missing_path_error(
                "Notebook",
                "file_path",
                &input.file_path,
                &path,
                &ctx.working_dir,
            ));
        }

        let content = match tokio::fs::read_to_string(&path).await {
            Ok(c) => c,
            Err(e) => {
                return ToolResult::error(crate::path_guidance::path_io_error(
                    "Failed to read notebook",
                    &e,
                    "file_path",
                    &input.file_path,
                    &path,
                    &ctx.working_dir,
                ));
            }
        };

        let mut notebook: Value = match serde_json::from_str(&content) {
            Ok(n) => n,
            Err(e) => return ToolResult::error(format!("Invalid notebook JSON: {}", e)),
        };

        let cells = match notebook.get_mut("cells").and_then(|c| c.as_array_mut()) {
            Some(c) => c,
            None => return ToolResult::error("Notebook has no 'cells' array"),
        };

        if input.cell_index >= cells.len() {
            return ToolResult::error(format!(
                "Cell index {} out of range (notebook has {} cells)",
                input.cell_index,
                cells.len()
            ));
        }

        // Update cell source (notebooks store source as array of lines)
        let source_lines: Vec<Value> = input
            .new_source
            .lines()
            .enumerate()
            .map(|(i, line)| {
                if i < input.new_source.lines().count() - 1 {
                    Value::String(format!("{}\n", line))
                } else {
                    Value::String(line.to_string())
                }
            })
            .collect();

        cells[input.cell_index]["source"] = Value::Array(source_lines);

        if let Some(ct) = &input.cell_type {
            cells[input.cell_index]["cell_type"] = Value::String(ct.clone());
        }

        // Clear outputs for code cells
        if cells[input.cell_index]["cell_type"].as_str() == Some("code") {
            cells[input.cell_index]["outputs"] = Value::Array(vec![]);
            cells[input.cell_index]["execution_count"] = Value::Null;
        }

        let output = serde_json::to_string_pretty(&notebook).unwrap_or_default();
        let _mimir_write = ctx
            .tool_runtime
            .begin_mimir_file_write(&ctx.session_id, &path);
        match tokio::fs::write(&path, &output).await {
            Ok(()) => {
                ctx.tool_runtime.record_file_context(
                    &ctx.session_id,
                    &path,
                    &output,
                    crate::FileContextSource::MimirEdited,
                );
                ToolResult::success(format!(
                    "Updated cell {} in {}",
                    input.cell_index, input.file_path
                ))
            }
            Err(e) => ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to write notebook",
                &e,
                "file_path",
                &input.file_path,
                &path,
                &ctx.working_dir,
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_notebook_edit() {
        let tmp = tempfile::tempdir().unwrap();
        let nb_path = tmp.path().join("test.ipynb");
        let notebook = serde_json::json!({
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                {"cell_type": "code", "source": ["print('hello')\n"], "outputs": [], "metadata": {}},
                {"cell_type": "markdown", "source": ["# Title\n"], "metadata": {}}
            ]
        });
        std::fs::write(&nb_path, serde_json::to_string(&notebook).unwrap()).unwrap();

        let tool = NotebookEditTool;
        let ctx = crate::test_support::tool_context(tmp.path().to_path_buf());
        let result = tool
            .execute(
                serde_json::json!({
                    "file_path": nb_path.display().to_string(),
                    "cell_index": 0,
                    "new_source": "print('updated')"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("Updated cell 0"));

        // Verify
        let content: Value =
            serde_json::from_str(&std::fs::read_to_string(&nb_path).unwrap()).unwrap();
        let source = content["cells"][0]["source"][0].as_str().unwrap();
        assert!(source.contains("updated"));
        let records = ctx.tool_runtime.drain_file_context_records(&ctx.session_id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].path, nb_path);
        assert_eq!(records[0].source, crate::FileContextSource::MimirEdited);
        assert!(!records[0].requires_reread);
    }

    #[tokio::test]
    async fn relative_path_resolves_from_working_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let nb_path = tmp.path().join("test.ipynb");
        let notebook = serde_json::json!({
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                {"cell_type": "markdown", "source": ["# Title\n"], "metadata": {}}
            ]
        });
        std::fs::write(&nb_path, serde_json::to_string(&notebook).unwrap()).unwrap();

        let tool = NotebookEditTool;
        let result = tool
            .execute(
                serde_json::json!({
                    "file_path": "test.ipynb",
                    "cell_index": 0,
                    "new_source": "# Updated"
                }),
                &crate::test_support::tool_context(tmp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        let content: Value =
            serde_json::from_str(&std::fs::read_to_string(&nb_path).unwrap()).unwrap();
        assert_eq!(content["cells"][0]["source"][0], "# Updated");
    }
}
