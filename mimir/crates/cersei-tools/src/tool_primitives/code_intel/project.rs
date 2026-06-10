//! Project-level code intelligence helpers.

use super::{analyze_file, FileIntel};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Scan a project directory and return important files first.
#[must_use]
pub fn scan_project(root: &Path, max_files: usize) -> Vec<FileIntel> {
    let files = discover_source_files(root, 200);
    if files.is_empty() {
        return vec![];
    }

    let mut intels = Vec::new();
    let mut import_counts = HashMap::<String, usize>::new();
    for file_path in &files {
        if let Ok(source) = std::fs::read_to_string(file_path) {
            let truncated = source.lines().take(500).collect::<Vec<_>>().join("\n");
            if let Some(intel) = analyze_file(file_path, &truncated) {
                for import in &intel.imports {
                    *import_counts.entry(import.clone()).or_insert(0) += 1;
                }
                intels.push(intel);
            }
        }
    }

    let mut scored = intels
        .iter()
        .enumerate()
        .map(|(index, intel)| (score_file(intel, &import_counts), index))
        .collect::<Vec<_>>();
    scored.sort_by_key(|entry| Reverse(entry.0));

    scored
        .into_iter()
        .take(max_files)
        .map(|(_, index)| intels[index].clone())
        .collect()
}

/// Format a project scan for injection into prompts.
#[must_use]
pub fn format_project_intel(intels: &[FileIntel]) -> String {
    let mut out = String::new();

    for intel in intels {
        let symbols = intel
            .symbols
            .iter()
            .take(8)
            .map(|symbol| format!("{} {}", symbol.kind.label(), symbol.name))
            .collect::<Vec<_>>();
        let imports = intel.imports.iter().take(5).cloned().collect::<Vec<_>>();

        out.push_str("• ");
        out.push_str(&intel.path.display().to_string());
        out.push_str(" — ");
        if !symbols.is_empty() {
            out.push_str(&symbols.join(", "));
        }
        if !imports.is_empty() {
            if !symbols.is_empty() {
                out.push_str(" | imports: ");
            }
            out.push_str(&imports.join(", "));
        }
        out.push('\n');
    }

    out
}

fn score_file(intel: &FileIntel, import_counts: &HashMap<String, usize>) -> usize {
    let mut score = 0usize;
    let path = intel.path.display().to_string();
    let filename = intel
        .path
        .file_name()
        .and_then(|file| file.to_str())
        .unwrap_or("");

    if matches!(
        filename,
        "main.rs"
            | "lib.rs"
            | "mod.rs"
            | "index.ts"
            | "index.tsx"
            | "App.tsx"
            | "App.ts"
            | "main.ts"
            | "main.tsx"
            | "main.py"
            | "__init__.py"
            | "main.go"
            | "app.go"
    ) {
        score += 100;
    }

    if matches!(
        filename,
        "package.json"
            | "Cargo.toml"
            | "tsconfig.json"
            | "pyproject.toml"
            | "go.mod"
            | "vite.config.ts"
    ) {
        score += 80;
    }

    if path.contains("store")
        || path.contains("state")
        || path.contains("context")
        || path.contains("reducer")
    {
        score += 60;
    }

    if path.contains("types") || path.contains("interfaces") || filename.ends_with(".d.ts") {
        score += 40;
    }

    for import in &intel.imports {
        if let Some(count) = import_counts.get(import) {
            score += count * 5;
        }
    }

    score + intel.symbols.len() * 3
}

fn discover_source_files(root: &Path, max: usize) -> Vec<PathBuf> {
    let output = std::process::Command::new("git")
        .args(["ls-files", "--cached", "--others", "--exclude-standard"])
        .current_dir(root)
        .output()
        .ok();

    let files = output
        .filter(|output| output.status.success())
        .map(|output| {
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .filter(|line| {
                    let ext = line.rsplit('.').next().unwrap_or("");
                    matches!(
                        ext,
                        "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "go" | "mjs" | "cjs" | "mts"
                    )
                })
                .take(max)
                .map(|line| root.join(line))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    if files.is_empty() {
        walkdir_source_files(root, max)
    } else {
        files
    }
}

fn walkdir_source_files(root: &Path, max: usize) -> Vec<PathBuf> {
    fn walk(dir: &Path, excluded: &[&str], files: &mut Vec<PathBuf>, max: usize) {
        if files.len() >= max {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            if files.len() >= max {
                return;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || excluded.contains(&name.as_str()) {
                continue;
            }
            let path = entry.path();
            if path.is_file() {
                let ext = path
                    .extension()
                    .and_then(|value| value.to_str())
                    .unwrap_or("");
                if matches!(ext, "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "go") {
                    files.push(path);
                }
            } else if path.is_dir() {
                walk(&path, excluded, files, max);
            }
        }
    }

    let excluded = [
        "node_modules",
        "target",
        ".git",
        "__pycache__",
        "venv",
        ".venv",
        "dist",
        "build",
    ];
    let mut files = Vec::new();
    walk(root, &excluded, &mut files, max);
    files
}
