//! Code intelligence via tree-sitter: extract imports, symbols, and build dependency graphs.
//!
//! Supports: Rust, TypeScript/JavaScript, Python, Go.
//! Used to intelligently select which files to read for codebase analysis.

use std::path::{Path, PathBuf};
use tree_sitter::{Node, Parser};

mod go;
mod project;
mod python;
mod rust;
mod typescript;

pub use project::{format_project_intel, scan_project};

/// A file's extracted metadata.
#[derive(Debug, Clone, Default)]
pub struct FileIntel {
    pub path: PathBuf,
    pub language: Language,
    pub imports: Vec<String>,
    pub symbols: Vec<Symbol>,
}

/// A symbol extracted from source code.
#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub kind: SymbolKind,
    pub line: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    Function,
    Struct,
    Class,
    Interface,
    Enum,
    Module,
    Type,
    Constant,
}

impl SymbolKind {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Function => "fn",
            Self::Struct => "struct",
            Self::Class => "class",
            Self::Interface => "interface",
            Self::Enum => "enum",
            Self::Module => "mod",
            Self::Type => "type",
            Self::Constant => "const",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Language {
    Rust,
    TypeScript,
    JavaScript,
    Python,
    Go,
    #[default]
    Unknown,
}

impl Language {
    #[must_use]
    pub fn from_extension(ext: &str) -> Self {
        match ext {
            "rs" => Self::Rust,
            "ts" | "tsx" => Self::TypeScript,
            "js" | "jsx" | "mjs" | "cjs" => Self::JavaScript,
            "py" | "pyi" => Self::Python,
            "go" => Self::Go,
            _ => Self::Unknown,
        }
    }
}

/// Extract imports and symbols from a source file.
#[must_use]
pub fn analyze_file(path: &Path, source: &str) -> Option<FileIntel> {
    let ext = path.extension()?.to_str()?;
    let lang = Language::from_extension(ext);
    if lang == Language::Unknown {
        return None;
    }

    let mut parser = Parser::new();
    let ts_lang = match lang {
        Language::Rust => tree_sitter_rust::LANGUAGE.into(),
        Language::TypeScript | Language::JavaScript => {
            tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
        }
        Language::Python => tree_sitter_python::LANGUAGE.into(),
        Language::Go => tree_sitter_go::LANGUAGE.into(),
        Language::Unknown => return None,
    };
    parser.set_language(&ts_lang).ok()?;
    let tree = parser.parse(source, None)?;
    let root = tree.root_node();
    let bytes = source.as_bytes();

    let mut imports = Vec::new();
    let mut symbols = Vec::new();

    // Walk AST and extract imports + symbols
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        let kind = node.kind();

        match lang {
            Language::Rust => rust::extract(node, bytes, &mut imports, &mut symbols),
            Language::TypeScript | Language::JavaScript => {
                typescript::extract(node, bytes, &mut imports, &mut symbols, &mut stack);
            }
            Language::Python => python::extract(node, bytes, &mut imports, &mut symbols),
            Language::Go => go::extract(node, bytes, &mut imports, &mut symbols),
            Language::Unknown => {}
        }

        // Push children for traversal (only top-level for performance)
        if node.child_count() > 0 && is_container_node(kind) {
            for i in 0..node.child_count() {
                if let Some(child) = u32::try_from(i).ok().and_then(|i| node.child(i)) {
                    stack.push(child);
                }
            }
        }
    }

    Some(FileIntel {
        path: path.to_path_buf(),
        language: lang,
        imports,
        symbols,
    })
}

fn push_named_symbol(node: Node<'_>, bytes: &[u8], kind: SymbolKind, symbols: &mut Vec<Symbol>) {
    if let Some(name) = node.child_by_field_name("name") {
        if let Ok(name) = name.utf8_text(bytes) {
            symbols.push(Symbol {
                name: name.to_string(),
                kind,
                line: node.start_position().row + 1,
            });
        }
    }
}

/// Only descend into container nodes (not function bodies, etc.)
fn is_container_node(kind: &str) -> bool {
    matches!(
        kind,
        "source_file"
            | "program"
            | "module"
            | "declaration_list"
            | "block"
            | "statement_block"
            | "export_statement"
            | "type_declaration"
            | "impl_item" // Rust impl blocks contain methods
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_analyze_rust_file() {
        let source = r#"
use std::collections::HashMap;
use serde::Serialize;

pub struct Config {
    pub name: String,
}

pub fn load_config() -> Config {
    Config { name: "test".into() }
}

enum Mode { Fast, Slow }
"#;
        let intel = analyze_file(Path::new("test.rs"), source).unwrap();
        assert_eq!(intel.language, Language::Rust);
        assert!(intel.imports.len() >= 2);
        assert!(
            intel
                .symbols
                .iter()
                .any(|s| s.name == "Config" && s.kind == SymbolKind::Struct)
        );
        assert!(
            intel
                .symbols
                .iter()
                .any(|s| s.name == "load_config" && s.kind == SymbolKind::Function)
        );
    }

    #[test]
    fn test_analyze_typescript_file() {
        let source = r#"
import { useState } from "react";
import { create } from "zustand";

interface AppState {
    count: number;
}

function increment() {}

class App {}

export type Config = { name: string };
"#;
        let intel = analyze_file(Path::new("test.ts"), source).unwrap();
        assert_eq!(intel.language, Language::TypeScript);
        assert!(intel.imports.iter().any(|i| i.contains("react")));
        assert!(
            intel
                .symbols
                .iter()
                .any(|s| s.name == "AppState" && s.kind == SymbolKind::Interface)
        );
        assert!(
            intel
                .symbols
                .iter()
                .any(|s| s.name == "increment" && s.kind == SymbolKind::Function)
        );
    }

    #[test]
    fn test_analyze_python_file() {
        let source = r"
import os
from pathlib import Path

class MyModel:
    pass

def train():
    pass
";
        let intel = analyze_file(Path::new("test.py"), source).unwrap();
        assert_eq!(intel.language, Language::Python);
        assert!(intel.imports.len() >= 2);
        assert!(
            intel
                .symbols
                .iter()
                .any(|s| s.name == "MyModel" && s.kind == SymbolKind::Class)
        );
        assert!(
            intel
                .symbols
                .iter()
                .any(|s| s.name == "train" && s.kind == SymbolKind::Function)
        );
    }

    #[test]
    fn test_language_detection() {
        assert_eq!(Language::from_extension("rs"), Language::Rust);
        assert_eq!(Language::from_extension("tsx"), Language::TypeScript);
        assert_eq!(Language::from_extension("py"), Language::Python);
        assert_eq!(Language::from_extension("go"), Language::Go);
        assert_eq!(Language::from_extension("md"), Language::Unknown);
    }
}
