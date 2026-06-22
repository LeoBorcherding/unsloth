//! Code intelligence via tree-sitter: extract imports, symbols, and build dependency graphs.
//!
//! Supports: Rust, TypeScript/JavaScript, Python, Go.
//! Used to intelligently select which files to read for codebase analysis.

use std::ops::Range;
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
    pub byte_range: Range<usize>,
    pub line_range: Range<usize>,
    pub parent_qualified_name: Option<String>,
    pub replacement_range: Range<usize>,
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

    #[must_use]
    pub fn matches_filter(&self, filter: &str) -> bool {
        let filter = filter.trim().to_ascii_lowercase();
        matches!(
            (*self, filter.as_str()),
            (Self::Function, "fn" | "function" | "method")
                | (Self::Struct, "struct")
                | (Self::Class, "class")
                | (Self::Interface, "interface" | "trait")
                | (Self::Enum, "enum")
                | (Self::Module, "module" | "mod")
                | (Self::Type, "type" | "type_alias" | "alias")
                | (Self::Constant, "const" | "constant")
        )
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
    let ts_lang = grammar_for_extension(ext, lang)?;
    parser.set_language(&ts_lang).ok()?;
    let tree = parser.parse(source, None)?;
    let root = tree.root_node();

    let mut imports = Vec::new();
    let mut symbols = Vec::new();
    visit_node(root, lang, source, &mut imports, &mut symbols, &[]);

    Some(FileIntel {
        path: path.to_path_buf(),
        language: lang,
        imports,
        symbols,
    })
}

fn grammar_for_extension(ext: &str, lang: Language) -> Option<tree_sitter::Language> {
    match lang {
        Language::Rust => Some(tree_sitter_rust::LANGUAGE.into()),
        Language::TypeScript | Language::JavaScript if matches!(ext, "tsx" | "jsx") => {
            Some(tree_sitter_typescript::LANGUAGE_TSX.into())
        }
        Language::TypeScript | Language::JavaScript => {
            Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into())
        }
        Language::Python => Some(tree_sitter_python::LANGUAGE.into()),
        Language::Go => Some(tree_sitter_go::LANGUAGE.into()),
        Language::Unknown => None,
    }
}

/// Resolves a symbol query against extracted symbols.
///
/// # Errors
///
/// Returns an error when the query is empty, the type filter is unknown,
/// no symbol matches, or multiple symbols match.
pub fn resolve_symbol<'a>(
    symbols: &'a [Symbol],
    query: &str,
    type_filter: Option<&str>,
) -> Result<&'a Symbol, SymbolLookupError> {
    let matches = matching_symbols(symbols, query, type_filter)?;
    match matches.as_slice() {
        [symbol] => Ok(*symbol),
        [] => Err(SymbolLookupError::NotFound {
            query: query.to_string(),
            type_filter: type_filter.map(str::to_string),
        }),
        many => Err(SymbolLookupError::Ambiguous {
            query: query.to_string(),
            matches: many.iter().map(|symbol| symbol.qualified_name()).collect(),
        }),
    }
}

/// Returns symbols matching a query and optional type filter.
///
/// # Errors
///
/// Returns an error when the query is empty or the type filter is unknown.
pub fn matching_symbols<'a>(
    symbols: &'a [Symbol],
    query: &str,
    type_filter: Option<&str>,
) -> Result<Vec<&'a Symbol>, SymbolLookupError> {
    let query = normalize_symbol_name(query);
    if query.is_empty() {
        return Err(SymbolLookupError::EmptyQuery);
    }
    if let Some(filter) = type_filter
        && !is_known_symbol_filter(filter)
    {
        return Err(SymbolLookupError::UnknownType(filter.to_string()));
    }

    Ok(symbols
        .iter()
        .filter(|symbol| {
            type_filter.is_none_or(|filter| symbol.kind.matches_filter(filter))
                && symbol.matches_query(&query)
        })
        .collect())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolLookupError {
    EmptyQuery,
    UnknownType(String),
    NotFound {
        query: String,
        type_filter: Option<String>,
    },
    Ambiguous {
        query: String,
        matches: Vec<String>,
    },
}

impl std::fmt::Display for SymbolLookupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyQuery => write!(f, "symbol query must not be empty"),
            Self::UnknownType(kind) => write!(f, "unknown symbol type filter: {kind}"),
            Self::NotFound { query, type_filter } => {
                if let Some(type_filter) = type_filter {
                    write!(
                        f,
                        "symbol `{query}` with type `{type_filter}` was not found"
                    )
                } else {
                    write!(f, "symbol `{query}` was not found")
                }
            }
            Self::Ambiguous { query, matches } => {
                write!(
                    f,
                    "symbol `{query}` is ambiguous; matching symbols: {}",
                    matches.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for SymbolLookupError {}

impl Symbol {
    #[must_use]
    pub fn qualified_name(&self) -> String {
        self.parent_qualified_name.as_ref().map_or_else(
            || self.name.clone(),
            |parent| format!("{parent}.{}", self.name),
        )
    }

    fn matches_query(&self, normalized_query: &str) -> bool {
        let qualified = normalize_symbol_name(&self.qualified_name());
        qualified == normalized_query
            || qualified
                .strip_suffix(normalized_query)
                .is_some_and(|prefix| prefix.ends_with('.'))
    }
}

fn visit_node(
    node: Node<'_>,
    lang: Language,
    source: &str,
    imports: &mut Vec<String>,
    symbols: &mut Vec<Symbol>,
    parents: &[String],
) {
    match lang {
        Language::Rust => rust::extract(node, source, imports, symbols, parents),
        Language::TypeScript | Language::JavaScript => {
            typescript::extract(node, source, imports, symbols, parents);
        }
        Language::Python => python::extract(node, source, imports, symbols, parents),
        Language::Go => go::extract(node, source, imports, symbols, parents),
        Language::Unknown => {}
    }

    if node.child_count() == 0 || !is_container_node(node.kind()) {
        return;
    }

    let mut child_parents = parents.to_vec();
    if let Some(parent) = parent_name_for_children(lang, node, source) {
        child_parents.push(parent);
    }
    for i in 0..node.child_count() {
        if let Some(child) = u32::try_from(i).ok().and_then(|i| node.child(i)) {
            visit_node(child, lang, source, imports, symbols, &child_parents);
        }
    }
}

pub(super) fn push_named_symbol(
    node: Node<'_>,
    source: &str,
    kind: SymbolKind,
    parent_parts: &[String],
    symbols: &mut Vec<Symbol>,
) {
    push_named_symbol_with_replacement(node, node, source, kind, parent_parts, symbols);
}

pub(super) fn push_named_symbol_with_replacement(
    node: Node<'_>,
    replacement_node: Node<'_>,
    source: &str,
    kind: SymbolKind,
    parent_parts: &[String],
    symbols: &mut Vec<Symbol>,
) {
    let bytes = source.as_bytes();
    if let Some(name) = node.child_by_field_name("name")
        && let Ok(name) = name.utf8_text(bytes)
    {
        let byte_range = node.start_byte()..node.end_byte();
        let replacement_range = extend_replacement_range(
            source,
            replacement_node.start_byte()..replacement_node.end_byte(),
        );
        symbols.push(Symbol {
            name: name.to_string(),
            kind,
            line: node.start_position().row + 1,
            line_range: line_range_for_byte_range(source, &byte_range),
            byte_range,
            parent_qualified_name: parent_qualified_name(parent_parts),
            replacement_range,
        });
    }
}

pub(super) fn push_symbol_with_name(
    name: String,
    node: Node<'_>,
    source: &str,
    kind: SymbolKind,
    parent_parts: &[String],
    symbols: &mut Vec<Symbol>,
) {
    push_symbol_with_name_and_replacement(name, node, node, source, kind, parent_parts, symbols);
}

pub(super) fn push_symbol_with_name_and_replacement(
    name: String,
    node: Node<'_>,
    replacement_node: Node<'_>,
    source: &str,
    kind: SymbolKind,
    parent_parts: &[String],
    symbols: &mut Vec<Symbol>,
) {
    let byte_range = node.start_byte()..node.end_byte();
    let replacement_range = extend_replacement_range(
        source,
        replacement_node.start_byte()..replacement_node.end_byte(),
    );
    symbols.push(Symbol {
        name,
        kind,
        line: node.start_position().row + 1,
        line_range: line_range_for_byte_range(source, &byte_range),
        byte_range,
        parent_qualified_name: parent_qualified_name(parent_parts),
        replacement_range,
    });
}

/// Only descend into container nodes (not function bodies, etc.)
fn is_container_node(kind: &str) -> bool {
    matches!(
        kind,
        "source_file"
            | "program"
            | "module"
            | "mod_item"
            | "class_declaration"
            | "class_definition"
            | "interface_declaration"
            | "declaration_list"
            | "block"
            | "statement_block"
            | "class_body"
            | "interface_body"
            | "type_declaration"
            | "impl_item" // Rust impl blocks contain methods
    )
}

fn parent_name_for_children(lang: Language, node: Node<'_>, source: &str) -> Option<String> {
    match lang {
        Language::Rust => match node.kind() {
            "mod_item" | "trait_item" => node_name(node, source),
            "impl_item" => node.child_by_field_name("type").and_then(|node| {
                node.utf8_text(source.as_bytes())
                    .ok()
                    .map(normalize_parent_text)
            }),
            _ => None,
        },
        Language::TypeScript | Language::JavaScript => match node.kind() {
            "class_declaration" | "interface_declaration" | "enum_declaration" => {
                node_name(node, source)
            }
            _ => None,
        },
        Language::Python => match node.kind() {
            "class_definition" | "function_definition" => node_name(node, source),
            _ => None,
        },
        Language::Go | Language::Unknown => None,
    }
}

fn node_name(node: Node<'_>, source: &str) -> Option<String> {
    node.child_by_field_name("name")
        .and_then(|name| name.utf8_text(source.as_bytes()).ok())
        .map(ToOwned::to_owned)
}

fn parent_qualified_name(parent_parts: &[String]) -> Option<String> {
    (!parent_parts.is_empty()).then(|| parent_parts.join("."))
}

fn normalize_parent_text(text: &str) -> String {
    text.trim()
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .trim_start_matches('*')
        .trim()
        .replace("::", ".")
}

fn normalize_symbol_name(name: &str) -> String {
    name.split_whitespace()
        .collect::<String>()
        .replace("::", ".")
}

fn is_known_symbol_filter(filter: &str) -> bool {
    [
        SymbolKind::Function,
        SymbolKind::Struct,
        SymbolKind::Class,
        SymbolKind::Interface,
        SymbolKind::Enum,
        SymbolKind::Module,
        SymbolKind::Type,
        SymbolKind::Constant,
    ]
    .iter()
    .any(|kind| kind.matches_filter(filter))
}

fn line_range_for_byte_range(source: &str, range: &Range<usize>) -> Range<usize> {
    byte_to_line(source, range.start)..byte_to_line(source, range.end.saturating_sub(1)) + 1
}

fn byte_to_line(source: &str, byte: usize) -> usize {
    source
        .as_bytes()
        .iter()
        .take(byte.min(source.len()))
        .filter(|byte| **byte == b'\n')
        .count()
        + 1
}

fn extend_replacement_range(source: &str, range: Range<usize>) -> Range<usize> {
    let mut start = line_start(source, range.start);
    let mut end = range.end;
    if source
        .as_bytes()
        .get(end..end.saturating_add(2))
        .is_some_and(|bytes| bytes == b"\r\n")
    {
        end = end.saturating_add(2);
    } else if source
        .as_bytes()
        .get(end)
        .is_some_and(|byte| *byte == b'\n')
    {
        end = end.saturating_add(1);
    }
    while start > 0 {
        let previous_end = start.saturating_sub(1);
        let previous_start = line_start(source, previous_end);
        let line = &source[previous_start..previous_end];
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            break;
        }
        if is_leading_wrapper_line(trimmed) {
            start = previous_start;
            continue;
        }
        break;
    }
    start..end
}

fn line_start(source: &str, byte: usize) -> usize {
    source[..byte.min(source.len())]
        .rfind('\n')
        .map_or(0, |index| index + 1)
}

fn is_leading_wrapper_line(trimmed_line: &str) -> bool {
    trimmed_line.starts_with("#[")
        || trimmed_line.starts_with("#!")
        || trimmed_line.starts_with("///")
        || trimmed_line.starts_with("//!")
        || trimmed_line.starts_with("//")
        || trimmed_line.starts_with("/*")
        || trimmed_line.starts_with('*')
        || trimmed_line.starts_with("*/")
        || trimmed_line.starts_with('@')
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

    #[test]
    fn rust_symbols_include_ranges_and_qualified_names() {
        let source = r"
pub struct Config;

impl Config {
    /// Load the config.
    #[inline]
    pub fn load() -> Self {
        Self
    }
}
";
        let intel = analyze_file(Path::new("test.rs"), source).unwrap();
        let symbol = resolve_symbol(&intel.symbols, "Config::load", Some("function")).unwrap();

        assert_eq!(symbol.name, "load");
        assert_eq!(symbol.qualified_name(), "Config.load");
        assert!(source[symbol.byte_range.clone()].contains("pub fn load"));
        assert!(source[symbol.replacement_range.clone()].starts_with("    /// Load"));
        assert!(symbol.line_range.start < symbol.line_range.end);
    }

    #[test]
    fn typescript_symbols_support_suffix_lookup_and_export_wrappers() {
        let source = r"
// Public API.
export function run() {
  return 1;
}

class App {
  render() {
    return null;
  }
}
";
        let intel = analyze_file(Path::new("test.ts"), source).unwrap();
        let exported = resolve_symbol(&intel.symbols, "run", Some("function")).unwrap();
        let method = resolve_symbol(&intel.symbols, "App.render", Some("method")).unwrap();

        assert!(source[exported.replacement_range.clone()].starts_with("// Public API."));
        assert_eq!(method.qualified_name(), "App.render");
    }

    #[test]
    fn tsx_symbols_include_jsx_exports_and_component_constants() {
        let source = r#"
import React from "react";

export function Header() {
  return <h1>Hello</h1>;
}

export class Shell extends React.Component {
  render() {
    return <main />;
  }
}

export const Footer = () => <footer />;
"#;
        let intel = analyze_file(Path::new("view.tsx"), source).unwrap();
        assert_eq!(intel.language, Language::TypeScript);
        assert!(intel.imports.iter().any(|i| i.contains("react")));

        let header = resolve_symbol(&intel.symbols, "Header", Some("function")).unwrap();
        let shell = resolve_symbol(&intel.symbols, "Shell", Some("class")).unwrap();
        let footer = resolve_symbol(&intel.symbols, "Footer", Some("function")).unwrap();

        assert!(source[header.replacement_range.clone()].starts_with("export function Header"));
        assert!(source[shell.replacement_range.clone()].starts_with("export class Shell"));
        assert!(source[footer.replacement_range.clone()].starts_with("export const Footer"));
    }

    #[test]
    fn jsx_symbols_include_exported_functions_and_component_constants() {
        let source = r#"
import React from "react";

export function Button() {
  return <button>Press</button>;
}

export const Inline = function Inline() {
  return <span />;
};
"#;
        let intel = analyze_file(Path::new("view.jsx"), source).unwrap();
        assert_eq!(intel.language, Language::JavaScript);
        assert!(intel.imports.iter().any(|i| i.contains("react")));

        let button = resolve_symbol(&intel.symbols, "Button", Some("function")).unwrap();
        let inline = resolve_symbol(&intel.symbols, "Inline", Some("function")).unwrap();

        assert!(source[button.replacement_range.clone()].starts_with("export function Button"));
        assert!(source[inline.replacement_range.clone()].starts_with("export const Inline"));
    }

    #[test]
    fn python_symbols_extend_to_decorators() {
        let source = r"
class Model:
    @classmethod
    def train(cls):
        return cls()
";
        let intel = analyze_file(Path::new("test.py"), source).unwrap();
        let symbol = resolve_symbol(&intel.symbols, "Model.train", Some("function")).unwrap();

        assert_eq!(symbol.qualified_name(), "Model.train");
        assert!(source[symbol.replacement_range.clone()].starts_with("    @classmethod"));
    }

    #[test]
    fn go_methods_are_receiver_qualified() {
        let source = r"
package main

type Server struct {}

func (s *Server) Start() {}
";
        let intel = analyze_file(Path::new("test.go"), source).unwrap();
        let symbol = resolve_symbol(&intel.symbols, "Server.Start", Some("function")).unwrap();

        assert_eq!(symbol.qualified_name(), "Server.Start");
        assert!(source[symbol.byte_range.clone()].contains("Start"));
    }

    #[test]
    fn symbol_matching_reports_ambiguity_and_type_filters() {
        let source = r"
pub struct Config;

pub fn Config() {}
";
        let intel = analyze_file(Path::new("test.rs"), source).unwrap();

        assert!(matches!(
            resolve_symbol(&intel.symbols, "Config", None),
            Err(SymbolLookupError::Ambiguous { .. })
        ));
        let symbol = resolve_symbol(&intel.symbols, "Config", Some("struct")).unwrap();
        assert_eq!(symbol.kind, SymbolKind::Struct);
    }
}
