use super::{Symbol, SymbolKind, push_named_symbol, push_named_symbol_with_replacement};
use tree_sitter::Node;

pub(super) fn extract(
    node: Node<'_>,
    source: &str,
    imports: &mut Vec<String>,
    symbols: &mut Vec<Symbol>,
    parent_parts: &[String],
) {
    match node.kind() {
        "import_statement" => {
            if let Some(source_node) = node.child_by_field_name("source")
                && let Ok(text) = source_node.utf8_text(source.as_bytes())
            {
                imports.push(text.trim_matches(|c| c == '"' || c == '\'').to_string());
            }
        }
        "function_declaration" | "method_definition" => {
            push_named_symbol(node, source, SymbolKind::Function, parent_parts, symbols);
        }
        "class_declaration" => {
            push_named_symbol(node, source, SymbolKind::Class, parent_parts, symbols);
        }
        "interface_declaration" => {
            push_named_symbol(node, source, SymbolKind::Interface, parent_parts, symbols);
        }
        "type_alias_declaration" => {
            push_named_symbol(node, source, SymbolKind::Type, parent_parts, symbols);
        }
        "enum_declaration" => {
            push_named_symbol(node, source, SymbolKind::Enum, parent_parts, symbols);
        }
        "export_statement" => {
            if let Some(declaration) = node.child_by_field_name("declaration") {
                match declaration.kind() {
                    "function_declaration" => push_named_symbol_with_replacement(
                        declaration,
                        node,
                        source,
                        SymbolKind::Function,
                        parent_parts,
                        symbols,
                    ),
                    "class_declaration" => push_named_symbol_with_replacement(
                        declaration,
                        node,
                        source,
                        SymbolKind::Class,
                        parent_parts,
                        symbols,
                    ),
                    "interface_declaration" => push_named_symbol_with_replacement(
                        declaration,
                        node,
                        source,
                        SymbolKind::Interface,
                        parent_parts,
                        symbols,
                    ),
                    "type_alias_declaration" => push_named_symbol_with_replacement(
                        declaration,
                        node,
                        source,
                        SymbolKind::Type,
                        parent_parts,
                        symbols,
                    ),
                    "enum_declaration" => push_named_symbol_with_replacement(
                        declaration,
                        node,
                        source,
                        SymbolKind::Enum,
                        parent_parts,
                        symbols,
                    ),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}
