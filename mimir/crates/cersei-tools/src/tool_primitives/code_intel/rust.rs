use super::{Symbol, SymbolKind, push_named_symbol};
use tree_sitter::Node;

pub(super) fn extract(
    node: Node<'_>,
    source: &str,
    imports: &mut Vec<String>,
    symbols: &mut Vec<Symbol>,
    parent_parts: &[String],
) {
    match node.kind() {
        "use_declaration" => {
            if let Ok(text) = node.utf8_text(source.as_bytes()) {
                imports.push(text.trim().to_string());
            }
        }
        "function_item" => {
            push_named_symbol(node, source, SymbolKind::Function, parent_parts, symbols);
        }
        "struct_item" => push_named_symbol(node, source, SymbolKind::Struct, parent_parts, symbols),
        "enum_item" => push_named_symbol(node, source, SymbolKind::Enum, parent_parts, symbols),
        "mod_item" => push_named_symbol(node, source, SymbolKind::Module, parent_parts, symbols),
        "trait_item" => {
            push_named_symbol(node, source, SymbolKind::Interface, parent_parts, symbols);
        }
        "type_item" => push_named_symbol(node, source, SymbolKind::Type, parent_parts, symbols),
        "const_item" | "static_item" => {
            push_named_symbol(node, source, SymbolKind::Constant, parent_parts, symbols);
        }
        _ => {}
    }
}
