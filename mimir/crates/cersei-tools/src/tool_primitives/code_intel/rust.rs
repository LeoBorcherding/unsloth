use super::{push_named_symbol, Symbol, SymbolKind};
use tree_sitter::Node;

pub(super) fn extract(
    node: Node<'_>,
    bytes: &[u8],
    imports: &mut Vec<String>,
    symbols: &mut Vec<Symbol>,
) {
    match node.kind() {
        "use_declaration" => {
            if let Ok(text) = node.utf8_text(bytes) {
                imports.push(text.trim().to_string());
            }
        }
        "function_item" => push_named_symbol(node, bytes, SymbolKind::Function, symbols),
        "struct_item" => push_named_symbol(node, bytes, SymbolKind::Struct, symbols),
        "enum_item" => push_named_symbol(node, bytes, SymbolKind::Enum, symbols),
        "mod_item" => push_named_symbol(node, bytes, SymbolKind::Module, symbols),
        "trait_item" => push_named_symbol(node, bytes, SymbolKind::Interface, symbols),
        "type_item" => push_named_symbol(node, bytes, SymbolKind::Type, symbols),
        _ => {}
    }
}
