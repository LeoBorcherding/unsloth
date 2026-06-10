use super::{push_named_symbol, Symbol, SymbolKind};
use tree_sitter::Node;

pub(super) fn extract(
    node: Node<'_>,
    bytes: &[u8],
    imports: &mut Vec<String>,
    symbols: &mut Vec<Symbol>,
) {
    match node.kind() {
        "import_statement" | "import_from_statement" => {
            if let Ok(text) = node.utf8_text(bytes) {
                imports.push(text.trim().to_string());
            }
        }
        "function_definition" => push_named_symbol(node, bytes, SymbolKind::Function, symbols),
        "class_definition" => push_named_symbol(node, bytes, SymbolKind::Class, symbols),
        _ => {}
    }
}
