use super::{Symbol, SymbolKind, push_named_symbol};
use tree_sitter::Node;

pub(super) fn extract<'tree>(
    node: Node<'tree>,
    bytes: &[u8],
    imports: &mut Vec<String>,
    symbols: &mut Vec<Symbol>,
    stack: &mut Vec<Node<'tree>>,
) {
    match node.kind() {
        "import_statement" => {
            if let Some(source_node) = node.child_by_field_name("source") {
                if let Ok(text) = source_node.utf8_text(bytes) {
                    imports.push(text.trim_matches(|c| c == '"' || c == '\'').to_string());
                }
            }
        }
        "function_declaration" => push_named_symbol(node, bytes, SymbolKind::Function, symbols),
        "class_declaration" => push_named_symbol(node, bytes, SymbolKind::Class, symbols),
        "interface_declaration" => push_named_symbol(node, bytes, SymbolKind::Interface, symbols),
        "type_alias_declaration" => push_named_symbol(node, bytes, SymbolKind::Type, symbols),
        "enum_declaration" => push_named_symbol(node, bytes, SymbolKind::Enum, symbols),
        "export_statement" => {
            if let Some(declaration) = node.child_by_field_name("declaration") {
                stack.push(declaration);
            }
        }
        _ => {}
    }
}
