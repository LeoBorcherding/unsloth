use super::{push_named_symbol, Symbol, SymbolKind};
use tree_sitter::Node;

pub(super) fn extract(
    node: Node<'_>,
    bytes: &[u8],
    imports: &mut Vec<String>,
    symbols: &mut Vec<Symbol>,
) {
    match node.kind() {
        "import_declaration" => {
            if let Ok(text) = node.utf8_text(bytes) {
                imports.push(text.trim().to_string());
            }
        }
        "function_declaration" | "method_declaration" => {
            push_named_symbol(node, bytes, SymbolKind::Function, symbols);
        }
        "type_spec" => {
            if let Some(name) = node.child_by_field_name("name") {
                if let Ok(name) = name.utf8_text(bytes) {
                    symbols.push(Symbol {
                        name: name.to_string(),
                        kind: go_type_symbol_kind(node),
                        line: node.start_position().row + 1,
                    });
                }
            }
        }
        _ => {}
    }
}

fn go_type_symbol_kind(node: Node<'_>) -> SymbolKind {
    if node
        .child_by_field_name("type")
        .is_some_and(|node| node.kind() == "struct_type")
    {
        SymbolKind::Struct
    } else if node
        .child_by_field_name("type")
        .is_some_and(|node| node.kind() == "interface_type")
    {
        SymbolKind::Interface
    } else {
        SymbolKind::Type
    }
}
