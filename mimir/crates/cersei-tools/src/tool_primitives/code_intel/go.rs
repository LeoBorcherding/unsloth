use super::{Symbol, SymbolKind, push_named_symbol, push_symbol_with_name};
use tree_sitter::Node;

pub(super) fn extract(
    node: Node<'_>,
    source: &str,
    imports: &mut Vec<String>,
    symbols: &mut Vec<Symbol>,
    parent_parts: &[String],
) {
    match node.kind() {
        "import_declaration" => {
            if let Ok(text) = node.utf8_text(source.as_bytes()) {
                imports.push(text.trim().to_string());
            }
        }
        "function_declaration" => {
            push_named_symbol(node, source, SymbolKind::Function, parent_parts, symbols);
        }
        "method_declaration" => {
            let method_parent = receiver_parent(node, source)
                .map(|parent| vec![parent])
                .unwrap_or_else(|| parent_parts.to_vec());
            push_named_symbol(node, source, SymbolKind::Function, &method_parent, symbols);
        }
        "type_spec" => {
            if let Some(name) = node.child_by_field_name("name")
                && let Ok(name) = name.utf8_text(source.as_bytes())
            {
                push_symbol_with_name(
                    name.to_string(),
                    node,
                    source,
                    go_type_symbol_kind(node),
                    parent_parts,
                    symbols,
                );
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

fn receiver_parent(node: Node<'_>, source: &str) -> Option<String> {
    let receiver = node.child_by_field_name("receiver")?;
    let text = receiver.utf8_text(source.as_bytes()).ok()?;
    let receiver_type = text
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split_whitespace()
        .last()?
        .trim_start_matches('*')
        .trim()
        .to_string();
    (!receiver_type.is_empty()).then_some(receiver_type)
}
