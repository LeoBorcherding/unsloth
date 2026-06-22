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
        "import_statement" | "import_from_statement" => {
            if let Ok(text) = node.utf8_text(source.as_bytes()) {
                imports.push(text.trim().to_string());
            }
        }
        "function_definition" => {
            push_named_symbol(node, source, SymbolKind::Function, parent_parts, symbols);
        }
        "class_definition" => {
            push_named_symbol(node, source, SymbolKind::Class, parent_parts, symbols);
        }
        "decorated_definition" => {
            if let Some(definition) = decorated_definition_child(node) {
                match definition.kind() {
                    "function_definition" => push_named_symbol_with_replacement(
                        definition,
                        node,
                        source,
                        SymbolKind::Function,
                        parent_parts,
                        symbols,
                    ),
                    "class_definition" => push_named_symbol_with_replacement(
                        definition,
                        node,
                        source,
                        SymbolKind::Class,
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

fn decorated_definition_child(node: Node<'_>) -> Option<Node<'_>> {
    (0..node.child_count())
        .filter_map(|index| {
            u32::try_from(index)
                .ok()
                .and_then(|index| node.child(index))
        })
        .find(|child| matches!(child.kind(), "function_definition" | "class_definition"))
}
