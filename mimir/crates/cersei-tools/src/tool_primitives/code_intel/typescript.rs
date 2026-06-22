use super::{
    Symbol, SymbolKind, push_named_symbol, push_named_symbol_with_replacement,
    push_symbol_with_name_and_replacement,
};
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
        "lexical_declaration" | "variable_declaration" => {
            push_jsx_component_symbol(node, node, source, parent_parts, symbols);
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
                    "lexical_declaration" | "variable_declaration" => {
                        push_jsx_component_symbol(declaration, node, source, parent_parts, symbols);
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn push_jsx_component_symbol(
    declaration: Node<'_>,
    replacement_node: Node<'_>,
    source: &str,
    parent_parts: &[String],
    symbols: &mut Vec<Symbol>,
) {
    let Some(declarator) = single_variable_declarator(declaration) else {
        return;
    };
    let Some(value) = declarator.child_by_field_name("value") else {
        return;
    };
    if !matches!(value.kind(), "arrow_function" | "function_expression") || !contains_jsx(value) {
        return;
    }
    let Some(name) = declarator.child_by_field_name("name") else {
        return;
    };
    if name.kind() != "identifier" {
        return;
    }
    let Ok(name) = name.utf8_text(source.as_bytes()) else {
        return;
    };
    push_symbol_with_name_and_replacement(
        name.to_string(),
        declaration,
        replacement_node,
        source,
        SymbolKind::Function,
        parent_parts,
        symbols,
    );
}

fn single_variable_declarator(declaration: Node<'_>) -> Option<Node<'_>> {
    let mut declarator = None;
    for index in 0..declaration.child_count() {
        let child = u32::try_from(index)
            .ok()
            .and_then(|index| declaration.child(index))?;
        if child.kind() != "variable_declarator" {
            continue;
        }
        if declarator.is_some() {
            return None;
        }
        declarator = Some(child);
    }
    declarator
}

fn contains_jsx(node: Node<'_>) -> bool {
    if matches!(node.kind(), "jsx_element" | "jsx_self_closing_element") {
        return true;
    }
    for index in 0..node.child_count() {
        if let Some(child) = u32::try_from(index)
            .ok()
            .and_then(|index| node.child(index))
            && contains_jsx(child)
        {
            return true;
        }
    }
    false
}
