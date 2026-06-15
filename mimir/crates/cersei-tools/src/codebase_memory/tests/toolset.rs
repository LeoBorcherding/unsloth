use super::super::{FindCodeTool, OpenSymbolTool, SearchTextTool, TraceSymbolTool};
use crate::{PermissionLevel, Tool, tool_names};
use serde_json::json;

#[test]
fn curated_tools_use_distinct_names_and_read_only_permissions() {
    let tools: Vec<Box<dyn Tool>> = vec![
        Box::new(FindCodeTool),
        Box::new(TraceSymbolTool),
        Box::new(OpenSymbolTool),
        Box::new(SearchTextTool),
    ];

    assert_eq!(tools[0].name(), tool_names::CODEBASE_FIND_CODE);
    assert_eq!(tools[1].name(), tool_names::CODEBASE_TRACE_SYMBOL);
    assert_eq!(tools[2].name(), tool_names::CODEBASE_OPEN_SYMBOL);
    assert_eq!(tools[3].name(), tool_names::CODEBASE_SEARCH_TEXT);
    assert!(
        tools
            .iter()
            .all(|tool| tool.permission_level() == PermissionLevel::ReadOnly)
    );
}

#[test]
fn tool_schemas_express_mode_contract_constraints() {
    let graph_schema = FindCodeTool.input_schema();
    let graph_any_of = graph_schema["anyOf"]
        .as_array()
        .expect("graph search schema should expose alternatives");
    assert_eq!(graph_any_of.len(), 4);
    assert!(
        graph_any_of
            .iter()
            .any(|item| item["required"] == json!(["query"]))
    );
    assert!(
        graph_any_of
            .iter()
            .any(|item| item["required"] == json!(["semantic_query"]))
    );
    assert_eq!(graph_schema["properties"]["query"]["minLength"], 1);
    assert_eq!(graph_schema["properties"]["semantic_query"]["minItems"], 1);
    assert_eq!(
        graph_schema["properties"]["semantic_query"]["items"]["minLength"],
        1
    );

    let text_schema = SearchTextTool.input_schema();
    assert_eq!(text_schema["required"], json!(["pattern"]));
    assert!(text_schema.get("not").is_none());
    assert_eq!(text_schema["properties"]["pattern"]["minLength"], 1);

    let trace_description = TraceSymbolTool.description();
    assert!(trace_description.contains("exact qualified_name"));
    assert!(trace_description.contains("recovery name_pattern"));
}
