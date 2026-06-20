use super::super::{
    CheckCodeImpactTool, FindCallersTool, FindCodeContextTool, FindCodeTool, ReadCodeContextTool,
    OpenSymbolTool, SearchTextTool, TraceSymbolTool,
};
use crate::{PermissionLevel, Tool, ToolUseScope, tool_names};
use serde_json::json;

#[test]
fn curated_tools_use_distinct_names_and_read_only_permissions() {
    let tools: Vec<Box<dyn Tool>> = vec![
        Box::new(FindCodeContextTool),
        Box::new(ReadCodeContextTool),
        Box::new(CheckCodeImpactTool),
        Box::new(FindCodeTool),
        Box::new(FindCallersTool),
        Box::new(TraceSymbolTool),
        Box::new(OpenSymbolTool),
        Box::new(SearchTextTool),
    ];

    assert_eq!(tools[0].name(), tool_names::GRAPH_FIND_CODE_CONTEXT);
    assert_eq!(tools[1].name(), tool_names::GRAPH_OPEN_CODE_CONTEXT);
    assert_eq!(tools[2].name(), tool_names::GRAPH_CHECK_CODE_IMPACT);
    assert_eq!(tools[3].name(), tool_names::GRAPH_FIND_CODE);
    assert_eq!(tools[4].name(), tool_names::GRAPH_FIND_CALLERS);
    assert_eq!(tools[5].name(), tool_names::GRAPH_TRACE_SYMBOL);
    assert_eq!(tools[6].name(), tool_names::GRAPH_OPEN_SYMBOL);
    assert_eq!(tools[7].name(), tool_names::GRAPH_SEARCH_TEXT);
    assert!(
        tools
            .iter()
            .all(|tool| tool.permission_level() == PermissionLevel::ReadOnly)
    );
    assert_eq!(tools[0].use_scope(), ToolUseScope::PlanOnly);
    assert_eq!(tools[1].use_scope(), ToolUseScope::PlanOnly);
    assert_eq!(tools[2].use_scope(), ToolUseScope::PlanOnly);
    assert_eq!(tools[3].use_scope(), ToolUseScope::GraphModeOnly);
}

#[test]
fn tool_schemas_express_mode_contract_constraints() {
    let find_context_schema = FindCodeContextTool.input_schema();
    assert_eq!(
        find_context_schema["required"],
        json!(["query", "why_needed"])
    );
    assert!(
        find_context_schema["properties"]["why_needed"]["description"]
            .as_str()
            .expect("why_needed description should be present")
            .contains("delivery step")
    );
    assert_eq!(
        find_context_schema["properties"]["intent"]["enum"],
        json!(["implementation", "test", "route_flow", "literal"])
    );
    assert_eq!(
        find_context_schema["properties"]["max_candidates"]["maximum"],
        8
    );

    let open_context_schema = ReadCodeContextTool.input_schema();
    assert_eq!(
        open_context_schema["required"],
        json!(["targets", "why_needed"])
    );
    assert!(
        open_context_schema["properties"]["why_needed"]["description"]
            .as_str()
            .expect("why_needed description should be present")
            .contains("delivery step")
    );
    assert_eq!(
        open_context_schema["properties"]["max_targets"]["maximum"],
        6
    );
    assert!(
        ReadCodeContextTool
            .contract()
            .usage
            .contains("Do not open generated .mimir plan/session handles")
    );

    let impact_schema = CheckCodeImpactTool.input_schema();
    assert_eq!(
        impact_schema["required"],
        json!(["targets", "why_needed", "checks"])
    );
    assert_eq!(impact_schema["properties"]["max_targets"]["maximum"], 4);
    assert!(
        CheckCodeImpactTool
            .contract()
            .usage
            .contains("only when the plan will modify or directly affect")
    );

    let graph_schema = FindCodeTool.input_schema();
    let graph_one_of = graph_schema["oneOf"]
        .as_array()
        .expect("graph search schema should expose alternatives");
    assert_eq!(graph_one_of.len(), 4);
    assert!(
        graph_one_of
            .iter()
            .any(|item| item["required"] == json!(["query"]))
    );
    assert!(
        graph_one_of
            .iter()
            .any(|item| item["required"] == json!(["semantic_query"]))
    );
    assert!(graph_schema.get("anyOf").is_none());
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
    assert!(
        text_schema["properties"]["pattern"]["description"]
            .as_str()
            .expect("pattern description should be present")
            .contains("Literal text by default")
    );
    assert_eq!(
        text_schema["properties"]["mode"]["enum"],
        json!(["compact", "files"])
    );
    assert!(
        text_schema["properties"]["mode"]["description"]
            .as_str()
            .expect("mode description should be present")
            .contains("open_symbol")
    );

    let trace_description = TraceSymbolTool.description();
    assert!(trace_description.contains("find_callers for inbound callers"));
    assert!(trace_description.contains("exact qualified_name"));
    assert!(trace_description.contains("recovery name_pattern"));

    let callers_schema = FindCallersTool.input_schema();
    assert_eq!(callers_schema["required"], json!(["function_name"]));
    assert_eq!(callers_schema["properties"]["depth"]["default"], 2);
    assert_eq!(callers_schema["properties"]["risk_labels"]["default"], true);
}

#[test]
fn trace_symbol_examples_do_not_compete_with_find_callers() {
    let trace_contract = TraceSymbolTool.contract();
    let find_callers_contract = FindCallersTool.contract();

    assert!(
        find_callers_contract
            .examples
            .iter()
            .any(|example| example.contains("\"function_name\""))
    );
    assert!(
        trace_contract
            .examples
            .iter()
            .all(|example| !example.contains("\"direction\":\"inbound\""))
    );
    assert!(
        trace_contract
            .examples
            .iter()
            .any(|example| example.contains("\"direction\":\"outbound\""))
    );
    assert!(
        trace_contract
            .examples
            .iter()
            .any(|example| example.contains("\"mode\":\"data_flow\""))
    );
    assert!(
        trace_contract
            .examples
            .iter()
            .any(|example| example.contains("\"mode\":\"cross_service\""))
    );
}
