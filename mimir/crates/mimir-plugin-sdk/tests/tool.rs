use mimir_plugin_sdk::{json, tool};
use serde_json::json;

#[test]
fn text_result_has_the_plain_output_defaults() {
    let result = tool::text("Hello");
    assert_eq!(result.content, "Hello");
    assert!(!result.is_error);
    assert!(result.model_content.is_none());
    assert!(result.metadata.is_none());
    assert!(result.presentation.is_none());
    assert!(result.display_content.is_empty());
    assert!(result.model_guidance.is_none());
    assert_eq!(
        json::decode(result.output_profile).unwrap(),
        json!({"profile": "generic"})
    );
    assert_eq!(
        serde_json::to_value(result.retry_policy).unwrap(),
        json!("retryable")
    );
}
