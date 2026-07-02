use cersei_types::{CerseiError, Result};

use super::{
    types::{ConsolidationExtraction, ExtractedFact, ExtractedLesson},
    util::strip_json_fence,
    validation::{normalize_lesson, validate_confidence, validate_fact_value, validate_key},
};

/// Parses a strict consolidation extraction document.
///
/// # Errors
///
/// Returns an error when the output contains no JSON object or invalid JSON.
pub fn parse_consolidation_extraction(output: &str) -> Result<ConsolidationExtraction> {
    let Some(body) = json_object_slice(output) else {
        return Err(CerseiError::Config(
            "consolidation extractor returned no JSON object".to_string(),
        ));
    };
    let value = serde_json::from_str::<serde_json::Value>(body).map_err(|_| {
        CerseiError::Config("consolidation extractor returned invalid JSON".to_string())
    })?;
    let mut extraction = ConsolidationExtraction::default();
    if let Some(facts) = value.get("facts").and_then(serde_json::Value::as_array) {
        extraction.facts.extend(
            facts
                .iter()
                .filter_map(|fact| serde_json::from_value::<ExtractedFact>(fact.clone()).ok())
                .filter(|fact| {
                    validate_key(&fact.key).is_ok()
                        && validate_fact_value(&fact.value).is_ok()
                        && validate_confidence(fact.confidence).is_ok()
                }),
        );
    }
    if let Some(lessons) = value.get("lessons").and_then(serde_json::Value::as_array) {
        extraction.lessons.extend(
            lessons
                .iter()
                .filter_map(|lesson| serde_json::from_value::<ExtractedLesson>(lesson.clone()).ok())
                .filter_map(|lesson| normalize_lesson(lesson).ok()),
        );
    }
    Ok(extraction)
}

fn json_object_slice(output: &str) -> Option<&str> {
    let body = strip_json_fence(output.trim());
    if body.starts_with('{') && body.ends_with('}') {
        return Some(body);
    }
    let start = body.find('{')?;
    let mut depth = 0usize;
    for (offset, byte) in body[start..].bytes().enumerate() {
        match byte {
            b'{' => depth = depth.saturating_add(1),
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&body[start..=start + offset]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Returns the prompt used by a consolidator LLM.
#[must_use]
pub fn consolidation_system_prompt() -> &'static str {
    "You extract durable Mimir memories. Return strict JSON with keys facts and lessons. \
     Keep only reusable user preferences, tool habits, project patterns, and corrections. \
     Do not include secrets, raw code, file contents, one-off activity summaries, or facts \
     derivable from the current repository. Empty arrays are valid success."
}
