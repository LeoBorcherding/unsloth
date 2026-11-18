//! Tool parameter schemas limited to the JSON Schema subset ChatGPT's ChatGPT models compile.

use serde_json::Value;

/// Keywords GPT-6.2 rejects with `invalid_json_schema` ("Unimplemented keys"), probed
/// against the ChatGPT endpoint in November 2026. Earlier models accept them, but
/// one such keyword in any tool fails the whole request on newer ones.
const UNSUPPORTED_KEYWORDS: &[&str] = &[
    "uniqueItems",
    "contains",
    "minContains",
    "maxContains",
    "propertyNames",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "not",
    "if",
    "then",
    "else",
    "unevaluatedProperties",
    "unevaluatedItems",
    "$dynamicRef",
    "$dynamicAnchor",
];

/// Returns `schema` without the keywords ChatGPT rejects. They only constrain values, so
/// the model is told slightly less while tools still validate their own arguments.
/// Property names are data, not keywords, so a parameter named `not` is kept.
pub(crate) fn supported_schema(schema: &Value) -> Value {
    let mut schema = schema.clone();
    strip(&mut schema);
    schema
}

fn strip(schema: &mut Value) {
    let Value::Object(object) = schema else {
        return;
    };
    for keyword in UNSUPPORTED_KEYWORDS {
        object.remove(*keyword);
    }
    for (keyword, value) in object.iter_mut() {
        match (keyword.as_str(), value) {
            ("items" | "additionalProperties" | "additionalItems", value @ Value::Object(_)) => {
                strip(value);
            }
            ("items" | "prefixItems" | "anyOf" | "oneOf" | "allOf", Value::Array(schemas)) => {
                schemas.iter_mut().for_each(strip);
            }
            (
                "properties" | "patternProperties" | "$defs" | "definitions",
                Value::Object(schemas),
            ) => schemas.values_mut().for_each(strip),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn unsupported_keywords_are_removed_at_every_schema_position() {
        let schema = json!({
            "type": "object",
            "if": {"required": ["a"]},
            "then": {"required": ["b"]},
            "propertyNames": {"pattern": "^[a-z]+$"},
            "properties": {
                "handles": {"type": "array", "uniqueItems": true, "maxItems": 4,
                            "items": {"type": "string", "not": {"const": ""}}},
                "pair": {"type": "array", "prefixItems": [{"type": "string", "contains": {}}]},
                "choice": {"anyOf": [{"type": "string", "dependentRequired": {}}, {"type": "null"}]},
                "map": {"type": "object", "additionalProperties": {"type": "array", "uniqueItems": true}}
            },
            "$defs": {"node": {"type": "object", "unevaluatedProperties": false}}
        });

        assert_eq!(
            supported_schema(&schema),
            json!({
                "type": "object",
                "properties": {
                    "handles": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
                    "pair": {"type": "array", "prefixItems": [{"type": "string"}]},
                    "choice": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "map": {"type": "object", "additionalProperties": {"type": "array"}}
                },
                "$defs": {"node": {"type": "object"}}
            })
        );
    }

    #[test]
    fn keyword_named_properties_and_literal_values_are_kept() {
        let schema = json!({
            "type": "object",
            "properties": {
                "not": {"type": "boolean"},
                "if": {"type": "string", "default": {"uniqueItems": true}, "enum": ["contains"]}
            },
            "required": ["not", "if"]
        });

        assert_eq!(supported_schema(&schema), schema);
    }
}
