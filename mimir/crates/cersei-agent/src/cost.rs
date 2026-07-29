use cersei_types::Usage;

pub(crate) fn usage_with_model_cost(usage: &Usage, _model: &str) -> Usage {
    usage.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn usage_cost_cases_preserve_provider_ownership() {
        struct Case {
            name: &'static str,
            model: &'static str,
            reported_cost: Option<f64>,
            expected_cost: Option<f64>,
        }

        for case in [
            Case {
                name: "usage_cost_preserves_provider_reported_cost",
                model: "claude-sonnet-4-6",
                reported_cost: Some(12.34),
                expected_cost: Some(12.34),
            },
            Case {
                name: "usage_cost_does_not_invent_unknown_model_cost",
                model: "unknown-model",
                reported_cost: None,
                expected_cost: None,
            },
        ] {
            let usage = Usage {
                input_tokens: 1_000,
                output_tokens: 2_000,
                total_tokens: 3_000,
                cost_usd: case.reported_cost,
                provider_usage: Value::Null,
                ..Default::default()
            };
            let actual = usage_with_model_cost(&usage, case.model);

            assert_eq!(actual.cost_usd, case.expected_cost, "case: {}", case.name);
            assert_eq!(
                actual, usage,
                "case: {} must preserve provider usage",
                case.name
            );
        }
    }
}
