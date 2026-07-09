use cersei_types::Usage;

pub(crate) fn usage_with_model_cost(usage: &Usage, _model: &str) -> Usage {
    usage.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn usage_cost_preserves_provider_reported_cost() {
        let usage = usage_with_model_cost(
            &Usage {
                input_tokens: 1_000_000,
                output_tokens: 2_000_000,
                total_tokens: 3_000_000,
                cost_usd: Some(12.34),
                provider_usage: Value::Null,
                ..Default::default()
            },
            "claude-sonnet-4-6",
        );

        assert_eq!(usage.cost_usd, Some(12.34));
    }

    #[test]
    fn usage_cost_does_not_invent_unknown_model_cost() {
        let usage = usage_with_model_cost(
            &Usage {
                input_tokens: 1_000,
                output_tokens: 1_000,
                total_tokens: 2_000,
                cost_usd: None,
                provider_usage: Value::Null,
                ..Default::default()
            },
            "unknown-model",
        );

        assert_eq!(usage.cost_usd, None);
    }
}
