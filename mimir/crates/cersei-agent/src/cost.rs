use cersei_provider::registry::estimate_cost;
use cersei_types::Usage;

pub(crate) fn usage_with_model_cost(usage: &Usage, model: &str) -> Usage {
    let mut usage = usage.clone();
    if usage.cost_usd.is_none() || usage.cost_usd == Some(0.0) {
        usage.cost_usd = estimate_cost(model, usage.input_tokens, usage.output_tokens)
            .map(|estimate| estimate.total_usd);
    }
    usage
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn usage_cost_uses_provider_registry_pricing() {
        let usage = usage_with_model_cost(
            &Usage {
                input_tokens: 1_000_000,
                output_tokens: 2_000_000,
                total_tokens: 3_000_000,
                cost_usd: None,
                provider_usage: Value::Null,
                ..Default::default()
            },
            "claude-sonnet-4-6",
        );

        assert_eq!(usage.cost_usd, Some(33.0));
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
