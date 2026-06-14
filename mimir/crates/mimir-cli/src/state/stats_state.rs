#[derive(Debug, Clone)]
pub struct StatsState {
    pub cumulative_input_tokens: u64,
    pub cumulative_output_tokens: u64,
    pub last_input_tokens: u64,
    pub last_output_tokens: u64,
    pub cost_usd: f64,
    pub context_token_estimate: u64,
    pub context_message_count: usize,
    pub context_window: u64,
    pub tool_result_chars: usize,
    pub tool_result_budget: usize,
    pub compression_level: String,
    pub turn_count: u32,
    pub tool_count: u32,
}

impl Default for StatsState {
    fn default() -> Self {
        Self {
            cumulative_input_tokens: 0,
            cumulative_output_tokens: 0,
            last_input_tokens: 0,
            last_output_tokens: 0,
            cost_usd: 0.0,
            context_token_estimate: 0,
            context_message_count: 0,
            context_window: 0,
            tool_result_chars: 0,
            tool_result_budget: 0,
            compression_level: "off".to_string(),
            turn_count: 0,
            tool_count: 0,
        }
    }
}
