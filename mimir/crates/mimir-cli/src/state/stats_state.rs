use cersei_agent::events::{ContextCompactionOutcome, ContextSnapshot};
use cersei_types::Usage;

#[derive(Debug, Clone)]
pub struct StatsState {
    pub cumulative_input_tokens: u64,
    pub cumulative_output_tokens: u64,
    pub cumulative_reasoning_tokens: u64,
    pub last_input_tokens: u64,
    pub last_output_tokens: u64,
    pub last_tokens_per_second: Option<u64>,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_prompt_tokens: u64,
    pub cost_usd: f64,
    pub context_token_estimate: u64,
    pub context_input_token_estimate: u64,
    pub context_output_token_estimate: u64,
    pub context_message_count: usize,
    pub context_window: u64,
    pub tool_result_chars: usize,
    pub tool_result_budget: usize,
    pub compression_level: String,
    pub turn_count: u32,
    pub tool_count: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CumulativeUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_prompt_tokens: u64,
    pub cost_usd: f64,
}

impl StatsState {
    pub const fn record_tool(&mut self) {
        self.tool_count = self.tool_count.saturating_add(1);
    }

    pub const fn record_assistant_turn(&mut self) {
        self.turn_count = self.turn_count.saturating_add(1);
    }

    pub const fn update_cumulative_usage(&mut self, usage: CumulativeUsage) {
        self.cumulative_input_tokens = usage.input_tokens;
        self.cumulative_output_tokens = usage.output_tokens;
        self.cumulative_reasoning_tokens = usage.reasoning_tokens;
        self.cache_read_tokens = usage.cache_read_tokens;
        self.cache_write_tokens = usage.cache_write_tokens;
        self.cache_prompt_tokens = usage.cache_prompt_tokens;
        self.cost_usd = usage.cost_usd;
    }

    pub fn update_cumulative_usage_from_usage(&mut self, usage: &Usage) {
        self.update_cumulative_usage(CumulativeUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cache_read_tokens: usage.cache_read_tokens(),
            cache_write_tokens: usage.cache_write_tokens(),
            cache_prompt_tokens: usage.cache_prompt_tokens(),
            cost_usd: usage.cost_usd.unwrap_or(0.0),
        });
    }

    pub const fn update_last_turn_usage(&mut self, input_tokens: u64, output_tokens: u64) {
        self.last_input_tokens = input_tokens;
        self.last_output_tokens = output_tokens;
    }

    pub const fn update_last_tokens_per_second(&mut self, tokens_per_second: Option<u64>) {
        self.last_tokens_per_second = tokens_per_second;
    }

    pub fn update_context_snapshot(&mut self, snapshot: &ContextSnapshot) {
        self.context_token_estimate = snapshot.token_estimate;
        self.context_input_token_estimate = snapshot.input_token_estimate;
        self.context_output_token_estimate = snapshot.output_token_estimate;
        self.context_message_count = snapshot.message_count;
        self.context_window = snapshot.context_window;
        self.tool_result_chars = snapshot.tool_result_chars;
        self.tool_result_budget = snapshot.tool_result_budget;
        self.compression_level
            .clone_from(&snapshot.compression_level);
    }

    pub const fn update_context_compaction_outcome(&mut self, outcome: &ContextCompactionOutcome) {
        self.context_token_estimate = outcome.tokens_after;
        self.context_input_token_estimate = outcome.input_token_estimate;
        self.context_output_token_estimate = outcome.output_token_estimate;
        self.context_message_count = outcome.messages_after;
        self.context_window = outcome.context_window;
    }

    pub fn replace_transcript_counts(&mut self, assistant_turn_count: usize, tool_count: usize) {
        self.turn_count = bounded_count(assistant_turn_count);
        self.tool_count = bounded_count(tool_count);
    }

    pub const fn cache_hit_rate_percent_rounded(&self) -> Option<u64> {
        if self.cache_read_tokens == 0 || self.cache_prompt_tokens == 0 {
            return None;
        }
        Some(
            self.cache_read_tokens
                .saturating_mul(100)
                .saturating_add(self.cache_prompt_tokens / 2)
                / self.cache_prompt_tokens,
        )
    }
}

impl Default for StatsState {
    fn default() -> Self {
        Self {
            cumulative_input_tokens: 0,
            cumulative_output_tokens: 0,
            cumulative_reasoning_tokens: 0,
            last_input_tokens: 0,
            last_output_tokens: 0,
            last_tokens_per_second: None,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            cache_prompt_tokens: 0,
            cost_usd: 0.0,
            context_token_estimate: 0,
            context_input_token_estimate: 0,
            context_output_token_estimate: 0,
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

fn bounded_count(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace_transcript_counts_saturates_at_u32_max() {
        let mut stats = StatsState::default();

        stats.replace_transcript_counts(usize::MAX, usize::MAX);

        assert_eq!(stats.turn_count, u32::MAX);
        assert_eq!(stats.tool_count, u32::MAX);
    }
}
