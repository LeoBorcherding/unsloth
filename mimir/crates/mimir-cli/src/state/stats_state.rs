use cersei_agent::events::{ContextCompactionOutcome, ContextSnapshot};
use cersei_types::Usage;

#[derive(Debug, Clone)]
pub struct StatsState {
    pub cumulative_input_tokens: u64,
    pub cumulative_output_tokens: u64,
    pub cumulative_reasoning_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_prompt_tokens: u64,
    pub last_cache_read_tokens: u64,
    pub last_cache_write_tokens: u64,
    pub last_cache_prompt_tokens: u64,
    pub cost_usd: f64,
    pub context_token_estimate: u64,
    pub context_input_token_estimate: u64,
    pub context_output_token_estimate: u64,
    pub context_message_count: usize,
    pub context_window: u64,
    pub tool_result_chars: usize,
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

    pub fn record_turn_usage(&mut self, usage: &Usage) {
        self.last_cache_read_tokens = usage.cache_read_tokens();
        self.last_cache_write_tokens = usage.cache_write_tokens();
        self.last_cache_prompt_tokens = usage.cache_prompt_tokens();
    }

    pub fn update_context_snapshot(&mut self, snapshot: &ContextSnapshot) {
        self.context_token_estimate = snapshot.token_estimate;
        self.context_input_token_estimate = snapshot.input_token_estimate;
        self.context_output_token_estimate = snapshot.output_token_estimate;
        self.context_message_count = snapshot.message_count;
        self.context_window = snapshot.context_window;
        self.tool_result_chars = snapshot.tool_result_chars;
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

    pub const fn last_cache_hit_rate_tenths(&self) -> Option<u64> {
        cache_hit_rate_tenths(self.last_cache_read_tokens, self.last_cache_prompt_tokens)
    }
}

impl Default for StatsState {
    fn default() -> Self {
        Self {
            cumulative_input_tokens: 0,
            cumulative_output_tokens: 0,
            cumulative_reasoning_tokens: 0,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            cache_prompt_tokens: 0,
            last_cache_read_tokens: 0,
            last_cache_write_tokens: 0,
            last_cache_prompt_tokens: 0,
            cost_usd: 0.0,
            context_token_estimate: 0,
            context_input_token_estimate: 0,
            context_output_token_estimate: 0,
            context_message_count: 0,
            context_window: 0,
            tool_result_chars: 0,
            turn_count: 0,
            tool_count: 0,
        }
    }
}

const fn cache_hit_rate_tenths(read_tokens: u64, prompt_tokens: u64) -> Option<u64> {
    if read_tokens == 0 || prompt_tokens == 0 {
        return None;
    }
    Some(
        read_tokens
            .saturating_mul(1_000)
            .saturating_add(prompt_tokens / 2)
            / prompt_tokens,
    )
}

fn bounded_count(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_agent::{ContextCompactionStatus, ContextCompactionStrategy, ContextTokenBreakdown};

    #[test]
    fn replace_transcript_counts_saturates_at_u32_max() {
        let mut stats = StatsState::default();

        stats.replace_transcript_counts(usize::MAX, usize::MAX);

        assert_eq!(stats.turn_count, u32::MAX);
        assert_eq!(stats.tool_count, u32::MAX);
    }

    #[test]
    fn records_latest_turn_cache_hit_separately_from_cumulative_usage() {
        let mut stats = StatsState::default();
        stats.update_cumulative_usage(CumulativeUsage {
            input_tokens: 427_300,
            output_tokens: 3_200,
            reasoning_tokens: 0,
            cache_read_tokens: 113_700,
            cache_write_tokens: 0,
            cache_prompt_tokens: 541_000,
            cost_usd: 0.0,
        });

        stats.record_turn_usage(&Usage {
            provider_usage: serde_json::json!({
                "cache_read_tokens": 95,
                "cache_prompt_tokens": 100,
            }),
            ..Default::default()
        });

        assert_eq!(stats.cache_read_tokens, 113_700);
        assert_eq!(stats.cache_prompt_tokens, 541_000);
        assert_eq!(stats.last_cache_hit_rate_tenths(), Some(950));
    }

    #[test]
    fn compaction_outcome_preserves_footer_usage_totals() {
        let mut stats = StatsState::default();
        stats.update_cumulative_usage(CumulativeUsage {
            input_tokens: 423_300,
            output_tokens: 7_800,
            reasoning_tokens: 0,
            cache_read_tokens: 438_800,
            cache_write_tokens: 2_000,
            cache_prompt_tokens: 489_000,
            cost_usd: 1.25,
        });
        stats.record_turn_usage(&Usage {
            provider_usage: serde_json::json!({
                "cache_read_tokens": 89,
                "cache_write_tokens": 2,
                "cache_prompt_tokens": 99,
            }),
            ..Default::default()
        });

        stats.update_context_compaction_outcome(&ContextCompactionOutcome {
            turn: 3,
            tokens_before: 141_846,
            tokens_after: 35_169,
            input_token_estimate: 30_000,
            output_token_estimate: 5_169,
            messages_before: 40,
            messages_after: 8,
            context_window: 272_000,
            kept_message_count: 3,
            kept_token_estimate: 10_000,
            status: ContextCompactionStatus::Succeeded,
            reason: None,
            strategy: Some(ContextCompactionStrategy::LlmSummary),
            compact_start: 1,
            first_kept_entry_id: None,
            summary_only: false,
            previous_summary: false,
            session_state: false,
            before_breakdown: ContextTokenBreakdown::default(),
            after_breakdown: ContextTokenBreakdown::default(),
            summary: "summary".to_string(),
        });

        assert_eq!(stats.cumulative_input_tokens, 423_300);
        assert_eq!(stats.cumulative_output_tokens, 7_800);
        assert_eq!(stats.cache_read_tokens, 438_800);
        assert_eq!(stats.cache_write_tokens, 2_000);
        assert_eq!(stats.cache_prompt_tokens, 489_000);
        assert_eq!(stats.last_cache_hit_rate_tenths(), Some(899));
        assert_eq!(stats.context_token_estimate, 35_169);
        assert_eq!(stats.context_message_count, 8);
    }
}
