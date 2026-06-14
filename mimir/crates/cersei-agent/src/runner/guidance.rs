use crate::{PlanRunIntent, plan_mode::PlanModeNudge};

const COMPLETION_VERIFY_NUDGE: &str = "[system] Before finishing, verify your solution is correct:\n\
                             1. Check that all expected output files exist and have correct content\n\
                             2. Run your solution to confirm it produces the right output\n\
                             3. Re-read the original instruction: did you satisfy EVERY requirement?";
const BENCHMARK_TEST_NUDGE: &str = "[system] The task instruction mentions a verification command. \
                                         Run it now to check your solution. Look at the instruction again \
                                         for the exact command.";
const DOOM_LOOP_NUDGE: &str = "[system] Recent tool calls repeated a failing pattern. Pause and use the error evidence to choose a different approach, different arguments, or a different tool. If no different path is available, ask for input instead of repeating the same call pattern.";
const MAX_TOKENS_CONTINUATION_NUDGE: &str = "Continue from exactly where you stopped.";

#[derive(Debug, Default)]
pub(super) struct GuidanceQueue {
    pending: Vec<String>,
}

impl GuidanceQueue {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn push_completion_verify(&mut self) {
        self.push(COMPLETION_VERIFY_NUDGE);
    }

    pub(super) fn push_benchmark_test(&mut self) {
        self.push(BENCHMARK_TEST_NUDGE);
    }

    pub(super) fn push_benchmark_failed(&mut self, attempt: u32, max_attempts: u32, output: &str) {
        self.pending.push(format!(
            "[system] Verification FAILED (attempt {attempt}/{max_attempts}).\n\n\
             Output:\n```\n{output}\n```\n\n\
             Try a different approach informed by this output. Do not repeat the same patch pattern."
        ));
    }

    pub(super) fn push_doom_loop(&mut self) {
        self.push(DOOM_LOOP_NUDGE);
    }

    pub(super) fn push_max_tokens_continuation(&mut self) {
        self.push(MAX_TOKENS_CONTINUATION_NUDGE);
    }

    pub(super) fn push_plan_nudge(&mut self, nudge: PlanModeNudge) {
        self.push(nudge.system_message());
    }

    pub(super) fn push_plan_intent(&mut self, intent: &PlanRunIntent) {
        self.push_request_local(intent.system_guidance());
    }

    pub(super) fn push_request_local(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.trim().is_empty() {
            self.pending.push(text);
        }
    }

    pub(super) fn drain_into_system(&mut self, system: Option<String>) -> Option<String> {
        if self.pending.is_empty() {
            return system;
        }

        let guidance = std::mem::take(&mut self.pending).join("\n\n");
        Some(match system {
            Some(system) if !system.is_empty() => format!("{system}\n\n{guidance}"),
            Some(_) | None => guidance,
        })
    }

    fn push(&mut self, text: &str) {
        self.pending.push(text.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drains_guidance_into_system_text() {
        let mut queue = GuidanceQueue::new();
        queue.push_request_local("explicit guidance");

        let system = queue
            .drain_into_system(Some("base".to_string()))
            .expect("guidance should create system text");

        assert!(system.starts_with("base\n\n"));
        assert!(system.contains("explicit guidance"));
        assert_eq!(queue.drain_into_system(None), None);
    }
}
