// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

/// Input for one agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunInput {
    visible_text: String,
    plan_intent: Option<PlanRunIntent>,
}

/// Context for an accepted plan implementation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceptedPlanContext {
    /// Implement the accepted plan in the current conversation.
    CurrentSession,
    /// Implement the accepted plan after the caller has reset conversation context.
    FreshSession,
}

/// Plan-specific intent attached to one agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanRunIntent {
    /// Revise the current saved plan using the visible user feedback.
    Refine { current_plan_markdown: String },
    /// Implement the accepted plan.
    Implement {
        plan_markdown: String,
        context: AcceptedPlanContext,
    },
}

const IMPLEMENT_ACCEPTED_PLAN_USER_TURN: &str = "Implement the suggested plan";
const CURRENT_SESSION_ACCEPTED_PLAN_PREFIX: &str =
    "[system] The user accepted the saved plan. Implement it now.";
const FRESH_SESSION_ACCEPTED_PLAN_PREFIX: &str = concat!(
    "A previous agent produced the plan below to accomplish the user's task. ",
    "Implement the plan in a fresh context. Treat the plan as the source of ",
    "user intent, re-read files as needed, and carry the work through ",
    "implementation and verification."
);
const PLAN_REFINEMENT_PREFIX: &str = concat!(
    "[system] The visible user turn is feedback on the current saved plan. ",
    "Revise the plan in place: preserve valid decisions, apply the feedback, ",
    "and call SubmitPlan with one complete replacement plan."
);

impl RunInput {
    /// Creates run input from user-visible text.
    #[must_use]
    pub fn new(visible_text: impl Into<String>) -> Self {
        Self {
            visible_text: visible_text.into(),
            plan_intent: None,
        }
    }

    /// Adds a typed plan intent to this run.
    #[must_use]
    pub fn with_plan_intent(mut self, intent: PlanRunIntent) -> Self {
        self.plan_intent = Some(intent);
        self
    }

    /// Creates run input for implementing an accepted plan.
    #[must_use]
    pub fn accepted_plan(plan_markdown: impl Into<String>, context: AcceptedPlanContext) -> Self {
        Self::new(IMPLEMENT_ACCEPTED_PLAN_USER_TURN)
            .with_plan_intent(PlanRunIntent::accepted(plan_markdown, context))
    }

    /// Creates run input for refining the current saved plan from user-visible feedback.
    #[must_use]
    pub fn plan_refinement(
        visible_text: impl Into<String>,
        current_plan_markdown: impl Into<String>,
    ) -> Self {
        Self::new(visible_text).with_plan_intent(PlanRunIntent::refinement(current_plan_markdown))
    }

    /// Returns the user-visible text persisted as the user turn.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns the plan intent attached to this run.
    #[must_use]
    pub fn plan_intent(&self) -> Option<&PlanRunIntent> {
        self.plan_intent.as_ref()
    }
}

impl PlanRunIntent {
    /// Creates intent for implementing an accepted plan.
    #[must_use]
    pub fn accepted(plan_markdown: impl Into<String>, context: AcceptedPlanContext) -> Self {
        Self::Implement {
            plan_markdown: plan_markdown.into(),
            context,
        }
    }

    /// Creates intent for refining the current saved plan.
    #[must_use]
    pub fn refinement(current_plan_markdown: impl Into<String>) -> Self {
        Self::Refine {
            current_plan_markdown: current_plan_markdown.into(),
        }
    }

    pub(crate) fn system_guidance(&self) -> String {
        match self {
            Self::Refine {
                current_plan_markdown,
            } => {
                format!("{PLAN_REFINEMENT_PREFIX}\n\nCurrent saved plan:\n{current_plan_markdown}")
            }
            Self::Implement {
                plan_markdown,
                context,
            } => {
                let prefix = match context {
                    AcceptedPlanContext::CurrentSession => CURRENT_SESSION_ACCEPTED_PLAN_PREFIX,
                    AcceptedPlanContext::FreshSession => FRESH_SESSION_ACCEPTED_PLAN_PREFIX,
                };
                format!("{prefix}\n\nAccepted plan:\n{plan_markdown}")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_plan_input_records_typed_plan_intent() {
        let input = RunInput::accepted_plan(
            "# Requirements\nShip the state machine",
            AcceptedPlanContext::CurrentSession,
        );

        assert_eq!(input.visible_text(), "Implement the suggested plan");
        assert_eq!(
            input.plan_intent(),
            Some(&PlanRunIntent::Implement {
                plan_markdown: "# Requirements\nShip the state machine".to_string(),
                context: AcceptedPlanContext::CurrentSession,
            })
        );
    }

    #[test]
    fn accepted_plan_intent_renders_fresh_context_guidance() {
        let intent = PlanRunIntent::accepted("Plan body", AcceptedPlanContext::FreshSession);
        let guidance = intent.system_guidance();

        assert!(guidance.contains("Implement the plan in a fresh context"));
        assert!(guidance.contains("Accepted plan:\nPlan body"));
    }

    #[test]
    fn plan_refinement_input_records_typed_plan_intent() {
        let input = RunInput::plan_refinement("tighten the tests", "# Testing\nRun cargo test");

        assert_eq!(input.visible_text(), "tighten the tests");
        assert_eq!(
            input.plan_intent(),
            Some(&PlanRunIntent::Refine {
                current_plan_markdown: "# Testing\nRun cargo test".to_string(),
            })
        );
    }

    #[test]
    fn plan_refinement_intent_renders_saved_plan_guidance() {
        let intent = PlanRunIntent::refinement("# Testing\nRun cargo test");
        let guidance = intent.system_guidance();

        assert!(guidance.contains("feedback on the current saved plan"));
        assert!(guidance.contains("Current saved plan:\n# Testing\nRun cargo test"));
    }

    #[test]
    fn plain_input_has_no_plan_intent() {
        let input = RunInput::new("explain the diff");

        assert_eq!(input.visible_text(), "explain the diff");
        assert_eq!(input.plan_intent(), None);
    }
}
