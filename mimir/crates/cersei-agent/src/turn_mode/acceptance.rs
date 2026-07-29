//! Small deterministic acceptance packs selected for the current Build request.

use cersei_types::{Message, PromptIntent, text::truncate_middle_with_marker};

use crate::RunInput;

use super::router::{
    ROUTER_MAX_RECENT_MESSAGE_CHARS, ROUTER_MAX_RECENT_MESSAGES, ROUTER_MAX_TASK_CHARS,
    ROUTER_TRUNCATION_MARKER,
};

const MAX_ACCEPTANCE_GUIDANCE_CHARS: usize = 1_400;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcceptancePack {
    FrontendVisualVerification,
    MlStatisticalReproducibility,
}

/// Selected compact guidance for one request. The static catalog intentionally has only two packs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AcceptanceGuidance {
    packs: Vec<AcceptancePack>,
}

impl AcceptanceGuidance {
    pub(crate) fn select(input: &RunInput, messages: &[Message]) -> Option<Self> {
        let current = truncate_middle_with_marker(
            input.visible_text(),
            ROUTER_MAX_TASK_CHARS,
            ROUTER_TRUNCATION_MARKER,
        );
        let mut signal = current.clone();
        if uses_recent_context(input.prompt_intent(), &current) {
            for message in bounded_recent_messages(messages) {
                signal.push('\n');
                signal.push_str(&message);
            }
        }

        let normalized = normalize(&signal);
        let mut packs = Vec::with_capacity(2);
        if selects_frontend(&normalized) {
            packs.push(AcceptancePack::FrontendVisualVerification);
        }
        if selects_ml(&normalized) {
            packs.push(AcceptancePack::MlStatisticalReproducibility);
        }
        (!packs.is_empty()).then_some(Self { packs })
    }
    pub(crate) fn identifiers(&self) -> Vec<String> {
        self.packs
            .iter()
            .map(|pack| match pack {
                AcceptancePack::FrontendVisualVerification => {
                    "frontend_visual_verification".to_string()
                }
                AcceptancePack::MlStatisticalReproducibility => {
                    "ml_statistical_reproducibility".to_string()
                }
            })
            .collect()
    }

    pub(crate) fn render(&self) -> String {
        let mut text = String::from(
            "Automatic acceptance guidance for this request only. Explicit user requirements and project instructions have higher priority; follow them if they conflict with this supplemental guidance.",
        );
        for pack in &self.packs {
            text.push_str(match pack {
                AcceptancePack::FrontendVisualVerification => FRONTEND_VISUAL_PACK,
                AcceptancePack::MlStatisticalReproducibility => ML_REPRODUCIBILITY_PACK,
            });
        }
        debug_assert!(text.chars().count() <= MAX_ACCEPTANCE_GUIDANCE_CHARS);
        text
    }
}

const FRONTEND_VISUAL_PACK: &str = r"

[frontend_visual_verification]
- For user-facing visual changes, exercise the real rendered flow when the environment supports it; do not rely only on source inspection or unit tests.
- Inspect a screenshot or browser rendering at representative viewport sizes and check layout, clipping, states, and obvious regressions as applicable.
- Report the visual evidence obtained, or clearly state why visual verification was unavailable.";

const ML_REPRODUCIBILITY_PACK: &str = r"

[ml_statistical_reproducibility]
- Seed relevant randomness and keep the data split, key configuration, and dependency/runtime details needed to reproduce results.
- Validate components on a small deterministic sample before costly full runs, then evaluate the metrics and negative cases required by the request.
- Report seeds, metrics, variance or nondeterminism observed, and any reproducibility limits.";

fn uses_recent_context(intent: PromptIntent, current: &str) -> bool {
    intent != PromptIntent::Fresh
        || (current.chars().count() <= 160
            && contains_any(
                &normalize(current),
                &[
                    "fix it",
                    "verify it",
                    "do it",
                    "continue",
                    "also",
                    "that",
                    "this",
                ],
            ))
}

fn bounded_recent_messages(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .rev()
        .filter_map(|message| match message {
            Message::User(_) | Message::Assistant(_) => {
                let content = message.display_text();
                (!content.trim().is_empty()).then(|| {
                    truncate_middle_with_marker(
                        &content,
                        ROUTER_MAX_RECENT_MESSAGE_CHARS,
                        ROUTER_TRUNCATION_MARKER,
                    )
                })
            }
            Message::System(_) | Message::ToolResult(_) => None,
        })
        .take(ROUTER_MAX_RECENT_MESSAGES)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn selects_frontend(text: &str) -> bool {
    let visual_specific = contains_any(
        text,
        &[
            "screenshot",
            "visual regression",
            "pixel perfect",
            "inspect in browser",
            "browser rendering",
            " playwright ",
        ],
    );
    if visual_specific {
        return task_action(text) && !documentation_only(text);
    }

    let frontend_domain = contains_any(
        text,
        &[
            " frontend ",
            "front end",
            "user interface",
            " ui ",
            "web page",
            " webpage ",
            " website ",
            " react ",
            " vue ",
            " svelte ",
            " css ",
            " tailwind ",
            " navbar ",
            " homepage ",
        ],
    );
    frontend_domain && task_action(text) && !documentation_only(text)
}

fn selects_ml(text: &str) -> bool {
    let ml_domain = contains_any(
        text,
        &[
            "machine learning",
            " ml ",
            "deep learning",
            "neural network",
            "training pipeline",
            "fine tune",
            " finetune ",
            " hyperparameter",
            " pytorch ",
            " tensorflow ",
            "scikit learn",
            " sklearn ",
            " xgboost ",
            "statistical analysis",
            "statistical test",
            "monte carlo",
            "bootstrap sampling",
            "stochastic experiment",
        ],
    );
    let acceptance_action = contains_any(
        text,
        &[
            " implement ",
            " build ",
            " create ",
            " fix ",
            " repair ",
            " train ",
            " evaluate ",
            " experiment ",
            " benchmark ",
            " optimize ",
            " tune ",
            " inference ",
            " prediction ",
            " metric ",
            "reproducib",
            "random seed",
            "seed randomness",
            "deterministic training",
        ],
    );
    ml_domain && acceptance_action && !documentation_only(text)
}

fn implementation_action(text: &str) -> bool {
    contains_any(
        text,
        &[
            " implement ",
            " build ",
            " create ",
            " add ",
            " fix ",
            " repair ",
            " change ",
            " redesign ",
            " restyle ",
            " style ",
            " render ",
            " responsive ",
            " layout ",
            " appearance ",
            " animation ",
            " component ",
            " page ",
            " button ",
            " form ",
            " dashboard ",
            " theme ",
        ],
    )
}

fn task_action(text: &str) -> bool {
    implementation_action(text)
        || contains_any(
            text,
            &[" run ", " verify ", " test ", " check ", " inspect "],
        )
}

fn documentation_only(text: &str) -> bool {
    contains_any(
        text,
        &[
            " documentation ",
            " docs ",
            " readme ",
            " markdown ",
            " kdoc ",
        ],
    ) && !contains_any(
        text,
        &[
            " implement ",
            " build ",
            " create ",
            " fix ",
            " repair ",
            " redesign ",
            " restyle ",
            " train ",
            " evaluate ",
            " experiment ",
            "visual regression",
            "screenshot",
            "reproducib",
        ],
    )
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| text.contains(needle))
}

fn normalize(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len().saturating_add(2));
    normalized.push(' ');
    let mut previous_space = true;
    for character in text.chars().flat_map(char::to_lowercase) {
        if character.is_alphanumeric() {
            normalized.push(character);
            previous_space = false;
        } else if !previous_space {
            normalized.push(' ');
            previous_space = true;
        }
    }
    if !normalized.ends_with(' ') {
        normalized.push(' ');
    }
    normalized
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(input: &str) -> Vec<AcceptancePack> {
        AcceptanceGuidance::select(&RunInput::new(input), &[])
            .map_or_else(Vec::new, |guidance| guidance.packs)
    }

    #[test]
    fn acceptance_guidance_classification_cases() {
        struct Case {
            name: &'static str,
            requests: &'static [&'static str],
            expected: &'static [AcceptancePack],
        }

        for case in [
            Case {
                name: "deterministically_selects_frontend_visual_tasks",
                requests: &[
                    "Fix the responsive React checkout layout and inspect it in the browser",
                ],
                expected: &[AcceptancePack::FrontendVisualVerification],
            },
            Case {
                name: "deterministically_selects_ml_reproducibility_tasks",
                requests: &["Train and evaluate a PyTorch classifier with a fixed random seed"],
                expected: &[AcceptancePack::MlStatisticalReproducibility],
            },
            Case {
                name: "rejects_broad_model_and_html_documentation_false_positives",
                requests: &[
                    "Update the provider model catalog",
                    "Document the HTML response format in the README",
                    "Explain the React component API documentation",
                    "Rename the database model field",
                    "Rename React package metadata",
                    "Explain how Playwright screenshot testing works",
                    "Compare PyTorch and TensorFlow for this project",
                    "Make the Rust build reproducible",
                    "Set a random seed for the procedural game map",
                ],
                expected: &[],
            },
            Case {
                name: "selects_concrete_visual_work_without_framework_keywords",
                requests: &["Fix mobile navbar clipping on the homepage"],
                expected: &[AcceptancePack::FrontendVisualVerification],
            },
            Case {
                name: "selects_both_available_packs_and_never_more",
                requests: &[
                    "Build a React dashboard for a PyTorch training experiment and verify screenshots",
                ],
                expected: &[
                    AcceptancePack::FrontendVisualVerification,
                    AcceptancePack::MlStatisticalReproducibility,
                ],
            },
        ] {
            for request in case.requests {
                let selected = names(request);
                assert_eq!(
                    selected, case.expected,
                    "case: {}; request: {request}",
                    case.name
                );
                assert_eq!(
                    names(request),
                    selected,
                    "case: {} must be deterministic; request: {request}",
                    case.name
                );
            }
        }
    }

    #[test]
    fn contextual_follow_up_uses_the_bounded_recent_task_transcript() {
        let input = RunInput::continue_task("verify it");
        let messages = vec![Message::user("Fix the responsive Svelte settings page")];
        let selected = AcceptanceGuidance::select(&input, &messages).expect("pack should select");
        assert_eq!(
            selected.packs,
            vec![AcceptancePack::FrontendVisualVerification]
        );
    }

    #[test]
    fn fresh_request_does_not_inherit_a_stale_pack_from_history() {
        let messages = vec![Message::user("Build a responsive React dashboard")];
        assert!(
            AcceptanceGuidance::select(&RunInput::new("Rename the config key"), &messages)
                .is_none()
        );
    }

    #[test]
    fn rendered_guidance_states_priority_and_stays_compact() {
        let guidance = AcceptanceGuidance::select(
            &RunInput::new("Build a React UI for a reproducible PyTorch experiment"),
            &[],
        )
        .expect("both packs should select")
        .render();

        assert!(
            guidance.contains(
                "Explicit user requirements and project instructions have higher priority"
            )
        );
        assert!(guidance.chars().count() <= MAX_ACCEPTANCE_GUIDANCE_CHARS);
        assert_eq!(
            guidance.matches("[frontend_visual_verification]").count(),
            1
        );
        assert_eq!(
            guidance.matches("[ml_statistical_reproducibility]").count(),
            1
        );
    }
}
