//! A question is answered inside the broker, so its waiting guest never needs
//! to re-enter its own Activation actor to receive keyboard or pointer input.
use super::{
    Arc, Emphasis, InputHandlerId, InputKey, Ordering, PointerAction, ResponsiveScenes, SceneBlock,
    SceneBounds, SceneCallback, SceneLine, SceneSnapshot, SceneSpan, SurfaceContribution,
    SurfaceKind, Tone, TuiBrokerService, TuiInput, TuiOwner, TuiRegistration, bump_revision,
};
use tokio::sync::oneshot;

#[derive(Clone, Debug)]
pub struct QuestionChoice {
    pub label: String,
    pub description: String,
}

#[derive(Clone, Debug)]
pub struct Question {
    pub prompt: String,
    pub choices: Vec<QuestionChoice>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuestionAnswer {
    Selected { index: u32, label: String },
    Custom(String),
    Cancelled,
}

pub struct QuestionHandle {
    registration: TuiRegistration,
    answer: oneshot::Receiver<QuestionAnswer>,
}

impl QuestionHandle {
    /// Wait for an answer while the broker continues processing input.
    ///
    /// # Errors
    /// Returns an error if the broker closes before delivering an answer.
    pub async fn receive(&mut self) -> Result<QuestionAnswer, oneshot::error::RecvError> {
        (&mut self.answer).await
    }
}

impl Drop for QuestionHandle {
    fn drop(&mut self) {
        let _ = self
            .registration
            .service
            .withdraw(&self.registration.owner, self.registration.generation);
    }
}

pub(super) struct QuestionState {
    request: Question,
    selected: usize,
    custom: String,
    answer: Option<oneshot::Sender<QuestionAnswer>>,
}

impl QuestionState {
    pub(super) fn scene(&self, width: u16, height: u16) -> SceneSnapshot {
        let width = width.max(1);
        let height = usize::from(height.max(1));
        let mut lines = wrapped(&self.request.prompt, width, None, false);
        // Even a tiny terminal keeps the selected answer and input instructions.
        lines.truncate(height.saturating_sub(3).max(1));
        let mut choices = Vec::new();
        let mut selected_start = 0;
        let mut selected_end = 0;
        for index in 0..=self.request.choices.len() {
            let text = if let Some(choice) = self.request.choices.get(index) {
                format!(
                    "{} {}. {} — {}",
                    if index == self.selected { "›" } else { " " },
                    index + 1,
                    choice.label,
                    choice.description
                )
            } else {
                format!(
                    "{} Custom: {}",
                    if index == self.selected { "›" } else { " " },
                    if self.custom.is_empty() {
                        "type an answer"
                    } else {
                        &self.custom
                    }
                )
            };
            if index == self.selected {
                selected_start = choices.len();
            }
            choices.extend(wrapped(
                &text,
                width,
                Some(InputHandlerId(
                    u32::try_from(index).expect("value is within the supported range"),
                )),
                index == self.selected,
            ));
            if index == self.selected {
                selected_end = choices.len();
            }
        }
        let available = height.saturating_sub(lines.len() + 1).max(1);
        let start = if selected_end <= available {
            0
        } else {
            selected_start.min(choices.len().saturating_sub(available))
        };
        lines.extend(choices.into_iter().skip(start).take(available));
        lines.extend(
            wrapped(
                "↑↓/Tab select · Enter send · Esc cancel",
                width,
                None,
                false,
            )
            .into_iter()
            .take(1),
        );
        let callbacks = (0..=self.request.choices.len())
            .map(|index| SceneCallback {
                handler: InputHandlerId(
                    u32::try_from(index).expect("value is within the supported range"),
                ),
                enabled: true,
                // The question moves its own `›` selection; choices are only clicked.
                focusable: false,
            })
            .collect();
        SceneSnapshot {
            header: Vec::new(),
            footer: Vec::new(),
            bounds: SceneBounds {
                min_width: 1,
                preferred_width: width,
                min_height: 1,
                max_height: u16::try_from(height.min(512))
                    .expect("value is within the supported range"),
            },
            callbacks,
            blocks: lines.into_iter().map(SceneBlock::Line).collect(),
        }
    }

    fn input(&mut self, input: &TuiInput, clicked: Option<usize>) -> bool {
        let count = self.request.choices.len() + 1;
        let answer = match input {
            TuiInput::Dismiss
            | TuiInput::Key {
                key: InputKey::Escape,
                ..
            } => Some(QuestionAnswer::Cancelled),
            TuiInput::Key {
                key: InputKey::Down | InputKey::Tab,
                ..
            }
            | TuiInput::Pointer {
                action: PointerAction::ScrollDown,
                ..
            } => {
                self.selected = (self.selected + 1) % count;
                None
            }
            TuiInput::Key {
                key: InputKey::Up | InputKey::BackTab,
                ..
            }
            | TuiInput::Pointer {
                action: PointerAction::ScrollUp,
                ..
            } => {
                self.selected = (self.selected + count - 1) % count;
                None
            }
            TuiInput::Key {
                key: InputKey::Enter,
                ..
            } => {
                if let Some(choice) = self.request.choices.get(self.selected) {
                    Some(QuestionAnswer::Selected {
                        index: u32::try_from(self.selected)
                            .expect("value is within the supported range"),
                        label: choice.label.clone(),
                    })
                } else if !self.custom.trim().is_empty() {
                    Some(QuestionAnswer::Custom(self.custom.clone()))
                } else {
                    None
                }
            }
            TuiInput::Key {
                key: InputKey::Backspace,
                ..
            } => {
                self.custom.pop();
                self.selected = count - 1;
                None
            }
            TuiInput::Key {
                key: InputKey::Character(ch),
                modifiers,
            } if !modifiers.control
                && !modifiers.alt
                && !modifiers.super_key
                && !ch.is_control() =>
            {
                if self.custom.len() + ch.len_utf8() <= 4096 {
                    self.custom.push(*ch);
                }
                self.selected = count - 1;
                None
            }
            TuiInput::Paste(text) => {
                for ch in text.chars().filter(|ch| !ch.is_control()) {
                    if self.custom.len() + ch.len_utf8() > 4096 {
                        break;
                    }
                    self.custom.push(ch);
                }
                self.selected = count - 1;
                None
            }
            TuiInput::Pointer {
                action: PointerAction::Down,
                button: 1,
                ..
            } => {
                if let Some(index) = clicked {
                    self.selected = index;
                }
                None
            }
            _ => None,
        };
        if let Some(answer) = answer {
            if let Some(sender) = self.answer.take() {
                let _ = sender.send(answer);
            }
            true
        } else {
            false
        }
    }
}

fn wrapped(
    text: &str,
    width: u16,
    callback: Option<InputHandlerId>,
    selected: bool,
) -> Vec<SceneLine> {
    // Controls other than newlines would take a column without being drawn.
    let text = text
        .chars()
        .filter(|character| *character == '\n' || !character.is_control())
        .collect::<String>();
    let span = SceneSpan {
        tone: if selected { Tone::Accent } else { Tone::Normal },
        emphasis: if selected {
            Emphasis::Bold
        } else {
            Emphasis::Plain
        },
        ..SceneSpan::plain(text)
    };
    let mut rows = vec![String::new()];
    let count = super::controls::layout_paragraph(
        std::slice::from_ref(&span),
        width,
        |row, grapheme, _| {
            if rows.len() <= row {
                rows.resize(row + 1, String::new());
            }
            if grapheme != "\n" {
                rows[row].push_str(grapheme);
            }
        },
    );
    rows.resize(count.max(1), String::new());
    rows.into_iter()
        .map(|text| SceneLine {
            spans: vec![SceneSpan {
                text,
                ..span.clone()
            }],
            callback,
        })
        .collect()
}

impl TuiBrokerService {
    ///
    /// # Errors
    ///
    /// Returns an error if the question cannot be validated, committed, or presented by the broker.
    pub fn begin_question(
        &self,
        owner: TuiOwner,
        request: Question,
    ) -> Result<QuestionHandle, String> {
        if request.prompt.trim().is_empty()
            || !(2..=4).contains(&request.choices.len())
            || request
                .choices
                .iter()
                .any(|choice| choice.label.trim().is_empty())
        {
            return Err("a question needs a prompt and two to four labeled choices".into());
        }
        if request.prompt.len()
            + request
                .choices
                .iter()
                .map(|choice| choice.label.len() + choice.description.len())
                .sum::<usize>()
            > 8192
        {
            return Err("question text exceeds 8192 bytes".into());
        }
        let (sender, answer) = oneshot::channel();
        let question = QuestionState {
            request,
            selected: 0,
            custom: String::new(),
            answer: Some(sender),
        };
        let publication = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let contribution = SurfaceContribution {
            stable_id: "question".into(),
            author_order: i32::MAX,
            kind: SurfaceKind::Overlay { modal: true },
            scenes: Some(ResponsiveScenes {
                wide: question.scene(76, 30),
                narrow: None,
                tiny: None,
            }),
        };
        let registration = self
            .commit(owner, vec![contribution], publication.clone())
            .map_err(|error| error.to_string())?
            .remove(0);
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| "TUI Broker unavailable")?;
        state.questions.insert(registration.generation, question);
        publication.store(true, Ordering::Release);
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(QuestionHandle {
            registration,
            answer,
        })
    }

    pub(super) fn route_question(&self, input: &TuiInput) -> Result<bool, String> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| "TUI Broker unavailable")?;
        state.reconcile_input();
        let Some(generation) = state
            .input
            .modal
            .filter(|generation| state.questions.contains_key(generation))
        else {
            return Ok(false);
        };
        let clicked = if let TuiInput::Pointer { x, y, .. } = input {
            state
                .input
                .prepared
                .iter()
                .find(|surface| surface.generation == generation)
                .and_then(|surface| {
                    let content = surface.content_area();
                    if *x < content.x
                        || *x >= content.x.saturating_add(content.width)
                        || *y < content.y
                        || *y >= content.y.saturating_add(content.height)
                    {
                        return None;
                    }
                    surface
                        .scene
                        .blocks
                        .get(usize::from(*y - content.y))
                        .and_then(|block| {
                            if let SceneBlock::Line(line) = block {
                                line.callback.map(|id| id.0 as usize)
                            } else {
                                None
                            }
                        })
                })
        } else {
            None
        };
        if state
            .questions
            .get_mut(&generation)
            .expect("question exists")
            .input(input, clicked)
            && let Some(stored) = state.contributions.get(&generation)
        {
            let key = (stored.owner.clone(), stored.contribution.stable_id.clone());
            state.input.dismissed.insert(key);
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::{HostFocus, HostFrame, HostInputState, InputModifiers, InputOutcome};

    #[test]
    fn wrapping_keeps_trailing_newlines_and_drops_invisible_controls() {
        let texts = |text: &str, width| {
            wrapped(text, width, None, false)
                .into_iter()
                .map(|line| line.spans[0].text.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(texts("Question?\n", 20), ["Question?", ""]);
        assert_eq!(texts("a\tb\rc", 3), ["abc"]);
    }

    fn request() -> Question {
        Question {
            prompt: "Pick a mascot".into(),
            choices: vec![
                QuestionChoice {
                    label: "Otter".into(),
                    description: "Copper-colored river companion".into(),
                },
                QuestionChoice {
                    label: "Owl".into(),
                    description: "Quiet night companion".into(),
                },
            ],
        }
    }

    async fn key(broker: &TuiBrokerService, key: InputKey) {
        assert_eq!(
            broker
                .route_input(TuiInput::Key {
                    key,
                    modifiers: InputModifiers::default()
                })
                .await
                .unwrap(),
            InputOutcome::Consumed
        );
    }

    #[tokio::test]
    async fn broker_answers_without_guest_callback_once_and_restores_focus() {
        let broker = TuiBrokerService::new();
        broker.prepare(80, 24, 0, HostFrame::default());
        let owner = TuiOwner::guest("test.question", "episode-1");
        let mut pending = broker.begin_question(owner, request()).unwrap();
        for expected in [HostFocus::PlanReview, HostFocus::UserRequest] {
            broker.set_host_input(HostInputState {
                plan_review: expected == HostFocus::PlanReview,
                user_request: expected == HostFocus::UserRequest,
                ..Default::default()
            });
            assert_eq!(
                broker
                    .route_input(TuiInput::Key {
                        key: InputKey::Enter,
                        modifiers: InputModifiers::default(),
                    })
                    .await
                    .unwrap(),
                InputOutcome::Native(expected)
            );
            assert!(pending.answer.try_recv().is_err());
        }
        broker.set_host_input(HostInputState::default());
        key(&broker, InputKey::Down).await;
        key(&broker, InputKey::Enter).await;
        assert_eq!(
            pending.answer.try_recv().unwrap(),
            QuestionAnswer::Selected {
                index: 1,
                label: "Owl".into()
            }
        );
        assert!(pending.answer.try_recv().is_err());
        drop(pending);
        assert_eq!(
            broker
                .route_input(TuiInput::Paste("draft".into()))
                .await
                .unwrap(),
            InputOutcome::Native(HostFocus::Composer)
        );
        let state = broker.inner.state.lock().unwrap();
        assert!(state.questions.is_empty());
        assert!(state.contributions.is_empty());
    }

    #[tokio::test]
    async fn pointer_custom_cancel_and_owner_retirement_have_distinct_outcomes() {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("test.question", "episode-2");
        let mut pending = broker.begin_question(owner.clone(), request()).unwrap();
        let scene = broker.prepare(80, 24, 0, HostFrame::default());
        let surface = &scene.surfaces[0];
        let row = surface.scene.blocks.iter().position(|block| matches!(block, SceneBlock::Line(line) if line.callback == Some(InputHandlerId(1)))).unwrap();
        broker
            .route_input(TuiInput::Pointer {
                x: surface.content_area().x,
                y: surface.content_area().y
                    + u16::try_from(row).expect("value is within the supported range"),
                action: PointerAction::Down,
                button: 1,
                modifiers: InputModifiers::default(),
            })
            .await
            .unwrap();
        key(&broker, InputKey::Enter).await;
        assert!(matches!(
            pending.answer.try_recv().unwrap(),
            QuestionAnswer::Selected { index: 1, .. }
        ));
        drop(pending);

        let mut pending = broker.begin_question(owner.clone(), request()).unwrap();
        broker
            .route_input(TuiInput::Paste("Copper heron".into()))
            .await
            .unwrap();
        key(&broker, InputKey::Enter).await;
        assert_eq!(
            pending.answer.try_recv().unwrap(),
            QuestionAnswer::Custom("Copper heron".into())
        );
        drop(pending);

        let mut pending = broker.begin_question(owner.clone(), request()).unwrap();
        key(&broker, InputKey::Escape).await;
        assert_eq!(
            pending.answer.try_recv().unwrap(),
            QuestionAnswer::Cancelled
        );
        drop(pending);

        let mut pending = broker.begin_question(owner.clone(), request()).unwrap();
        broker.retire_owner(&owner).unwrap();
        assert_eq!(
            pending.answer.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        );
        assert!(broker.inner.state.lock().unwrap().questions.is_empty());
    }

    #[tokio::test]
    async fn selected_answer_survives_resize_and_long_labels() {
        let broker = TuiBrokerService::new();
        let mut request = request();
        request.prompt = "Long question about choosing a useful mascot. ".repeat(4);
        request.choices[1].description =
            "A long description with Unicode 鳥 and wrapped text. ".repeat(5);
        let mut pending = broker
            .begin_question(TuiOwner::guest("test.question", "episode-3"), request)
            .unwrap();
        broker.prepare(120, 40, 0, HostFrame::default());
        key(&broker, InputKey::Down).await;
        for (width, height) in [(120, 40), (80, 24), (40, 12)] {
            let scene = broker.prepare(
                width,
                height,
                1,
                HostFrame {
                    input_height: 3,
                    ..HostFrame::default()
                },
            );
            let surface = &scene.surfaces[0];
            assert!(surface.area.y + surface.area.height <= height - 3);
            assert!(surface.scene.blocks.iter().take(usize::from(surface.content_area().height)).any(|block| matches!(block, SceneBlock::Line(line) if line.spans.iter().any(|span| span.text.contains("Owl")))));
        }
        key(&broker, InputKey::Enter).await;
        assert!(matches!(
            pending.answer.try_recv().unwrap(),
            QuestionAnswer::Selected { index: 1, .. }
        ));
    }
}
