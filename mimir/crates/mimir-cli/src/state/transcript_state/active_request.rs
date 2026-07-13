use cersei_tools::ask_user::{AskUserOption, AskUserQuestion};

use crate::state::conversation::{ToolCall, ToolStartedUpdate};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveRequest {
    tool: ToolCall,
    current_question_index: usize,
    highlighted_option_indices: Vec<usize>,
    selected_option_indices: Vec<Vec<usize>>,
    answer_committed: Vec<bool>,
    freeform_answers: Vec<String>,
    notes_visible: bool,
}

impl ActiveRequest {
    pub(crate) fn from_tool_start(update: ToolStartedUpdate) -> Self {
        let tool = ToolCall::from_started(update);
        let question_count = tool.input.ask_questions.len();
        Self {
            tool,
            current_question_index: 0,
            highlighted_option_indices: vec![0; question_count],
            selected_option_indices: vec![Vec::new(); question_count],
            answer_committed: vec![false; question_count],
            freeform_answers: vec![String::new(); question_count],
            notes_visible: false,
        }
    }

    pub fn id(&self) -> &str {
        &self.tool.id
    }

    pub fn tool(&self) -> &ToolCall {
        &self.tool
    }

    pub fn title(&self) -> String {
        let questions = &self.tool.input.ask_questions;
        match questions.as_slice() {
            [] => self
                .tool
                .input
                .question
                .clone()
                .unwrap_or_else(|| "Reply to the model".to_string()),
            [question] => question.prompt.clone(),
            _ => format!("Answer {} questions", questions.len()),
        }
    }

    pub fn current_title(&self) -> String {
        let question_count = self.question_count();
        if question_count <= 1 {
            return self.title();
        }
        format!(
            "Question {}/{}",
            self.current_question_index.saturating_add(1),
            question_count
        )
    }

    pub fn current_question_prompt(&self) -> Option<&str> {
        self.current_question()
            .map(|question| question.prompt.as_str())
    }

    pub fn current_question(&self) -> Option<&AskUserQuestion> {
        self.tool
            .input
            .ask_questions
            .get(self.current_question_index)
    }

    pub fn question_count(&self) -> usize {
        self.tool.input.ask_questions.len()
    }

    pub fn current_choices(&self) -> &[AskUserOption] {
        self.current_question()
            .map_or(&[], |question| question.options.as_slice())
    }

    pub fn current_option_count(&self) -> usize {
        self.current_question()
            .map_or(0, |question| question.options.len())
    }

    pub fn current_display_option_count(&self) -> usize {
        let option_count = self.current_option_count();
        if option_count == 0 {
            0
        } else {
            option_count.saturating_add(1)
        }
    }

    pub fn highlighted_option_index(&self) -> usize {
        self.highlighted_option_indices
            .get(self.current_question_index)
            .copied()
            .unwrap_or_default()
    }

    pub fn selected_current_option_indices(&self) -> &[usize] {
        self.selected_option_indices
            .get(self.current_question_index)
            .map_or(&[], Vec::as_slice)
    }

    pub fn highlight_current_option(&mut self, index: usize) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let index = index.min(choice_count.saturating_sub(1));
        if let Some(highlighted) = self
            .highlighted_option_indices
            .get_mut(self.current_question_index)
        {
            if *highlighted == index {
                return false;
            }
            *highlighted = index;
            return true;
        }
        false
    }

    pub fn select_current_option(&mut self, index: usize) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let index = index.min(choice_count.saturating_sub(1));
        let mut changed = self.highlight_current_option(index);

        let allow_multiple = self
            .current_question()
            .is_some_and(|question| question.allow_multiple);
        let option_count = self.current_option_count();
        if let Some(selected) = self
            .selected_option_indices
            .get_mut(self.current_question_index)
        {
            if index >= option_count {
                if !selected.is_empty() {
                    selected.clear();
                    changed = true;
                }
                return changed;
            }
            if allow_multiple {
                if let Some(existing) = selected.iter().position(|selected| *selected == index) {
                    selected.remove(existing);
                } else {
                    selected.push(index);
                    selected.sort_unstable();
                }
                changed = true;
            } else if selected.as_slice() != [index] {
                selected.clear();
                selected.push(index);
                changed = true;
            }
        }
        changed
    }

    pub fn select_highlighted_option(&mut self) -> bool {
        self.select_current_option(self.highlighted_option_index())
    }

    pub fn select_next_current_option(&mut self) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        self.highlight_current_option((self.highlighted_option_index() + 1) % choice_count)
    }

    pub fn select_previous_current_option(&mut self) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let next = if self.highlighted_option_index() == 0 {
            choice_count.saturating_sub(1)
        } else {
            self.highlighted_option_index().saturating_sub(1)
        };
        self.highlight_current_option(next)
    }

    pub fn current_question_index(&self) -> usize {
        self.current_question_index
    }

    pub fn move_to_next_question(&mut self) -> bool {
        if self.current_question_index + 1 >= self.question_count() {
            return false;
        }
        self.current_question_index += 1;
        self.notes_visible = false;
        true
    }

    pub fn move_to_previous_question(&mut self) -> bool {
        if self.current_question_index == 0 {
            return false;
        }
        self.current_question_index -= 1;
        self.notes_visible = false;
        true
    }

    pub fn is_on_last_question(&self) -> bool {
        self.current_question_index + 1 >= self.question_count()
    }

    pub fn set_current_freeform_answer(&mut self, answer: String) {
        if let Some(stored) = self.freeform_answers.get_mut(self.current_question_index) {
            *stored = answer;
        }
    }

    pub fn current_freeform_answer(&self) -> &str {
        self.freeform_answers
            .get(self.current_question_index)
            .map_or("", String::as_str)
    }

    pub const fn notes_visible(&self) -> bool {
        self.notes_visible
    }

    pub fn freeform_input_is_active(&self) -> bool {
        self.notes_visible || self.current_choices().is_empty()
    }

    pub fn show_notes(&mut self) -> bool {
        if self.notes_visible {
            return false;
        }
        self.notes_visible = true;
        true
    }

    pub fn clear_notes_view(&mut self) -> bool {
        if !self.notes_visible {
            return false;
        }
        self.notes_visible = false;
        true
    }

    pub fn commit_current_answer(&mut self) -> bool {
        let Some(question) = self.current_question() else {
            return false;
        };
        if !question.options.is_empty()
            && self
                .selected_option_indices
                .get(self.current_question_index)
                .is_some_and(Vec::is_empty)
        {
            let highlighted = self.highlighted_option_index();
            if highlighted < question.options.len()
                && let Some(selected) = self
                    .selected_option_indices
                    .get_mut(self.current_question_index)
            {
                selected.push(highlighted);
            }
        }
        let was_committed = self
            .answer_committed
            .get(self.current_question_index)
            .copied()
            .unwrap_or_default();
        if let Some(committed) = self.answer_committed.get_mut(self.current_question_index) {
            *committed = true;
        }
        self.notes_visible = false;
        !was_committed
    }

    pub fn unanswered_count(&self) -> usize {
        self.answer_committed
            .iter()
            .filter(|committed| !**committed)
            .count()
    }

    pub fn all_answers_committed(&self) -> bool {
        self.unanswered_count() == 0
    }

    pub fn first_unanswered_question_index(&self) -> Option<usize> {
        self.answer_committed
            .iter()
            .position(|committed| !*committed)
    }

    pub fn move_to_question(&mut self, index: usize) -> bool {
        if index >= self.question_count() || self.current_question_index == index {
            return false;
        }
        self.current_question_index = index;
        self.notes_visible = false;
        true
    }

    pub fn selected_response(&self) -> Option<String> {
        if self.question_count() == 0 {
            return None;
        }

        let mut lines = Vec::new();
        for (question_index, question) in self.tool.input.ask_questions.iter().enumerate() {
            let mut answers = self
                .selected_option_indices
                .get(question_index)
                .into_iter()
                .flatten()
                .filter_map(|option_index| question.options.get(*option_index))
                .map(|option| option.label.clone())
                .collect::<Vec<_>>();
            if let Some(freeform) = self.freeform_answers.get(question_index) {
                let freeform = freeform.trim();
                if !freeform.is_empty() {
                    answers.push(freeform.to_string());
                }
            }
            if answers.is_empty()
                && self
                    .answer_committed
                    .get(question_index)
                    .copied()
                    .unwrap_or_default()
                && !question.options.is_empty()
            {
                lines.push(format!("{}: None of the above", question.id));
            } else if answers.is_empty() {
                lines.push(format!("{}: ", question.id));
            } else {
                lines.push(format!("{}: {}", question.id, answers.join(", ")));
            }
        }

        Some(lines.join("\n"))
    }

    pub fn selected_transcript(&self) -> Option<String> {
        if self.question_count() == 0 {
            return None;
        }

        let total = self.question_count();
        let answered = total.saturating_sub(self.unanswered_count());
        let mut lines = vec![format!("Questions {answered}/{total} answered")];
        for (question_index, question) in self.tool.input.ask_questions.iter().enumerate() {
            lines.push(format!("- {}", question.prompt));
            let mut wrote_option_answer = false;
            for answer in self
                .selected_option_indices
                .get(question_index)
                .into_iter()
                .flatten()
                .filter_map(|option_index| question.options.get(*option_index))
                .map(|option| option.label.as_str())
            {
                lines.push(format!("  answer: {answer}"));
                wrote_option_answer = true;
            }
            if !wrote_option_answer
                && self
                    .answer_committed
                    .get(question_index)
                    .copied()
                    .unwrap_or_default()
                && !question.options.is_empty()
            {
                lines.push("  answer: None of the above".to_string());
            }
            if let Some(freeform) = self.freeform_answers.get(question_index) {
                let freeform = freeform.trim();
                if !freeform.is_empty() {
                    let label = if question.options.is_empty() {
                        "answer"
                    } else {
                        "note"
                    };
                    lines.push(format!("  {label}: {freeform}"));
                }
            }
        }

        Some(lines.join("\n"))
    }
}
