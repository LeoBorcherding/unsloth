use crate::{
    commands::parse_inline_command,
    file_reference::{FileReferenceSearchSession, MentionSelection, checked_search_root},
    state::{AppState, InputMode, SubmittedPrompt, TextEdit},
    ui::clipboard,
};
use cersei_types::{ImageDetail, ImageSource};

use super::super::App;
use super::super::events::{AppEvent, Event};
use super::super::ui_action::PromptInputAction;

// Keep a single user turn below common provider payload limits and avoid expensive JSON writes.
const MAX_PROMPT_IMAGES: usize = 4;

impl App {
    pub(super) fn handle_prompt_action(&mut self, action: PromptInputAction) {
        if self.handle_mention_action(action) {
            return;
        }
        let effect = prompt_effect(DispatchState::from_app_state(&self.state), action);
        self.apply_prompt_effect(effect);
    }

    fn submit_current_input(&mut self) {
        self.disarm_quit();
        if self.state.view.is_streaming && self.state.plan.review_finalization_pending() {
            self.state
                .set_status("Plan finalization is finishing; draft retained");
            return;
        }
        if self.pending_session_resume.is_some() {
            self.state.set_status("Resuming session...");
            return;
        }
        if self.pending_shell_command.is_some() {
            self.state.set_status("Shell is running");
            return;
        }
        if self.pending_compression.is_some() {
            self.state.set_status("Compressing… · message not sent");
            return;
        }

        if let Some(prompt) = self.state.prepare_input_submission() {
            if !self.prompt_submission_supported(&prompt) {
                return;
            }

            if self.state.is_shell_mode() {
                self.state.commit_input_submission(&prompt);
                self.run_user_shell(prompt.text());
            } else if self.session.is_streaming() {
                self.state.commit_input_submission(&prompt);
                self.enqueue_realtime_follow_up(prompt);
            } else {
                self.state.commit_input_submission(&prompt);
                self.events.send(AppEvent::SubmitInput(prompt));
            }
        } else if self.state.is_shell_mode() {
            self.run_user_shell("");
        }
    }

    fn prompt_submission_supported(&mut self, prompt: &SubmittedPrompt) -> bool {
        if !prompt.has_images() {
            return true;
        }
        if prompt.images().len() > MAX_PROMPT_IMAGES {
            self.state.set_status(format!(
                "Attach at most {MAX_PROMPT_IMAGES} images per message"
            ));
            return false;
        }
        if self.state.is_shell_mode() {
            self.state
                .set_status("Image input is not supported in shell mode");
            return false;
        }
        if self.state.transcript.active_user_request().is_some() {
            self.state
                .set_status("Image input is not supported for tool responses");
            return false;
        }
        if parse_inline_command(prompt.text()).is_some() {
            self.state
                .set_status("Image input is not supported with slash commands");
            return false;
        }
        if !self.session.has_agent() {
            self.state
                .push_system("Connect a model before submitting images.");
            self.state.set_status("No agent attached");
            return false;
        }
        self.prompt_images_supported(prompt)
    }

    fn apply_prompt_effect(&mut self, effect: Effect) {
        match effect {
            Effect::Ignore => {}
            Effect::DisarmQuit => self.disarm_quit(),
            Effect::OpenCommandMenu => {
                self.disarm_quit();
                self.open_command_menu();
            }
            Effect::EnterShellMode => {
                self.disarm_quit();
                self.state.enter_shell_mode();
                self.refresh_plan_status();
            }
            Effect::ExitInputMode => {
                self.disarm_quit();
                if self.state.is_shell_mode() {
                    self.state.exit_shell_mode();
                    self.set_input_mode(self.state.input_mode());
                } else if self.state.is_plan_mode() {
                    self.toggle_plan_mode();
                }
            }
            Effect::CancelStream => {
                self.disarm_quit();
                self.events.send(AppEvent::Cancel);
            }
            Effect::ArmQuit => self.arm_quit(),
            Effect::ClearInput => {
                self.disarm_quit();
                self.state.clear_input();
            }
            Effect::OpenLatestTranscript => {
                self.disarm_quit();
                self.state.open_latest_assistant_transcript();
                self.state.scroll_to_bottom();
            }
            Effect::InsertNewline => {
                self.disarm_quit();
                self.state.insert_prompt_newline();
                self.state.mentions.close();
            }
            Effect::Submit => self.submit_current_input(),

            Effect::PasteClipboard => self.paste_from_clipboard(),
            Effect::HistoryPrevious => {
                self.disarm_quit();
                self.state.history_previous();
            }
            Effect::HistoryNext => {
                self.disarm_quit();
                self.state.history_next();
            }
            Effect::ScrollUp(rows) => {
                self.disarm_quit();
                self.state.scroll_up(rows);
            }
            Effect::ScrollDown(rows) => {
                self.disarm_quit();
                self.state.scroll_down(rows);
            }
            Effect::ScrollToTop => {
                self.disarm_quit();
                self.state.scroll_to_top();
            }
            Effect::ScrollToBottom => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
            }
            Effect::BackTab => self.handle_prompt_backtab(),
            Effect::ApplyEdit(edit) => {
                self.disarm_quit();
                self.state.apply_prompt_edit(edit);
                self.refresh_mention_picker();
            }
        }
    }

    fn paste_from_clipboard(&mut self) {
        self.disarm_quit();
        if self.pending_clipboard_paste.is_some() {
            self.state.set_status("Reading image clipboard...");
            return;
        }

        let request_id = self.next_background_request_id();
        self.pending_clipboard_paste = Some(request_id);
        self.state.set_status("Reading image clipboard...");
        let sender = self.events.sender();
        tokio::task::spawn_blocking(move || {
            let result = clipboard::read_clipboard_image().map_err(|error| error.to_string());
            let _ = sender.send(Event::App(AppEvent::ClipboardPasteFinished {
                request_id,
                result,
            }));
        });
    }

    pub(crate) fn handle_clipboard_paste_finished(
        &mut self,
        request_id: u64,
        result: Result<clipboard::ClipboardImage, String>,
    ) {
        if self.pending_clipboard_paste != Some(request_id) {
            return;
        }
        self.pending_clipboard_paste = None;

        match result {
            Ok(image) => self.insert_clipboard_image(image),
            Err(error) => self.handle_clipboard_paste_error(&error),
        }
    }

    fn handle_clipboard_paste_error(&mut self, error: &str) {
        self.state.push_system(format!(
            "Paste failed: {error}. If Ctrl+V is reserved by your terminal, try Ctrl+Alt+V."
        ));
        self.state.set_status(format!("Paste failed: {error}"));
    }

    pub(super) fn insert_clipboard_image(&mut self, image: clipboard::ClipboardImage) {
        if self.state.prompt.image_count() >= MAX_PROMPT_IMAGES {
            self.state.set_status(format!(
                "Attach at most {MAX_PROMPT_IMAGES} images per message"
            ));
            return;
        }
        let artifact_root = match self.session_config.tool_output_artifact_dir() {
            Ok(root) => root,
            Err(error) => {
                self.state
                    .set_status(format!("Paste image failed: {error}"));
                return;
            }
        };
        let source = match image.into_source(&artifact_root) {
            Ok(source) => source,
            Err(error) => {
                self.state
                    .set_status(format!("Paste image failed: {error}"));
                return;
            }
        };
        self.state.insert_image(source);
        self.state.mentions.close();
        self.state.set_status("Copied");
    }

    fn handle_mention_action(&mut self, action: PromptInputAction) -> bool {
        if !self.state.mentions.is_active() {
            return false;
        }

        match action {
            PromptInputAction::Next => self.state.mentions.select_next(),
            PromptInputAction::Previous | PromptInputAction::BackTab => {
                self.state.mentions.select_previous();
            }
            PromptInputAction::Submit => self.accept_mention_selection(),
            PromptInputAction::Back => self.state.mentions.close(),
            PromptInputAction::OpenCommandMenu => {
                self.state.apply_prompt_edit(TextEdit::plain_char('/'));
                self.refresh_mention_picker();
            }
            PromptInputAction::EnterShellMode => {
                self.state.apply_prompt_edit(TextEdit::plain_char('!'));
                self.refresh_mention_picker();
            }
            PromptInputAction::EditText(edit) if edit.is_tab() => {
                self.accept_mention_selection();
            }
            PromptInputAction::EditText(edit) if edit.is_plain_left() => {
                self.state.mentions.cycle_mode_previous();
                self.refresh_filesystem_mentions_for_active_mode();
            }
            PromptInputAction::EditText(edit) if edit.is_plain_right() => {
                self.state.mentions.cycle_mode_next();
                self.refresh_filesystem_mentions_for_active_mode();
            }
            PromptInputAction::EditText(edit) => {
                self.state.apply_prompt_edit(edit);
                self.refresh_mention_picker();
            }
            PromptInputAction::ClearInput => self.state.clear_input(),
            PromptInputAction::InsertNewline => {
                self.state.insert_prompt_newline();
                self.state.mentions.close();
            }
            PromptInputAction::Interrupt
            | PromptInputAction::OpenLatestTranscript
            | PromptInputAction::PasteClipboard
            | PromptInputAction::PageDown
            | PromptInputAction::PageUp
            | PromptInputAction::Home
            | PromptInputAction::End => return false,
        }
        self.disarm_quit();

        self.state.request_redraw();
        true
    }

    fn accept_mention_selection(&mut self) {
        let Some(token) = self.state.mentions.active_token().cloned() else {
            return;
        };
        let Some(selected) = self.state.mentions.selected_mention() else {
            self.state.mentions.close();
            return;
        };
        match selected.selection {
            MentionSelection::Skill(skill) => {
                self.state.prompt.insert_skill_mention(&token, &skill);
                self.state.mentions.close();
            }
            MentionSelection::Subagent(subagent) => {
                self.state.prompt.insert_subagent_mention(&token, &subagent);
                self.state.mentions.close();
            }
            MentionSelection::File(selected) => {
                let suffix = token.line_range_suffix().to_string();
                let selected_kind = selected.kind;
                if selected_kind == cersei_agent::RunReferenceKind::File
                    && suffix.is_empty()
                    && self.attach_selected_image(&token, &selected)
                {
                    self.state.mentions.close();
                    return;
                }

                self.state
                    .prompt
                    .insert_reference(&token, selected.path, selected_kind, &suffix);
                if matches!(selected_kind, cersei_agent::RunReferenceKind::Directory) {
                    self.refresh_mention_picker();
                } else {
                    self.state.mentions.close();
                }
            }
        }
    }

    fn attach_selected_image(
        &mut self,
        token: &crate::state::ReferenceToken,
        selected: &crate::file_reference::FileReferenceMatch,
    ) -> bool {
        let path = selected.root.join(&selected.path);
        if clipboard::validate_image_path(&path).is_err() {
            return false;
        }
        if self.state.prompt.image_count() >= MAX_PROMPT_IMAGES {
            self.state.set_status(format!(
                "Attach at most {MAX_PROMPT_IMAGES} images per message"
            ));
            return true;
        }
        let source = ImageSource::local_path(path.to_string_lossy(), Some(ImageDetail::High));
        if self
            .state
            .prompt
            .insert_image_at_token(token, source)
            .is_some()
        {
            self.state.view.dirty = true;
            self.state.set_status("Copied");
        }
        true
    }

    fn refresh_mention_picker(&mut self) {
        if self.state.is_shell_mode() {
            self.state.mentions.close();
            self.mention_file_search = None;
            return;
        }
        let Some(token) = self.state.prompt.active_reference_token() else {
            self.state.mentions.close();
            self.mention_file_search = None;
            return;
        };
        let skills = crate::skills::skill_catalog_for_session(&self.session_config).metas();
        let plan_mode = self.state.is_plan_mode();
        let subagents = self
            .subagents
            .types()
            .into_iter()
            .filter(|definition| !plan_mode || definition.plan_eligible)
            .map(|definition| {
                crate::file_reference::SubagentMention::new(definition.name, definition.description)
            })
            .collect();
        let query_changed =
            self.state
                .mentions
                .open_or_update_with_catalog(token.clone(), skills, subagents);
        if query_changed
            && self.state.mentions.mode().accepts_filesystem()
            && let Some(search) = self.mention_file_search_session()
        {
            search.update_query(&token.search_query);
        }
        self.state.request_redraw();
    }

    fn refresh_filesystem_mentions_for_active_mode(&mut self) {
        if !self.state.mentions.mode().accepts_filesystem() {
            self.state.request_redraw();
            return;
        }
        let Some(token) = self.state.mentions.active_token().cloned() else {
            self.state.request_redraw();
            return;
        };
        if let Some(search) = self.mention_file_search_session() {
            search.update_query(&token.search_query);
        }
        self.state.request_redraw();
    }

    fn mention_file_search_session(&mut self) -> Option<&FileReferenceSearchSession> {
        if self.mention_file_search.is_none() {
            let root = checked_search_root(&self.session_config.cwd).ok()?;
            let sender = self.events.sender();
            let notify = std::sync::Arc::new(move || {
                let _ = sender.send(Event::App(AppEvent::MentionSearchUpdated));
            });
            self.mention_file_search = Some(FileReferenceSearchSession::new(root, notify));
        }
        self.mention_file_search.as_ref()
    }

    fn handle_prompt_backtab(&mut self) {
        if !self.state.view.is_streaming {
            self.disarm_quit();
            if self.state.is_shell_mode() {
                self.set_input_mode(InputMode::Chat);
                self.state.clear_input();
            } else {
                self.toggle_plan_mode();
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DispatchState {
    activity: Activity,
    text: PromptText,
    history: HistoryAccess,
    mode: InputMode,
    can_move_up: bool,
    can_move_down: bool,
}

impl DispatchState {
    fn from_app_state(state: &AppState) -> Self {
        let history = if state.is_browsing_input_history() {
            HistoryAccess::Browsing
        } else if state.can_browse_input_history() {
            HistoryAccess::Available
        } else {
            HistoryAccess::Unavailable
        };

        let activity = if state.view.is_cancelling_stream() {
            Activity::Cancelling
        } else if state.view.is_streaming {
            Activity::Streaming
        } else {
            Activity::Idle
        };

        Self {
            activity,
            text: if state.input_is_empty() {
                PromptText::Empty
            } else {
                PromptText::Present
            },
            history,
            mode: state.input_mode(),
            can_move_up: state.prompt.edit_moves_cursor(TextEdit::plain_up()),
            can_move_down: state.prompt.edit_moves_cursor(TextEdit::plain_down()),
        }
    }

    const fn prompt_is_empty(self) -> bool {
        matches!(self.text, PromptText::Empty)
    }

    const fn prompt_has_text(self) -> bool {
        matches!(self.text, PromptText::Present)
    }

    const fn is_shell_mode(self) -> bool {
        matches!(self.mode, InputMode::Shell)
    }

    const fn is_idle(self) -> bool {
        matches!(self.activity, Activity::Idle)
    }

    const fn can_exit_mode(self) -> bool {
        self.is_idle() && self.prompt_is_empty() && !matches!(self.mode, InputMode::Chat)
    }

    const fn can_browse_history(self) -> bool {
        matches!(
            self.history,
            HistoryAccess::Available | HistoryAccess::Browsing
        )
    }

    const fn is_browsing_history(self) -> bool {
        matches!(self.history, HistoryAccess::Browsing)
    }

    const fn scrolls_with_line_navigation(self) -> bool {
        matches!(self.activity, Activity::Streaming | Activity::Cancelling)
            || self.prompt_is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Activity {
    Idle,
    Cancelling,
    Streaming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptText {
    Empty,
    Present,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HistoryAccess {
    Unavailable,
    Available,
    Browsing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effect {
    ApplyEdit(TextEdit),
    ArmQuit,
    BackTab,
    CancelStream,
    ClearInput,
    DisarmQuit,
    EnterShellMode,
    ExitInputMode,
    HistoryNext,
    HistoryPrevious,
    Ignore,
    InsertNewline,
    OpenCommandMenu,

    PasteClipboard,

    OpenLatestTranscript,
    ScrollDown(u16),
    ScrollToBottom,
    ScrollToTop,
    ScrollUp(u16),
    Submit,
}

fn prompt_effect(state: DispatchState, action: PromptInputAction) -> Effect {
    match action {
        PromptInputAction::OpenCommandMenu => command_menu_effect(state),
        PromptInputAction::EnterShellMode => shell_mode_effect(state),
        PromptInputAction::Interrupt if state.prompt_has_text() => Effect::ClearInput,
        PromptInputAction::Back | PromptInputAction::Interrupt
            if matches!(state.activity, Activity::Cancelling | Activity::Streaming) =>
        {
            Effect::CancelStream
        }
        PromptInputAction::Back if state.can_exit_mode() => Effect::ExitInputMode,
        PromptInputAction::EditText(edit) if state.can_exit_mode() && edit.is_backspace() => {
            Effect::ExitInputMode
        }
        PromptInputAction::Interrupt if state.prompt_is_empty() => Effect::ArmQuit,
        PromptInputAction::ClearInput => Effect::ClearInput,
        PromptInputAction::OpenLatestTranscript => Effect::OpenLatestTranscript,

        PromptInputAction::PasteClipboard => Effect::PasteClipboard,

        PromptInputAction::InsertNewline => Effect::InsertNewline,
        PromptInputAction::Submit => Effect::Submit,
        PromptInputAction::Previous if state.can_move_up => Effect::ApplyEdit(TextEdit::plain_up()),
        PromptInputAction::Next if state.can_move_down => Effect::ApplyEdit(TextEdit::plain_down()),
        PromptInputAction::Previous if state.can_browse_history() => Effect::HistoryPrevious,
        PromptInputAction::Next if state.is_browsing_history() => Effect::HistoryNext,
        PromptInputAction::Previous if state.prompt_has_text() => {
            Effect::ApplyEdit(TextEdit::plain_up())
        }
        PromptInputAction::Next if state.prompt_has_text() => {
            Effect::ApplyEdit(TextEdit::plain_down())
        }
        PromptInputAction::Previous if state.scrolls_with_line_navigation() => Effect::ScrollUp(1),
        PromptInputAction::Next if state.scrolls_with_line_navigation() => Effect::ScrollDown(1),
        PromptInputAction::PageUp => Effect::ScrollUp(10),
        PromptInputAction::PageDown => Effect::ScrollDown(10),
        PromptInputAction::Home => Effect::ScrollToTop,
        PromptInputAction::End => Effect::ScrollToBottom,
        PromptInputAction::BackTab => Effect::BackTab,
        PromptInputAction::EditText(edit) => Effect::ApplyEdit(edit),
        PromptInputAction::Back => Effect::DisarmQuit,
        _ => Effect::Ignore,
    }
}

fn command_menu_effect(state: DispatchState) -> Effect {
    if !state.is_idle() {
        return Effect::ApplyEdit(TextEdit::plain_char('/'));
    }
    if state.prompt_is_empty() {
        Effect::OpenCommandMenu
    } else {
        Effect::ApplyEdit(TextEdit::plain_char('/'))
    }
}

fn shell_mode_effect(state: DispatchState) -> Effect {
    if !state.is_idle() {
        return Effect::Ignore;
    }
    if state.prompt_is_empty() && !state.is_shell_mode() {
        Effect::EnterShellMode
    } else {
        Effect::ApplyEdit(TextEdit::plain_char('!'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn state(
        activity: Activity,
        text: PromptText,
        history: HistoryAccess,
        mode: InputMode,
    ) -> DispatchState {
        DispatchState {
            activity,
            text,
            history,
            mode,
            can_move_up: false,
            can_move_down: false,
        }
    }

    const fn idle_empty() -> DispatchState {
        state(
            Activity::Idle,
            PromptText::Empty,
            HistoryAccess::Unavailable,
            InputMode::Chat,
        )
    }

    const fn idle_with_text() -> DispatchState {
        state(
            Activity::Idle,
            PromptText::Present,
            HistoryAccess::Unavailable,
            InputMode::Chat,
        )
    }

    const fn streaming_empty() -> DispatchState {
        state(
            Activity::Streaming,
            PromptText::Empty,
            HistoryAccess::Unavailable,
            InputMode::Chat,
        )
    }

    #[test]
    fn command_menu_only_opens_from_empty_editable_prompt() {
        assert_eq!(
            prompt_effect(idle_empty(), PromptInputAction::OpenCommandMenu),
            Effect::OpenCommandMenu
        );
        assert_eq!(
            prompt_effect(idle_with_text(), PromptInputAction::OpenCommandMenu),
            Effect::ApplyEdit(TextEdit::plain_char('/'))
        );
        assert_eq!(
            prompt_effect(streaming_empty(), PromptInputAction::OpenCommandMenu),
            Effect::ApplyEdit(TextEdit::plain_char('/'))
        );
    }

    #[test]
    fn shell_mode_enters_only_from_empty_non_shell_prompt() {
        assert_eq!(
            prompt_effect(idle_empty(), PromptInputAction::EnterShellMode),
            Effect::EnterShellMode
        );
        assert_eq!(
            prompt_effect(idle_with_text(), PromptInputAction::EnterShellMode),
            Effect::ApplyEdit(TextEdit::plain_char('!'))
        );
        assert_eq!(
            prompt_effect(
                state(
                    Activity::Idle,
                    PromptText::Empty,
                    HistoryAccess::Unavailable,
                    InputMode::Shell,
                ),
                PromptInputAction::EnterShellMode,
            ),
            Effect::ApplyEdit(TextEdit::plain_char('!'))
        );
        assert_eq!(
            prompt_effect(streaming_empty(), PromptInputAction::EnterShellMode),
            Effect::Ignore
        );
    }

    #[test]
    fn streaming_back_and_interrupt_cancel_but_clear_input_still_clears() {
        assert_eq!(
            prompt_effect(streaming_empty(), PromptInputAction::Back),
            Effect::CancelStream
        );
        assert_eq!(
            prompt_effect(streaming_empty(), PromptInputAction::Interrupt),
            Effect::CancelStream
        );

        assert_eq!(
            prompt_effect(
                state(
                    Activity::Streaming,
                    PromptText::Present,
                    HistoryAccess::Unavailable,
                    InputMode::Chat,
                ),
                PromptInputAction::Interrupt,
            ),
            Effect::ClearInput
        );
        assert_eq!(
            prompt_effect(streaming_empty(), PromptInputAction::ClearInput),
            Effect::ClearInput
        );
    }

    #[test]
    fn empty_back_and_backspace_exit_shell_or_plan_mode() {
        for mode in [InputMode::Shell, InputMode::Plan] {
            let state = state(
                Activity::Idle,
                PromptText::Empty,
                HistoryAccess::Unavailable,
                mode,
            );

            assert_eq!(
                prompt_effect(state, PromptInputAction::Back),
                Effect::ExitInputMode
            );
            assert_eq!(
                prompt_effect(state, PromptInputAction::EditText(TextEdit::backspace()),),
                Effect::ExitInputMode
            );
        }
    }

    #[test]
    fn history_navigation_precedes_transcript_scroll() {
        assert_eq!(
            prompt_effect(
                state(
                    Activity::Idle,
                    PromptText::Empty,
                    HistoryAccess::Available,
                    InputMode::Chat,
                ),
                PromptInputAction::Previous,
            ),
            Effect::HistoryPrevious
        );
        assert_eq!(
            prompt_effect(
                state(
                    Activity::Idle,
                    PromptText::Present,
                    HistoryAccess::Browsing,
                    InputMode::Chat,
                ),
                PromptInputAction::Next,
            ),
            Effect::HistoryNext
        );
        assert_eq!(
            prompt_effect(idle_empty(), PromptInputAction::Previous),
            Effect::ScrollUp(1)
        );
        assert_eq!(
            prompt_effect(idle_with_text(), PromptInputAction::Previous),
            Effect::ApplyEdit(TextEdit::plain_up())
        );
        assert_eq!(
            prompt_effect(idle_with_text(), PromptInputAction::Next),
            Effect::ApplyEdit(TextEdit::plain_down())
        );
    }

    #[test]
    fn multiline_cursor_navigation_precedes_history_navigation() {
        let mut state = state(
            Activity::Idle,
            PromptText::Present,
            HistoryAccess::Browsing,
            InputMode::Chat,
        );
        state.can_move_up = true;

        assert_eq!(
            prompt_effect(state, PromptInputAction::Previous),
            Effect::ApplyEdit(TextEdit::plain_up())
        );

        state.can_move_up = false;
        assert_eq!(
            prompt_effect(state, PromptInputAction::Previous),
            Effect::HistoryPrevious
        );
    }

    #[test]
    fn prompt_edits_and_submit_are_allowed_while_streaming() {
        assert_eq!(
            prompt_effect(streaming_empty(), PromptInputAction::Submit),
            Effect::Submit
        );
        assert_eq!(
            prompt_effect(
                streaming_empty(),
                PromptInputAction::EditText(TextEdit::plain_char('x')),
            ),
            Effect::ApplyEdit(TextEdit::plain_char('x'))
        );
    }
}
