use crate::state::{
    InputSurface, OverlayInputAction, PlanControlFocus, TextEdit, TextEditKey, TextEditModifiers,
};
use ratatui::termina::event::{KeyCode, KeyEvent, Modifiers as KeyModifiers};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UiAction {
    Global(GlobalAction),
    Overlay(OverlayInputAction),
    UserRequest(UserRequestInputAction),
    PlanReview(PlanReviewInputAction),
    PlanView(PlanViewInputAction),
    TranscriptExpansion(TranscriptExpansionInputAction),
    Prompt(PromptInputAction),
    Ignore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlobalAction {
    OpenCommands,
    InterruptOrQuit,
    TogglePlanView,
    ToggleDetails,
    ToggleWarnings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UserRequestInputAction {
    AddNotes,
    Back,
    Digit(char),
    EditText(TextEdit),
    InsertNewline,
    Interrupt,
    Next,
    Previous,
    Submit,
    ToggleHighlighted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanReviewInputAction {
    Activate,
    FocusActions,
    FocusPrompt,
    Next,
    NextOrFocusPrompt,
    Previous,
    Select(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanViewInputAction {
    End,
    FocusActions,
    FocusPrompt,
    Home,
    MoveLeft,
    MoveRight,
    Next,
    PageDown,
    PageUp,
    Previous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TranscriptExpansionInputAction {
    Back,
    BackTab,
    End,
    Home,
    Interrupt,
    Next,
    PageDown,
    PageUp,
    Previous,
    ShowFullTranscript,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptInputAction {
    Back,
    BackTab,
    ClearInput,
    EditText(TextEdit),
    End,
    EnterShellMode,
    Home,
    InsertNewline,
    Interrupt,
    Next,
    OpenCommandMenu,
    OpenLatestTranscript,
    OpenKeymaps,

    PasteClipboard,
    PageDown,
    PageUp,
    Previous,
    Submit,
    Queue,
    EditQueued,
}

fn ctrl_c_is_global(surface: InputSurface, key_event: KeyEvent) -> bool {
    if !key_event.modifiers.contains(KeyModifiers::CONTROL)
        || !matches!(key_event.code, KeyCode::Char('c' | 'C'))
    {
        return false;
    }

    !matches!(
        surface,
        InputSurface::Prompt
            | InputSurface::UserRequest
            | InputSurface::PlanReview { .. }
            | InputSurface::PlanView {
                controls_visible: true,
                ..
            }
    )
}

fn paste_shortcut_is_prompt_action(surface: InputSurface, key_event: KeyEvent) -> bool {
    if !key_event.modifiers.contains(KeyModifiers::CONTROL)
        || !matches!(key_event.code, KeyCode::Char('v' | 'V'))
    {
        return false;
    }

    matches!(
        surface,
        InputSurface::Prompt
            | InputSurface::UserRequest
            | InputSurface::PlanReview { .. }
            | InputSurface::PlanView {
                controls_visible: true,
                ..
            }
            | InputSurface::TreeOverlay
            | InputSurface::CommandMenu
    )
}

impl UiAction {
    pub(crate) fn from_key(surface: InputSurface, key_event: KeyEvent) -> Self {
        if ctrl_c_is_global(surface, key_event) {
            return Self::Global(GlobalAction::InterruptOrQuit);
        }

        if paste_shortcut_is_prompt_action(surface, key_event) {
            return Self::Prompt(PromptInputAction::PasteClipboard);
        }

        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('k' | 'K'))
        {
            return Self::Global(GlobalAction::OpenCommands);
        }

        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('p' | 'P'))
        {
            return Self::Global(GlobalAction::TogglePlanView);
        }

        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('o' | 'O'))
        {
            return Self::Global(GlobalAction::ToggleDetails);
        }

        if key_event.code == KeyCode::Function(2) {
            return Self::Global(GlobalAction::ToggleWarnings);
        }

        match surface {
            InputSurface::Overlay | InputSurface::CommandMenu => overlay_action(key_event),
            InputSurface::UserRequest => user_request_action(key_event),
            InputSurface::TreeOverlay => tree_overlay_action(key_event),
            InputSurface::PlanReview {
                plan_view_open,
                prompt_empty,
                focus,
            } => plan_review_action(key_event, plan_view_open, prompt_empty, focus),
            InputSurface::PlanView {
                prompt_empty,
                focus,
                controls_visible,
            } => plan_view_action(key_event, prompt_empty, focus, controls_visible),
            InputSurface::TranscriptExpansion => transcript_expansion_action(key_event),
            InputSurface::Prompt => prompt_action(key_event),
        }
    }
}

fn tree_overlay_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => OverlayInputAction::Back,
        KeyCode::Up => OverlayInputAction::Previous,
        KeyCode::Down => OverlayInputAction::Next,
        KeyCode::Tab => OverlayInputAction::Tab,
        KeyCode::BackTab => OverlayInputAction::BackTab,
        KeyCode::Left => OverlayInputAction::MoveLeft,
        KeyCode::Right => OverlayInputAction::MoveRight,
        KeyCode::PageUp => OverlayInputAction::PageUp,
        KeyCode::PageDown => OverlayInputAction::PageDown,
        KeyCode::Enter if key_event.modifiers.is_empty() => OverlayInputAction::Activate,
        _ => OverlayInputAction::EditText(text_edit(key_event)),
    };
    UiAction::Overlay(action)
}

fn user_request_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        _ if is_newline_key(key_event) => UserRequestInputAction::InsertNewline,
        KeyCode::Enter => UserRequestInputAction::Submit,
        KeyCode::Tab => UserRequestInputAction::AddNotes,
        KeyCode::Escape => UserRequestInputAction::Back,
        KeyCode::Char('c' | 'C') if key_event.modifiers.contains(KeyModifiers::CONTROL) => {
            UserRequestInputAction::Interrupt
        }
        KeyCode::Char(' ') => UserRequestInputAction::ToggleHighlighted,
        KeyCode::Char(ch) if ch.is_ascii_digit() && ch != '0' => UserRequestInputAction::Digit(ch),
        KeyCode::Down => UserRequestInputAction::Next,
        KeyCode::Up => UserRequestInputAction::Previous,
        _ => UserRequestInputAction::EditText(text_edit(key_event)),
    };
    UiAction::UserRequest(action)
}

fn overlay_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => OverlayInputAction::Back,
        KeyCode::Up => OverlayInputAction::Previous,
        KeyCode::Down => OverlayInputAction::Next,
        KeyCode::Tab => OverlayInputAction::Tab,
        KeyCode::BackTab => OverlayInputAction::BackTab,
        KeyCode::Left => OverlayInputAction::MoveLeft,
        KeyCode::Right => OverlayInputAction::MoveRight,

        KeyCode::PageUp => OverlayInputAction::PageUp,
        KeyCode::PageDown => OverlayInputAction::PageDown,
        KeyCode::Enter => OverlayInputAction::Activate,
        _ => OverlayInputAction::EditText(text_edit(key_event)),
    };
    UiAction::Overlay(action)
}

fn plan_review_action(
    key_event: KeyEvent,
    plan_view_open: bool,
    prompt_empty: bool,
    focus: PlanControlFocus,
) -> UiAction {
    if plan_view_open && let Some(action) = plan_view_review_action(key_event, prompt_empty) {
        return UiAction::PlanView(action);
    }

    match focus {
        PlanControlFocus::Actions if prompt_empty => {
            plan_review_actions_action(key_event, plan_view_open)
        }
        PlanControlFocus::Actions | PlanControlFocus::Prompt => {
            plan_review_prompt_action(key_event, prompt_empty)
        }
    }
}

fn plan_review_actions_action(key_event: KeyEvent, plan_view_open: bool) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => PlanReviewInputAction::FocusPrompt,
        KeyCode::Up => PlanReviewInputAction::Previous,
        KeyCode::Down => PlanReviewInputAction::NextOrFocusPrompt,
        KeyCode::BackTab if !plan_view_open => PlanReviewInputAction::Previous,
        KeyCode::Tab if !plan_view_open => PlanReviewInputAction::Next,
        KeyCode::Enter => PlanReviewInputAction::Activate,
        KeyCode::Char(ch) if ch.is_ascii_digit() && ch != '0' => {
            PlanReviewInputAction::Select(nonzero_digit_index(ch))
        }
        _ => return prompt_action(key_event),
    };
    UiAction::PlanReview(action)
}

fn plan_review_prompt_action(key_event: KeyEvent, prompt_empty: bool) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => Some(PlanReviewInputAction::FocusPrompt),
        KeyCode::Up | KeyCode::BackTab if prompt_empty => Some(PlanReviewInputAction::FocusActions),
        KeyCode::Enter if prompt_empty => Some(PlanReviewInputAction::Activate),
        _ => None,
    };
    if let Some(action) = action {
        return UiAction::PlanReview(action);
    }
    prompt_action(key_event)
}

fn plan_view_review_action(key_event: KeyEvent, prompt_empty: bool) -> Option<PlanViewInputAction> {
    let action = match key_event.code {
        KeyCode::Tab => PlanViewInputAction::MoveRight,
        KeyCode::Right if prompt_empty => PlanViewInputAction::MoveRight,
        KeyCode::BackTab => PlanViewInputAction::MoveLeft,
        KeyCode::Left if prompt_empty => PlanViewInputAction::MoveLeft,
        KeyCode::PageUp => PlanViewInputAction::PageUp,
        KeyCode::PageDown => PlanViewInputAction::PageDown,
        KeyCode::Home => PlanViewInputAction::Home,
        KeyCode::End => PlanViewInputAction::End,
        _ => return None,
    };
    Some(action)
}

fn plan_view_action(
    key_event: KeyEvent,
    prompt_empty: bool,
    focus: PlanControlFocus,
    controls_visible: bool,
) -> UiAction {
    if !controls_visible {
        return plan_view_navigation_action(key_event);
    }

    match focus {
        PlanControlFocus::Actions if prompt_empty => plan_view_actions_action(key_event),
        PlanControlFocus::Actions | PlanControlFocus::Prompt => {
            plan_view_prompt_action(key_event, prompt_empty)
        }
    }
}

fn plan_view_actions_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape | KeyCode::Down => PlanViewInputAction::FocusPrompt,
        KeyCode::Enter => return UiAction::Global(GlobalAction::TogglePlanView),
        KeyCode::Up => PlanViewInputAction::Previous,
        _ => match plan_view_review_action(key_event, true) {
            Some(action) => action,
            None => return prompt_action(key_event),
        },
    };
    UiAction::PlanView(action)
}

fn plan_view_prompt_action(key_event: KeyEvent, prompt_empty: bool) -> UiAction {
    let action = match key_event.code {
        KeyCode::Escape => Some(PlanViewInputAction::FocusPrompt),
        KeyCode::Up | KeyCode::BackTab if prompt_empty => Some(PlanViewInputAction::FocusActions),
        KeyCode::Down if prompt_empty => Some(PlanViewInputAction::Next),
        _ => plan_view_review_action(key_event, prompt_empty),
    };
    if let Some(action) = action {
        return UiAction::PlanView(action);
    }
    prompt_action(key_event)
}

fn plan_view_navigation_action(key_event: KeyEvent) -> UiAction {
    let action = match key_event.code {
        KeyCode::Tab | KeyCode::Right => PlanViewInputAction::MoveRight,
        KeyCode::BackTab | KeyCode::Left => PlanViewInputAction::MoveLeft,
        KeyCode::Up => PlanViewInputAction::Previous,
        KeyCode::Down => PlanViewInputAction::Next,
        KeyCode::PageUp => PlanViewInputAction::PageUp,
        KeyCode::PageDown => PlanViewInputAction::PageDown,
        KeyCode::Home => PlanViewInputAction::Home,
        KeyCode::End => PlanViewInputAction::End,
        _ => return UiAction::Ignore,
    };
    UiAction::PlanView(action)
}

pub(super) fn nonzero_digit_index(ch: char) -> usize {
    usize::try_from(ch.to_digit(10).unwrap_or(1).saturating_sub(1)).unwrap_or_default()
}

fn transcript_expansion_action(key_event: KeyEvent) -> UiAction {
    let action = match (key_event.modifiers, key_event.code) {
        (modifiers, KeyCode::Char('c' | 'C')) if modifiers.contains(KeyModifiers::CONTROL) => {
            TranscriptExpansionInputAction::Interrupt
        }
        (modifiers, KeyCode::Char('n' | 'N')) if modifiers.contains(KeyModifiers::CONTROL) => {
            TranscriptExpansionInputAction::ShowFullTranscript
        }
        (_, KeyCode::Escape) => TranscriptExpansionInputAction::Back,
        (_, KeyCode::BackTab) => TranscriptExpansionInputAction::BackTab,
        (_, KeyCode::Up) => TranscriptExpansionInputAction::Previous,
        (_, KeyCode::Down) => TranscriptExpansionInputAction::Next,
        (_, KeyCode::PageUp) => TranscriptExpansionInputAction::PageUp,
        (_, KeyCode::PageDown) => TranscriptExpansionInputAction::PageDown,
        (_, KeyCode::Home) => TranscriptExpansionInputAction::Home,
        (_, KeyCode::End) => TranscriptExpansionInputAction::End,
        _ => return UiAction::Ignore,
    };
    UiAction::TranscriptExpansion(action)
}

fn prompt_action(key_event: KeyEvent) -> UiAction {
    let action = match (key_event.modifiers, key_event.code) {
        (_, KeyCode::Char('/')) => PromptInputAction::OpenCommandMenu,
        (_, KeyCode::Char('!')) => PromptInputAction::EnterShellMode,
        (modifiers, KeyCode::Char('?'))
            if !modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            PromptInputAction::OpenKeymaps
        }
        (modifiers, KeyCode::Char('c' | 'C')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::Interrupt
        }
        (modifiers, KeyCode::Char('u' | 'U')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::ClearInput
        }
        (modifiers, KeyCode::Char('v' | 'V')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::PasteClipboard
        }

        (modifiers, KeyCode::Char('t' | 'T')) if modifiers.contains(KeyModifiers::CONTROL) => {
            PromptInputAction::OpenLatestTranscript
        }
        _ if is_newline_key(key_event) => PromptInputAction::InsertNewline,
        (_, KeyCode::Enter) => PromptInputAction::Submit,
        (modifiers, KeyCode::Tab) if modifiers.is_empty() => PromptInputAction::Queue,
        (modifiers, KeyCode::Left) if modifiers == KeyModifiers::SHIFT => {
            PromptInputAction::EditQueued
        }
        (modifiers, KeyCode::Up) if modifiers == KeyModifiers::ALT => PromptInputAction::EditQueued,
        (_, KeyCode::BackTab) => PromptInputAction::BackTab,
        (_, KeyCode::Escape) => PromptInputAction::Back,
        (_, KeyCode::Up) => PromptInputAction::Previous,
        (_, KeyCode::Down) => PromptInputAction::Next,
        (_, KeyCode::PageUp) => PromptInputAction::PageUp,
        (_, KeyCode::PageDown) => PromptInputAction::PageDown,
        (_, KeyCode::Home) => PromptInputAction::Home,
        (_, KeyCode::End) => PromptInputAction::End,
        _ => PromptInputAction::EditText(text_edit(key_event)),
    };
    UiAction::Prompt(action)
}

fn is_newline_key(key_event: KeyEvent) -> bool {
    (matches!(key_event.code, KeyCode::Enter)
        && (key_event.modifiers.contains(KeyModifiers::ALT)
            || key_event.modifiers.contains(KeyModifiers::SHIFT)))
        || (matches!(key_event.code, KeyCode::Char('j' | 'J'))
            && key_event.modifiers.contains(KeyModifiers::CONTROL))
}

fn text_edit(key_event: KeyEvent) -> TextEdit {
    TextEdit::new(
        text_edit_key_from_code(key_event.code),
        text_edit_modifiers(key_event.modifiers),
    )
}

const fn text_edit_modifiers(modifiers: KeyModifiers) -> TextEditModifiers {
    TextEditModifiers::new(
        modifiers.contains(KeyModifiers::CONTROL),
        modifiers.contains(KeyModifiers::ALT),
        modifiers.contains(KeyModifiers::SHIFT),
    )
}

const fn text_edit_key_from_code(code: KeyCode) -> TextEditKey {
    match code {
        KeyCode::Backspace => TextEditKey::Backspace,
        KeyCode::Enter => TextEditKey::Enter,
        KeyCode::Left => TextEditKey::Left,
        KeyCode::Right => TextEditKey::Right,
        KeyCode::Up => TextEditKey::Up,
        KeyCode::Down => TextEditKey::Down,
        KeyCode::Home => TextEditKey::Home,
        KeyCode::End => TextEditKey::End,
        KeyCode::PageUp => TextEditKey::PageUp,
        KeyCode::PageDown => TextEditKey::PageDown,
        KeyCode::Tab | KeyCode::BackTab => TextEditKey::Tab,
        KeyCode::Delete => TextEditKey::Delete,
        KeyCode::Function(number) => TextEditKey::F(number),
        KeyCode::Char(character) => TextEditKey::Char(character),
        KeyCode::Null
        | KeyCode::Escape
        | KeyCode::Insert
        | KeyCode::CapsLock
        | KeyCode::ScrollLock
        | KeyCode::NumLock
        | KeyCode::PrintScreen
        | KeyCode::Pause
        | KeyCode::Menu
        | KeyCode::KeypadBegin
        | KeyCode::Media(_)
        | KeyCode::Modifier(_) => TextEditKey::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn modified_key(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, modifiers)
    }

    #[test]
    fn ctrl_k_is_global_command_palette_action() {
        for surface in [InputSurface::Prompt, InputSurface::Overlay] {
            let action = UiAction::from_key(
                surface,
                modified_key(KeyCode::Char('k'), KeyModifiers::CONTROL),
            );
            assert_eq!(action, UiAction::Global(GlobalAction::OpenCommands));
        }
    }

    #[test]
    fn ctrl_p_is_global_plan_view_action() {
        let action = UiAction::from_key(
            InputSurface::Prompt,
            modified_key(KeyCode::Char('p'), KeyModifiers::CONTROL),
        );

        assert_eq!(action, UiAction::Global(GlobalAction::TogglePlanView));
    }

    #[test]
    fn ctrl_c_is_global_interrupt_or_quit_action() {
        for surface in [InputSurface::Overlay, InputSurface::TranscriptExpansion] {
            assert_eq!(
                UiAction::from_key(
                    surface,
                    modified_key(KeyCode::Char('c'), KeyModifiers::CONTROL),
                ),
                UiAction::Global(GlobalAction::InterruptOrQuit)
            );
        }
    }

    #[test]
    fn ctrl_o_toggles_thinking_on_every_surface() {
        for surface in [
            InputSurface::Prompt,
            InputSurface::TranscriptExpansion,
            InputSurface::Overlay,
        ] {
            assert_eq!(
                UiAction::from_key(
                    surface,
                    modified_key(KeyCode::Char('o'), KeyModifiers::CONTROL),
                ),
                UiAction::Global(GlobalAction::ToggleDetails)
            );
        }
    }

    #[test]
    fn f2_opens_warnings_on_every_surface() {
        for surface in [
            InputSurface::Prompt,
            InputSurface::TranscriptExpansion,
            InputSurface::Overlay,
        ] {
            assert_eq!(
                UiAction::from_key(surface, key(KeyCode::Function(2))),
                UiAction::Global(GlobalAction::ToggleWarnings)
            );
        }
    }

    #[test]
    fn ctrl_c_routes_to_prompt_interrupt_when_prompt_text_can_clear() {
        assert_eq!(
            UiAction::from_key(
                InputSurface::Prompt,
                modified_key(KeyCode::Char('c'), KeyModifiers::CONTROL),
            ),
            UiAction::Prompt(PromptInputAction::Interrupt)
        );

        assert_eq!(
            UiAction::from_key(
                InputSurface::PlanReview {
                    plan_view_open: false,
                    prompt_empty: false,
                    focus: PlanControlFocus::Prompt,
                },
                modified_key(KeyCode::Char('c'), KeyModifiers::CONTROL),
            ),
            UiAction::Prompt(PromptInputAction::Interrupt)
        );
    }

    #[test]
    fn prompt_newline_uses_alt_enter_shift_enter_or_ctrl_j() {
        let surface = InputSurface::Prompt;

        for key_event in [
            modified_key(KeyCode::Enter, KeyModifiers::ALT),
            modified_key(KeyCode::Enter, KeyModifiers::SHIFT),
            modified_key(KeyCode::Char('j'), KeyModifiers::CONTROL),
        ] {
            assert_eq!(
                UiAction::from_key(surface, key_event),
                UiAction::Prompt(PromptInputAction::InsertNewline)
            );
        }
        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Enter)),
            UiAction::Prompt(PromptInputAction::Submit)
        );
    }

    #[test]
    fn ctrl_v_and_ctrl_alt_v_attach_clipboard_images() {
        assert_eq!(
            UiAction::from_key(
                InputSurface::Prompt,
                modified_key(KeyCode::Char('v'), KeyModifiers::CONTROL)
            ),
            UiAction::Prompt(PromptInputAction::PasteClipboard)
        );
        assert_eq!(
            UiAction::from_key(
                InputSurface::Prompt,
                modified_key(KeyCode::Char('V'), KeyModifiers::CONTROL)
            ),
            UiAction::Prompt(PromptInputAction::PasteClipboard)
        );
        assert_eq!(
            UiAction::from_key(
                InputSurface::Prompt,
                modified_key(
                    KeyCode::Char('v'),
                    KeyModifiers::CONTROL | KeyModifiers::ALT
                )
            ),
            UiAction::Prompt(PromptInputAction::PasteClipboard)
        );
        assert_eq!(
            UiAction::from_key(
                InputSurface::Prompt,
                modified_key(KeyCode::Char('v'), KeyModifiers::ALT)
            ),
            UiAction::Prompt(PromptInputAction::EditText(TextEdit::new(
                TextEditKey::Char('v'),
                TextEditModifiers::new(false, true, false),
            )))
        );
    }

    #[test]
    fn paste_shortcut_reaches_prompt_capable_surfaces() {
        for surface in [
            InputSurface::UserRequest,
            InputSurface::PlanReview {
                plan_view_open: false,
                prompt_empty: true,
                focus: PlanControlFocus::Actions,
            },
            InputSurface::PlanView {
                prompt_empty: true,
                focus: PlanControlFocus::Actions,
                controls_visible: true,
            },
            InputSurface::CommandMenu,
        ] {
            assert_eq!(
                UiAction::from_key(
                    surface,
                    modified_key(
                        KeyCode::Char('v'),
                        KeyModifiers::CONTROL | KeyModifiers::ALT
                    )
                ),
                UiAction::Prompt(PromptInputAction::PasteClipboard)
            );
        }
    }

    #[test]
    fn paste_shortcut_does_not_hijack_non_prompt_surfaces() {
        assert!(matches!(
            UiAction::from_key(
                InputSurface::Overlay,
                modified_key(
                    KeyCode::Char('v'),
                    KeyModifiers::CONTROL | KeyModifiers::ALT
                )
            ),
            UiAction::Overlay(_)
        ));
        assert_eq!(
            UiAction::from_key(
                InputSurface::TranscriptExpansion,
                modified_key(
                    KeyCode::Char('v'),
                    KeyModifiers::CONTROL | KeyModifiers::ALT
                )
            ),
            UiAction::Ignore
        );
        assert_eq!(
            UiAction::from_key(
                InputSurface::PlanView {
                    prompt_empty: true,
                    focus: PlanControlFocus::Actions,
                    controls_visible: false,
                },
                modified_key(
                    KeyCode::Char('v'),
                    KeyModifiers::CONTROL | KeyModifiers::ALT
                )
            ),
            UiAction::Ignore
        );
    }

    #[test]
    fn plan_view_distinguishes_tab_navigation_from_scroll() {
        let surface = InputSurface::PlanView {
            prompt_empty: true,
            focus: PlanControlFocus::Actions,
            controls_visible: false,
        };

        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Right)),
            UiAction::PlanView(PlanViewInputAction::MoveRight)
        );
        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Up)),
            UiAction::PlanView(PlanViewInputAction::Previous)
        );
    }

    #[test]
    fn plan_review_routes_arrows_by_focus() {
        let actions_surface = InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: true,
            focus: PlanControlFocus::Actions,
        };
        assert_eq!(
            UiAction::from_key(actions_surface, key(KeyCode::Down)),
            UiAction::PlanReview(PlanReviewInputAction::NextOrFocusPrompt)
        );
        assert_eq!(
            UiAction::from_key(actions_surface, key(KeyCode::Escape)),
            UiAction::PlanReview(PlanReviewInputAction::FocusPrompt)
        );

        let prompt_surface = InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: true,
            focus: PlanControlFocus::Prompt,
        };
        assert_eq!(
            UiAction::from_key(prompt_surface, key(KeyCode::Up)),
            UiAction::PlanReview(PlanReviewInputAction::FocusActions)
        );
    }

    #[test]
    fn plan_review_full_view_keeps_tab_navigation_for_tabs() {
        let surface = InputSurface::PlanReview {
            plan_view_open: true,
            prompt_empty: true,
            focus: PlanControlFocus::Actions,
        };

        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Tab)),
            UiAction::PlanView(PlanViewInputAction::MoveRight)
        );
        assert_eq!(
            UiAction::from_key(surface, key(KeyCode::Down)),
            UiAction::PlanReview(PlanReviewInputAction::NextOrFocusPrompt)
        );
    }

    #[test]
    fn plan_prompts_keep_left_and_right_for_cursor_navigation() {
        let left = UiAction::Prompt(PromptInputAction::EditText(TextEdit::new(
            TextEditKey::Left,
            TextEditModifiers::new(false, false, false),
        )));
        let right = UiAction::Prompt(PromptInputAction::EditText(TextEdit::new(
            TextEditKey::Right,
            TextEditModifiers::new(false, false, false),
        )));

        for surface in [
            InputSurface::PlanReview {
                plan_view_open: true,
                prompt_empty: false,
                focus: PlanControlFocus::Prompt,
            },
            InputSurface::PlanView {
                prompt_empty: false,
                focus: PlanControlFocus::Prompt,
                controls_visible: true,
            },
        ] {
            assert_eq!(UiAction::from_key(surface, key(KeyCode::Left)), left);
            assert_eq!(UiAction::from_key(surface, key(KeyCode::Right)), right);
            assert_eq!(
                UiAction::from_key(surface, key(KeyCode::Tab)),
                UiAction::PlanView(PlanViewInputAction::MoveRight)
            );
        }
    }

    #[test]
    fn plan_view_control_routes_focus_keys() {
        let actions_surface = InputSurface::PlanView {
            prompt_empty: true,
            focus: PlanControlFocus::Actions,
            controls_visible: true,
        };
        assert_eq!(
            UiAction::from_key(actions_surface, key(KeyCode::Down)),
            UiAction::PlanView(PlanViewInputAction::FocusPrompt)
        );
        assert_eq!(
            UiAction::from_key(actions_surface, key(KeyCode::Enter)),
            UiAction::Global(GlobalAction::TogglePlanView)
        );

        let prompt_surface = InputSurface::PlanView {
            prompt_empty: true,
            focus: PlanControlFocus::Prompt,
            controls_visible: true,
        };
        assert_eq!(
            UiAction::from_key(prompt_surface, key(KeyCode::Up)),
            UiAction::PlanView(PlanViewInputAction::FocusActions)
        );
    }

    #[test]
    fn transcript_expansion_keeps_interrupt_and_backtab_semantic() {
        assert_eq!(
            UiAction::from_key(InputSurface::TranscriptExpansion, key(KeyCode::BackTab)),
            UiAction::TranscriptExpansion(TranscriptExpansionInputAction::BackTab)
        );
    }

    #[test]
    fn command_menu_routes_regular_keys_like_overlay_but_keeps_local_escape() {
        assert_eq!(
            UiAction::from_key(InputSurface::CommandMenu, key(KeyCode::Escape)),
            UiAction::Overlay(OverlayInputAction::Back)
        );
        assert_eq!(
            UiAction::from_key(InputSurface::CommandMenu, key(KeyCode::Char('x'))),
            UiAction::Overlay(OverlayInputAction::EditText(TextEdit::plain_char('x')))
        );
    }

    #[test]
    fn overlay_backspace_is_text_edit() {
        assert_eq!(
            UiAction::from_key(InputSurface::Overlay, key(KeyCode::Backspace)),
            UiAction::Overlay(OverlayInputAction::EditText(TextEdit::new(
                TextEditKey::Backspace,
                TextEditModifiers::new(false, false, false),
            )))
        );
    }

    #[test]
    fn overlay_space_stays_text_edit_for_filter_overlays() {
        assert_eq!(
            UiAction::from_key(InputSurface::Overlay, key(KeyCode::Char(' '))),
            UiAction::Overlay(OverlayInputAction::EditText(TextEdit::plain_char(' ')))
        );
    }

    #[test]
    fn overlay_tab_keeps_distinct_section_navigation_semantics() {
        assert_eq!(
            UiAction::from_key(InputSurface::Overlay, key(KeyCode::Tab)),
            UiAction::Overlay(OverlayInputAction::Tab)
        );
        assert_eq!(
            UiAction::from_key(InputSurface::Overlay, key(KeyCode::Down)),
            UiAction::Overlay(OverlayInputAction::Next)
        );
    }
}
