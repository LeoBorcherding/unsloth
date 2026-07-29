#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InputMode {
    #[default]
    Chat,
    Plan,
    Shell,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputModeState {
    mode: InputMode,
    shell_return_mode: Option<InputMode>,
}

impl InputModeState {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mode: InputMode::Chat,
            shell_return_mode: None,
        }
    }

    #[must_use]
    pub const fn mode(&self) -> InputMode {
        self.mode
    }

    #[must_use]
    pub const fn is_shell(&self) -> bool {
        matches!(self.mode, InputMode::Shell)
    }

    #[must_use]
    pub const fn is_plan(&self) -> bool {
        matches!(self.mode, InputMode::Plan)
    }

    pub fn set(&mut self, mode: InputMode) {
        self.mode = mode;
        if !matches!(mode, InputMode::Shell) {
            self.shell_return_mode = None;
        }
    }

    #[must_use]
    pub fn toggle_plan(&mut self) -> InputMode {
        let mode = if self.is_plan() {
            InputMode::Chat
        } else {
            InputMode::Plan
        };
        self.set(mode);
        mode
    }

    #[must_use]
    pub fn enter_shell(&mut self) -> bool {
        if self.is_shell() {
            return false;
        }
        self.shell_return_mode = Some(self.mode);
        self.mode = InputMode::Shell;
        true
    }

    #[must_use]
    pub fn exit_shell(&mut self) -> bool {
        if !self.is_shell() {
            return false;
        }
        self.mode = self.shell_return_mode.take().unwrap_or(InputMode::Chat);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{InputMode, InputModeState};

    fn toggle_plan_switches_between_chat_and_plan() {
        let mut state = InputModeState::new();

        assert_eq!(state.toggle_plan(), InputMode::Plan);
        assert_eq!(state.mode(), InputMode::Plan);
        assert_eq!(state.toggle_plan(), InputMode::Chat);
        assert_eq!(state.mode(), InputMode::Chat);
    }

    fn shell_mode_returns_to_previous_mode() {
        let mut state = InputModeState::new();
        state.set(InputMode::Plan);

        assert!(state.enter_shell());
        assert_eq!(state.mode(), InputMode::Shell);
        assert!(state.exit_shell());
        assert_eq!(state.mode(), InputMode::Plan);
    }

    fn direct_non_shell_set_clears_shell_return_mode() {
        let mut state = InputModeState::new();
        state.set(InputMode::Plan);
        assert!(state.enter_shell());

        state.set(InputMode::Chat);

        assert!(!state.exit_shell());
        assert_eq!(state.mode(), InputMode::Chat);
    }

    #[test]
    fn input_mode_transition_table() {
        let cases: [(&str, fn()); 3] = [
            (
                "toggle_plan_switches_between_chat_and_plan",
                toggle_plan_switches_between_chat_and_plan,
            ),
            (
                "shell_mode_returns_to_previous_mode",
                shell_mode_returns_to_previous_mode,
            ),
            (
                "direct_non_shell_set_clears_shell_return_mode",
                direct_non_shell_set_clears_shell_return_mode,
            ),
        ];
        for (label, run) in cases {
            assert!(
                std::panic::catch_unwind(run).is_ok(),
                "input-mode-transition-table case `{label}` failed"
            );
        }
    }
}
