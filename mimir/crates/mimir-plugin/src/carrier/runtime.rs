//! Runtime host interface.

use super::{GuestStore, bindings};

impl bindings::mimir::plugin::plugin_runtime::Host for GuestStore {
    fn configuration(&mut self) -> String {
        self.configuration.clone()
    }

    fn current_operation(&mut self) -> bindings::mimir::plugin::plugin_runtime::Operation {
        let snapshot = self.operation_context().snapshot();
        bindings::mimir::plugin::plugin_runtime::Operation {
            frontend: match snapshot.frontend {
                crate::Frontend::Tui => bindings::mimir::plugin::plugin_runtime::Frontend::Tui,
                crate::Frontend::Headless => {
                    bindings::mimir::plugin::plugin_runtime::Frontend::Headless
                }
                crate::Frontend::Acp => bindings::mimir::plugin::plugin_runtime::Frontend::Acp,
            },
            session_id: snapshot.session_id,
            workspace_id: snapshot.workspace_id,
            operation_id: snapshot.operation_id,
            deadline_remaining_ms: snapshot.deadline_remaining_ms,
            cancelled: snapshot.cancelled,
        }
    }

    fn is_cancelled(&mut self) -> bool {
        self.operation_context().is_cancelled()
    }

    fn emit_diagnostic(
        &mut self,
        severity: bindings::mimir::plugin::plugin_runtime::Severity,
        code: String,
        message: String,
    ) {
        let severity = match severity {
            bindings::mimir::plugin::plugin_runtime::Severity::Info => {
                crate::DiagnosticSeverity::Info
            }
            bindings::mimir::plugin::plugin_runtime::Severity::Warning => {
                crate::DiagnosticSeverity::Warning
            }
            bindings::mimir::plugin::plugin_runtime::Severity::Error => {
                crate::DiagnosticSeverity::Error
            }
        };
        let context = self.operation_context().clone();
        self.activation()
            .diagnostics
            .as_ref()
            .expect("declared Plugin Runtime service is available")
            .emit(&context, severity, code, message);
    }

    fn request_revision(&mut self, reason: String) -> Result<(), String> {
        self.activation().revision.request(&reason)
    }
}
