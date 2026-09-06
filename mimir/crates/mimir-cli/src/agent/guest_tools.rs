use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use mimir_agent::ToolInvocationBroker;
use mimir_plugin::{
    GuestAgentInterceptorCallback, GuestInterceptor, ToolCatalogDescriptor, ToolCatalogMutation,
    ToolCatalogService, agent_types as wit,
};
use mimir_runtime::UseGate;
use mimir_tools::{
    PermissionLevel, PinnedTool, Tool, ToolCatalog, ToolContext, ToolContract, ToolResult,
    ToolUseScope,
    tool_presentation::{ToolDisplayKind, ToolPresentation},
};
use serde_json::Value;

use super::guest_interception_codec::{
    json_from_wit, json_to_wit, tool_result_from_wit, tool_result_to_wit,
};

/// Bridges guest descriptors and callbacks into the session's authoritative catalog.
pub(crate) fn service(catalog: ToolCatalog) -> ToolCatalogService {
    ToolCatalogService::new(
        catalog,
        move |mutation: ToolCatalogMutation, guest, gate, publication| {
            let predecessor = Arc::clone(&mutation.predecessor);
            let tool = Arc::new(GuestTool::new(
                mutation.callback,
                mutation.descriptor,
                guest,
                gate,
                publication,
                predecessor.clone(),
            )?);
            Ok((tool, predecessor))
        },
        move |tool: PinnedTool, input, context| async move {
            let input = json_from_wit(input)?;
            let broker = context
                .extensions
                .get::<ToolInvocationBroker>()
                .ok_or_else(|| "tool invocation broker is unavailable".to_string())?;
            let result = broker.invoke(tool, input, context).await;
            tool_result_to_wit(&result)
        },
    )
}

struct GuestTool {
    callback: GuestAgentInterceptorCallback,
    contract: ToolContract,
    permission_level: PermissionLevel,
    use_scope: ToolUseScope,
    presentation: ToolPresentation,
    guest: GuestInterceptor,
    gate: UseGate,
    publication: Arc<AtomicBool>,
    predecessor: Arc<Mutex<Option<PinnedTool>>>,
}

impl GuestTool {
    fn new(
        callback: GuestAgentInterceptorCallback,
        descriptor: ToolCatalogDescriptor,
        guest: GuestInterceptor,
        gate: UseGate,
        publication: Arc<AtomicBool>,
        predecessor: Arc<Mutex<Option<PinnedTool>>>,
    ) -> Result<Self, String> {
        let schema = json_from_wit(descriptor.input_schema)?;
        let presentation = serde_json::from_value(json_from_wit(descriptor.presentation)?)
            .map_err(|error| format!("invalid guest tool presentation: {error}"))?;
        Ok(Self {
            callback,
            contract: ToolContract {
                name: descriptor.name,
                summary: descriptor.summary,
                usage: descriptor.usage,
                schema,
                examples: descriptor.examples,
                recovery: descriptor.recovery,
            },
            permission_level: match descriptor.permission_level {
                mimir_plugin::tool_catalog::PermissionLevel::None => PermissionLevel::None,
                mimir_plugin::tool_catalog::PermissionLevel::ReadOnly => PermissionLevel::ReadOnly,
                mimir_plugin::tool_catalog::PermissionLevel::Write => PermissionLevel::Write,
                mimir_plugin::tool_catalog::PermissionLevel::Execute => PermissionLevel::Execute,
            },
            use_scope: match descriptor.use_scope {
                mimir_plugin::tool_catalog::UseScope::AllModes => ToolUseScope::AllModes,
                mimir_plugin::tool_catalog::UseScope::PlanOnly => ToolUseScope::PlanOnly,
                mimir_plugin::tool_catalog::UseScope::GoalOnly => ToolUseScope::GoalOnly,
            },
            presentation,
            guest,
            gate,
            publication,
            predecessor,
        })
    }
}

#[async_trait]
impl Tool for GuestTool {
    fn name(&self) -> &str {
        &self.contract.name
    }

    fn display_kind(&self) -> ToolDisplayKind {
        self.presentation.display_kind
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        self.presentation.clone()
    }

    fn input_schema(&self) -> Value {
        self.contract.schema.clone()
    }

    fn permission_level(&self) -> PermissionLevel {
        self.permission_level
    }

    fn use_scope(&self) -> ToolUseScope {
        self.use_scope
    }

    fn is_available(&self) -> bool {
        self.gate.is_accepting() && self.publication.load(Ordering::Acquire)
    }

    fn contract(&self) -> ToolContract {
        self.contract.clone()
    }

    async fn execute(&self, input: Value, context: &ToolContext) -> ToolResult {
        if !self.publication.load(Ordering::Acquire) {
            return ToolResult::error("Guest tool activation is not published");
        }
        let predecessor = self
            .predecessor
            .lock()
            .expect("guest predecessor pin mutex poisoned")
            .clone();
        let Ok(_lease) = self.gate.acquire() else {
            return ToolResult::error("Guest tool activation is retiring");
        };
        let execution = wit::ToolExecution {
            tool_call_id: context
                .tool_call_id
                .clone()
                .unwrap_or_else(|| "guest-tool".to_string()),
            tool_name: self.name().to_string(),
            input: match json_to_wit(&input) {
                Ok(input) => input,
                Err(error) => return ToolResult::error(error),
            },
        };
        let invocation_cancel = context.cancel_token.child_token();
        let mut callback_context = context.clone();
        callback_context.cancel_token = invocation_cancel.clone();

        callback_context.extensions = callback_context.extensions.fork();
        if let Some(predecessor) = predecessor {
            callback_context.extensions.insert(predecessor);
        }
        let invocation =
            self.guest
                .execute_contributed_tool(self.callback, execution, callback_context);
        tokio::pin!(invocation);
        let outcome = tokio::select! {
            biased;
            outcome = &mut invocation => outcome,
            () = self.gate.closed() => {
                invocation_cancel.cancel();
                Err("Guest tool activation is retiring".to_string())
            }
        };
        match outcome.and_then(tool_result_from_wit) {
            Ok(result) => result,
            Err(error) => ToolResult::error(error),
        }
    }
}
