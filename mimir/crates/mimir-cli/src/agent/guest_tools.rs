use std::sync::Arc;

use async_trait::async_trait;
use mimir_agent::ToolInvocationBroker;
use mimir_plugin::{
    GuestInterceptor, ToolCatalogDescriptor, ToolCatalogRegistration, ToolCatalogService,
    agent_interception as wit,
};
use mimir_runtime::UseGate;
use mimir_tools::{
    PermissionLevel, Tool, ToolCatalog, ToolContext, ToolContract, ToolGeneration, ToolOwner,
    ToolResult, ToolUseScope,
    tool_presentation::{ToolDisplayKind, ToolPresentation},
};
use serde_json::Value;

use super::guest_interception_codec::{
    json_from_wit, json_to_wit, tool_result_from_wit, tool_result_to_wit,
};

/// Bridges guest descriptors and callbacks into the session's authoritative catalog.
pub(crate) fn service(catalog: ToolCatalog) -> ToolCatalogService {
    let registration_catalog = catalog.clone();
    ToolCatalogService::new(
        move |plugin_id, activation, handler_id, descriptor, expected, guest, gate| {
            let owner = ToolOwner::new(format!("mimir.plugin.{plugin_id}.{activation}"));
            let tool = Arc::new(GuestTool::new(handler_id, descriptor, guest, gate)?);
            let contribution = match expected {
                Some(expected) => registration_catalog.replace(
                    owner.clone(),
                    ToolGeneration::from_raw(expected),
                    tool,
                ),
                None => registration_catalog.add(owner.clone(), tool),
            }
            .map_err(|error| error.to_string())?;
            let generation = contribution.generation();
            let retirement_catalog = registration_catalog.clone();
            Ok(ToolCatalogRegistration::new(
                generation.get(),
                move || async move {
                    retirement_catalog
                        .withdraw(&owner, generation)
                        .await
                        .map_err(|error| error.to_string())
                },
            ))
        },
        move |name, input, context| async move {
            let input = json_from_wit(input)?;
            let broker = context
                .extensions
                .get::<ToolInvocationBroker>()
                .ok_or_else(|| "tool invocation broker is unavailable".to_string())?;
            let result = broker.invoke(name, input, context).await;
            tool_result_to_wit(&result)
        },
    )
}

struct GuestTool {
    handler_id: String,
    contract: ToolContract,
    permission_level: PermissionLevel,
    use_scope: ToolUseScope,
    presentation: ToolPresentation,
    guest: GuestInterceptor,
    gate: UseGate,
}

impl GuestTool {
    fn new(
        handler_id: String,
        descriptor: ToolCatalogDescriptor,
        guest: GuestInterceptor,
        gate: UseGate,
    ) -> Result<Self, String> {
        if handler_id.trim().is_empty() {
            return Err("guest tool handler ID cannot be empty".to_string());
        }
        let schema = json_from_wit(descriptor.input_schema)?;
        let presentation = serde_json::from_value(json_from_wit(descriptor.presentation)?)
            .map_err(|error| format!("invalid guest tool presentation: {error}"))?;
        Ok(Self {
            handler_id,
            contract: ToolContract {
                name: descriptor.name,
                summary: descriptor.summary,
                usage: descriptor.usage,
                schema,
                examples: descriptor.examples,
                recovery: descriptor.recovery,
            },
            permission_level: descriptor.permission_level,
            use_scope: descriptor.use_scope,
            presentation,
            guest,
            gate,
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
        self.gate.is_accepting()
    }

    fn contract(&self) -> ToolContract {
        self.contract.clone()
    }

    async fn execute(&self, input: Value, context: &ToolContext) -> ToolResult {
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
        let invocation = self.guest.execute_contributed_tool(
            self.handler_id.clone(),
            execution,
            callback_context,
        );
        tokio::pin!(invocation);
        let outcome = tokio::select! {
            biased;
            outcome = &mut invocation => outcome,
            () = self.gate.closed() => {
                invocation_cancel.cancel();
                self.guest.interrupt_call();
                invocation.await
            }
        };
        match outcome.and_then(tool_result_from_wit) {
            Ok(result) => result,
            Err(error) => ToolResult::error(error),
        }
    }
}
