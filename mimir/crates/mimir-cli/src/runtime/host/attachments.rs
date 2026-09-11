use super::{ActivationScope, Component, ComponentResult, ComponentSpec, async_trait};

pub(super) struct TuiAttachment {
    pub(super) broker: mimir_plugin::TuiBrokerService,
    pub(super) commands: crate::commands::HumanCommandRegistry,
}

#[async_trait]
impl Component for TuiAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::TUI_BROKER_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        for (descriptor, parse) in crate::commands::tui_commands() {
            let registry = self.commands.clone();
            scope
                .install(mimir_runtime::Effect::new(move |_| async move {
                    let owner = crate::commands::CommandOwner::native("mimir.tui-commands");
                    let command = registry.add(owner.clone(), descriptor, move |tail| {
                        let result = parse(tail).map(crate::commands::CommandOutcome::Native);
                        async move { result }
                    })?;
                    Ok(mimir_runtime::AppliedEffect::new((), move || async move {
                        registry.withdraw(&owner, command.generation()).await?;
                        Ok(())
                    }))
                }))
                .await?;
        }
        scope
            .provide(mimir_plugin::TUI_BROKER_SERVICE, self.broker.clone())
            .await?;
        Ok(())
    }
}

pub(super) struct AgentRuntimeAttachment(pub(super) mimir_plugin::AgentRuntimeService);

#[async_trait]
impl Component for AgentRuntimeAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::AGENT_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::AGENT_RUNTIME_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

pub(super) struct HumanCommandsAttachment(pub(super) mimir_plugin::HumanCommandsService);

#[async_trait]
impl Component for HumanCommandsAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::HUMAN_COMMANDS_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::HUMAN_COMMANDS_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

pub(super) struct ToolCatalogAttachment(pub(super) mimir_plugin::ToolCatalogService);

#[async_trait]
impl Component for ToolCatalogAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::TOOL_CATALOG_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::TOOL_CATALOG_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}
pub(super) struct ProviderCatalogAttachment(pub(super) mimir_plugin::ProviderCatalogService);

#[async_trait]
impl Component for ProviderCatalogAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::PROVIDER_CATALOG_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::PROVIDER_CATALOG_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

pub(super) struct ModelRuntimeAttachment(pub(super) mimir_plugin::ModelRuntimeService);

#[async_trait]
impl Component for ModelRuntimeAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::MODEL_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::MODEL_RUNTIME_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

pub(super) struct McpRuntimeAttachment(pub(super) mimir_plugin::McpRuntimeService);

#[async_trait]
impl Component for McpRuntimeAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::MCP_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::MCP_RUNTIME_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

pub(super) struct SessionControlAttachment(
    pub(super) mimir_plugin::session_control::SessionControlService,
);

#[async_trait]
impl Component for SessionControlAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::session_control::SESSION_CONTROL_SERVICE)
    }
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(
                mimir_plugin::session_control::SESSION_CONTROL_SERVICE,
                self.0.clone(),
            )
            .await?;
        Ok(())
    }
}

pub(super) struct UsageQueryAttachment(pub(super) mimir_plugin::UsageQueryService);

#[async_trait]
impl Component for UsageQueryAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::USAGE_QUERY_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::USAGE_QUERY_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}
