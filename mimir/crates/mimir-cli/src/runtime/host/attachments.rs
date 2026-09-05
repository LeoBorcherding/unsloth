use super::{ActivationScope, Component, ComponentResult, ComponentSpec, async_trait};

pub(super) struct TuiAttachment(pub(super) mimir_plugin::TuiBrokerService);

#[async_trait]
impl Component for TuiAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::TUI_BROKER_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::TUI_BROKER_SERVICE, self.0.clone())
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
