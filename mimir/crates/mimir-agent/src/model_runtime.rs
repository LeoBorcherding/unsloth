//! Catalog-backed model metadata and execution shared by agent inference lanes.

use mimir_provider::{
    CompletionRequest, CompletionStream, ProviderCapabilities,
    catalog::{CatalogModel, InvocationContext, ModelProviderCatalog},
};
use mimir_types::{MimirError, Result};

#[cfg(test)]
mod catalog_tests;

/// Session model execution boundary. A descriptor and its execution generation are
/// always resolved together and inference never falls back to another provider.
#[derive(Clone)]
pub(crate) struct ModelRuntime {
    catalog: ModelProviderCatalog,
}

impl ModelRuntime {
    pub(crate) fn new(catalog: ModelProviderCatalog) -> Self {
        Self { catalog }
    }

    pub(crate) fn resolve(&self, qualified_model: &str) -> Result<CatalogModel> {
        self.catalog.model(qualified_model).ok_or_else(|| {
            MimirError::Provider(format!(
                "model `{qualified_model}` is unavailable; use a qualified provider/model identity"
            ))
        })
    }

    pub(crate) fn context_window(&self, qualified_model: &str) -> u64 {
        self.catalog
            .model(qualified_model)
            .and_then(|model| model.model.context_window)
            .unwrap_or_default()
    }

    pub(crate) fn capabilities(&self, qualified_model: &str) -> ProviderCapabilities {
        self.catalog
            .model(qualified_model)
            .map_or_else(ProviderCapabilities::default, |model| {
                model.model.capabilities
            })
    }

    pub(crate) async fn complete_exact(
        &self,
        selection: &CatalogModel,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> Result<CompletionStream> {
        self.catalog
            .infer_exact(
                &selection.id,
                selection.generation,
                selection.revision,
                request,
                context,
            )
            .await
    }
}
