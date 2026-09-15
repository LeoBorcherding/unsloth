//! Catalog-backed model metadata and execution shared by agent inference lanes.

use mimir_provider::{
    CompletionRequest, CompletionStream, ProviderCapabilities,
    catalog::{CatalogModel, InvocationContext, ModelProviderCatalog, ProviderTerminal},
};
use mimir_types::{MimirError, ProviderFailure, Result, StreamEvent};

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
        let inference = self
            .catalog
            .infer_exact(
                &selection.id,
                selection.generation,
                selection.revision,
                request,
                context,
            )
            .await?;
        Ok(completion_stream(inference))
    }
}

fn completion_stream(mut inference: mimir_provider::catalog::CatalogInference) -> CompletionStream {
    let (sender, receiver) = tokio::sync::mpsc::channel(64);
    tokio::spawn(async move {
        loop {
            let event = tokio::select! {
                () = sender.closed() => return,
                event = inference.events.recv() => event,
            };
            let Some(event) = event else { break };
            if sender.send(event).await.is_err() {
                return;
            }
        }
        let terminal = tokio::select! {
            () = sender.closed() => return,
            terminal = &mut inference.outcome => terminal,
        };
        let failure = match terminal {
            Ok(Ok(ProviderTerminal::End(_))) => None,
            Ok(Ok(ProviderTerminal::Cancelled)) => Some(ProviderFailure::fatal(
                "provider request was cancelled",
                None,
            )),
            Ok(Ok(ProviderTerminal::Deadline)) => {
                let mut failure = ProviderFailure::fatal("provider request deadline expired", None);
                failure.diagnostic = mimir_types::FailureDiagnostic::Timeout;
                Some(failure)
            }
            Ok(
                Ok(ProviderTerminal::Failed(failure)) | Err(MimirError::ProviderStream { failure }),
            ) => Some(failure),
            Ok(Err(error)) => Some(ProviderFailure::from_error(&error)),
            Err(_) => Some(ProviderFailure::fatal(
                "provider ended without a terminal outcome",
                None,
            )),
        };
        if let Some(failure) = failure {
            let _ = sender.send(StreamEvent::Error { failure }).await;
        }
    });
    CompletionStream::new(receiver)
}
