//! Model host interface.

use super::{
    GuestStore, MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES, ModelTerminal, Ordering, Resource,
    agent_types, host_model_runtime,
};

impl host_model_runtime::Host for GuestStore {
    fn catalog(&mut self) -> Vec<host_model_runtime::Model> {
        self.activation()
            .model_runtime
            .as_ref()
            .expect("declared Model Runtime service is available")
            .catalog()
            .into_iter()
            .map(|model| host_model_runtime::Model {
                id: model.id,
                name: model.name,
                context_window: model.context_window,
                max_output_tokens: model.max_output_tokens,
                capabilities: host_model_runtime::Capabilities {
                    streaming: model.capabilities.streaming,
                    tool_use: model.capabilities.tool_use,
                    vision: model.capabilities.vision,
                    thinking: model.capabilities.thinking,
                    system_prompt: model.capabilities.system_prompt,
                    caching: model.capabilities.caching,
                },
            })
            .collect()
    }
}

impl host_model_runtime::HostWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    fn infer(
        mut access: wasmtime::component::Access<GuestStore>,
        call_context: super::CallContext,
        request: agent_types::ModelRequest,
    ) -> Result<host_model_runtime::Response, String> {
        let store = access.get();
        store
            .dropped_model_inferences
            .retain(|inference| !inference.is_finished());

        if store.model_inferences.len() >= MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES {
            return Err("Model Runtime inference resource limit reached".to_string());
        }
        let operation = store.call_context(&call_context)?.operation.clone();
        let activation = store.activation().clone();
        let service = activation
            .model_runtime
            .as_ref()
            .expect("declared Model Runtime service is available");
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let cancellation = tokio_util::sync::CancellationToken::default();
        let context = operation.model_call(&activation.activation_id, sequence, cancellation);
        let mut inference = service.infer(request, context, &activation.runtime)?;
        let rep = store.next_model_inference_rep;
        store.next_model_inference_rep = store
            .next_model_inference_rep
            .checked_add(1)
            .ok_or_else(|| "Model Runtime inference identity exhausted".to_string())?;
        let events = inference.take_events();
        let completion = inference.completion();
        store.model_inferences.insert(rep, inference);
        let events =
            wasmtime::component::StreamReader::new(&mut access, super::stream::Events(events))
                .map_err(|error| error.to_string())?;
        let completion = wasmtime::component::FutureReader::new(&mut access, async move {
            let outcome = completion.await;
            Ok::<_, wasmtime::Error>(host_model_runtime::Outcome {
                terminal: host_terminal(outcome.terminal),
                usage: outcome.usage,
            })
        })
        .map_err(|error| error.to_string())?;
        Ok(host_model_runtime::Response {
            inference: Resource::new_own(rep),
            events,
            completion,
        })
    }
}

impl host_model_runtime::HostInference for GuestStore {
    fn cancel(&mut self, inference: Resource<host_model_runtime::Inference>) {
        if let Some(inference) = self.model_inferences.get(&inference.rep()) {
            inference.cancel();
        }
    }

    fn drop(&mut self, inference: Resource<host_model_runtime::Inference>) -> wasmtime::Result<()> {
        let inference = self
            .model_inferences
            .remove(&inference.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown Model Runtime inference resource"))?;
        inference.cancel();
        self.dropped_model_inferences.push(inference);
        Ok(())
    }
}

fn host_terminal(terminal: ModelTerminal) -> host_model_runtime::Terminal {
    match terminal {
        ModelTerminal::End(reason) => host_model_runtime::Terminal::End(reason),
        ModelTerminal::Cancelled => host_model_runtime::Terminal::Cancelled,
        ModelTerminal::Deadline => host_model_runtime::Terminal::Deadline,
        ModelTerminal::Failed(failure) => host_model_runtime::Terminal::Failed(failure),
    }
}
