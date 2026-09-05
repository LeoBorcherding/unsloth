//! Model host interface.

use super::{
    GuestStore, MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES, ModelInference, ModelPull, ModelTerminal,
    Ordering, Resource, agent_types, host_model_runtime,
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

    fn infer(
        &mut self,
        request: agent_types::ModelRequest,
    ) -> Result<Resource<host_model_runtime::Inference>, String> {
        self.dropped_model_inferences
            .retain(|inference| !inference.is_finished());

        if self.model_inferences.len() >= MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES {
            return Err("Model Runtime inference resource limit reached".to_string());
        }
        let operation = self.operation_context().clone();
        let activation = self.activation().clone();
        let service = activation
            .model_runtime
            .as_ref()
            .expect("declared Model Runtime service is available");
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let cancellation = crate::ModelCancellation::default();
        let context = operation.model_call(&activation.activation_id, sequence, cancellation);
        let inference = service.infer(request, context, &activation.runtime)?;
        let rep = self.next_model_inference_rep;
        self.next_model_inference_rep = self
            .next_model_inference_rep
            .checked_add(1)
            .ok_or_else(|| "Model Runtime inference identity exhausted".to_string())?;
        self.model_inferences.insert(rep, inference);
        Ok(Resource::new_own(rep))
    }
}

impl host_model_runtime::HostInference for GuestStore {
    fn pull(
        &mut self,
        inference: Resource<host_model_runtime::Inference>,
        limit: u32,
    ) -> Result<host_model_runtime::StreamPoll, String> {
        let inference = self
            .model_inferences
            .get(&inference.rep())
            .ok_or_else(|| "unknown Model Runtime inference resource".to_string())?;
        inference.pull(limit).map(host_model_pull)
    }

    fn cancel(&mut self, inference: Resource<host_model_runtime::Inference>) {
        if let Some(inference) = self.model_inferences.get(&inference.rep()) {
            inference.cancel();
        }
    }

    fn usage(
        &mut self,
        inference: Resource<host_model_runtime::Inference>,
    ) -> Option<agent_types::Usage> {
        self.model_inferences
            .get(&inference.rep())
            .and_then(ModelInference::usage)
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

fn host_model_pull(pull: ModelPull) -> host_model_runtime::StreamPoll {
    match pull {
        ModelPull::Pending => host_model_runtime::StreamPoll::Pending,
        ModelPull::Events(events) => host_model_runtime::StreamPoll::Events(events),
        ModelPull::Terminal(terminal) => host_model_runtime::StreamPoll::Terminal(match terminal {
            ModelTerminal::End(reason) => host_model_runtime::Terminal::End(reason),
            ModelTerminal::Cancelled => host_model_runtime::Terminal::Cancelled,
            ModelTerminal::Deadline => host_model_runtime::Terminal::Deadline,
            ModelTerminal::Lagged => host_model_runtime::Terminal::Lagged,
            ModelTerminal::Failed(failure) => host_model_runtime::Terminal::Failed(failure),
        }),
    }
}
