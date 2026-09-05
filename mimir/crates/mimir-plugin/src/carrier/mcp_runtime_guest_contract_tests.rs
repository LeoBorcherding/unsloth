use super::*;

mod guest_bindings {
    wasmtime::component::bindgen!({
        path: "../mimir-plugin-sdk/wit",
        world: "mcp-runtime-test",
    });
}

use guest_bindings::mimir::plugin_runtime::{agent_types as guest_json, mcp_runtime as guest_mcp};

#[derive(Default)]
struct ContractHost {
    server_calls: usize,
    operation_calls: usize,
    pull_calls: usize,
    cancel_calls: usize,
    drop_calls: usize,
    next_operation: u32,
}

impl ContractHost {
    fn operation(&mut self) -> Resource<guest_mcp::Operation> {
        self.operation_calls += 1;
        self.next_operation += 1;
        Resource::new_own(self.next_operation)
    }
}

impl guest_mcp::Host for ContractHost {
    fn servers(&mut self) -> Vec<guest_mcp::Server> {
        self.server_calls += 1;
        vec![guest_mcp::Server {
            name: "fixture".to_string(),
            connected: true,
            capabilities: Some(guest_mcp::Capabilities {
                tools: true,
                resources: true,
                resource_subscriptions: true,
                prompts: true,
                completion: true,
                logging: true,
            }),
        }]
    }

    fn list_tools(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(server, "fixture");
        assert!(cursor.is_none());
        Ok(self.operation())
    }

    fn call_tool(
        &mut self,
        server: String,
        name: String,
        _arguments: guest_json::JsonValue,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(
            (server.as_str(), name.as_str()),
            ("fixture", "fixture-tool")
        );
        Ok(self.operation())
    }

    fn list_resources(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(server, "fixture");
        assert!(cursor.is_none());
        Ok(self.operation())
    }

    fn list_resource_templates(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(server, "fixture");
        assert!(cursor.is_none());
        Ok(self.operation())
    }

    fn read_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(
            (server.as_str(), uri.as_str()),
            ("fixture", "fixture://resource")
        );
        Ok(self.operation())
    }

    fn subscribe_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(
            (server.as_str(), uri.as_str()),
            ("fixture", "fixture://resource")
        );
        Ok(self.operation())
    }

    fn unsubscribe_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(
            (server.as_str(), uri.as_str()),
            ("fixture", "fixture://resource")
        );
        Ok(self.operation())
    }

    fn list_prompts(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(server, "fixture");
        assert!(cursor.is_none());
        Ok(self.operation())
    }

    fn get_prompt(
        &mut self,
        server: String,
        name: String,
        _arguments: guest_json::JsonValue,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(
            (server.as_str(), name.as_str()),
            ("fixture", "fixture-prompt")
        );
        Ok(self.operation())
    }

    fn direct_call(
        &mut self,
        server: String,
        method: String,
        _parameters: guest_json::JsonValue,
    ) -> Result<Resource<guest_mcp::Operation>, String> {
        assert_eq!(
            (server.as_str(), method.as_str()),
            ("fixture", "fixture/direct")
        );
        Ok(self.operation())
    }
}

impl guest_mcp::HostOperation for ContractHost {
    fn pull(
        &mut self,
        _operation: Resource<guest_mcp::Operation>,
        _limit: u32,
    ) -> Result<guest_mcp::OperationPoll, String> {
        self.pull_calls += 1;
        Ok(guest_mcp::OperationPoll::Pending)
    }

    fn cancel(&mut self, _operation: Resource<guest_mcp::Operation>) {
        self.cancel_calls += 1;
    }

    fn drop(&mut self, _operation: Resource<guest_mcp::Operation>) -> wasmtime::Result<()> {
        self.drop_calls += 1;
        Ok(())
    }
}

#[test]
fn executable_guest_covers_discovery_all_operation_families_pull_cancel_and_drop() {
    let engine = Engine::default();
    let component =
        component::Component::new(&engine, include_bytes!("../mcp_runtime_guest.wasm")).unwrap();
    let mut linker = component::Linker::<ContractHost>::new(&engine);
    guest_mcp::add_to_linker::<_, component::HasSelf<ContractHost>>(&mut linker, |host| host)
        .unwrap();
    let mut store = Store::new(&engine, ContractHost::default());
    let bindings =
        guest_bindings::McpRuntimeTest::instantiate(&mut store, &component, &linker).unwrap();

    assert_eq!(
        bindings.call_run(&mut store).unwrap().unwrap(),
        "mcp-runtime:fixture:true"
    );
    let host = store.data();
    assert_eq!(host.server_calls, 1);
    assert_eq!(host.operation_calls, 10);
    assert_eq!(host.pull_calls, 10);
    assert_eq!(host.cancel_calls, 10);
    assert_eq!(host.drop_calls, 10);
}
