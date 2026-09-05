use mimir_plugin_sdk::{
    Commands, Context, Plugin, Services,
    exports::human_command_handler::{CommandOutcome, CommandRequest},
    raw::{human_commands, plugin_runtime},
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
struct Probe {
    done: Cell<u32>,
    tasks: RefCell<Vec<Rc<plugin_runtime::Service>>>,
}
impl Plugin for Probe {
    async fn activate(_: &Context) -> Result<Self, String> {
        for name in ["start", "wait", "stop", "status", "drop"] {
            human_commands::add(&human_commands::Descriptor {
                name: name.into(),
                description: name.into(),
                aliases: vec![],
                argument: human_commands::Argument::Optional("kind".into()),
                order: 0,
            })?;
        }
        let startup = plugin_runtime::start_service(
            "startup",
            &mimir_plugin_sdk::json::to_wire(&()).unwrap(),
        )?;
        Ok(Self {
            done: Cell::new(0),
            tasks: RefCell::new(vec![Rc::new(startup)]),
        })
    }
}
impl Services for Probe {
    async fn run_service(
        &self,
        context: &Context,
        name: &str,
        _: mimir_plugin_sdk::raw::agent_types::JsonValue,
    ) -> Result<(), String> {
        assert!(!context.is_cancelled());
        if name == "pending" {
            std::future::pending::<()>().await;
        }
        wasip3::clocks::monotonic_clock::wait_until(
            wasip3::clocks::monotonic_clock::now() + 30_000_000,
        )
        .await;
        self.done.set(self.done.get() + 1);
        Ok(())
    }
}
impl Commands for Probe {
    async fn command(
        &self,
        _: &Context,
        request: CommandRequest,
    ) -> Result<CommandOutcome, String> {
        let task = self.tasks.borrow().last().cloned();
        match request.name.as_str() {
            "start" => self
                .tasks
                .borrow_mut()
                .push(Rc::new(plugin_runtime::start_service(
                    &request.tail,
                    &mimir_plugin_sdk::json::to_wire(&()).unwrap(),
                )?)),
            "wait" => task.unwrap().wait().await?,
            "stop" => task.unwrap().stop().await?,
            "status" => {}
            "drop" => {
                self.tasks.borrow_mut().pop();
                drop(task);
            }
            _ => unreachable!(),
        }
        Ok(CommandOutcome::Display(self.done.get().to_string()))
    }
}
mimir_plugin_sdk::export!(Probe, commands, services);
