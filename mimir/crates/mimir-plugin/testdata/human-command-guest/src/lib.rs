#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            include mimir:plugin-runtime/component@6.0.0;
            export mimir:plugin-runtime/human-command-handler@6.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use std::sync::atomic::{AtomicBool, Ordering};

use exports::mimir::plugin_runtime::human_command_handler;
use mimir::plugin_runtime::{callback_handlers, human_commands, plugin_runtime as runtime};

struct HumanCommandGuest;
thread_local! { static COMMANDS: std::cell::RefCell<Vec<human_commands::Registration>> = const { std::cell::RefCell::new(Vec::new()) }; }

static COMMAND_TRAPPED: AtomicBool = AtomicBool::new(false);

impl exports::mimir::plugin_runtime::lifecycle::Guest for HumanCommandGuest {
    async fn activate(_context: &mimir::plugin_runtime::plugin_runtime::CallContext) {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "echo".into(),
            description: "Display guest command input".into(),
            aliases: vec!["say".into()],
            argument: human_commands::Argument::Optional("text".into()),
            order: 20,
        })
        .expect("display command should register");
        COMMANDS.with(|commands| commands.borrow_mut().push(command));
        let command = human_commands::add(&human_commands::Descriptor {
            name: "ask".into(),
            description: "Submit guest command input as a prompt".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::Optional("text".into()),
            order: 21,
        })
        .expect("prompt command should register");
        COMMANDS.with(|commands| commands.borrow_mut().push(command));
        let command = human_commands::add(&human_commands::Descriptor {
            name: "context".into(),
            description: "Display the mediated operation frontend".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            order: 22,
        })
        .expect("context command should register");
        COMMANDS.with(|commands| commands.borrow_mut().push(command));

        let command = human_commands::add(&human_commands::Descriptor {
            name: "operation".into(),
            description: "Display mediated command operation context".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            order: 23,
        })
        .expect("operation command should register");
        COMMANDS.with(|commands| commands.borrow_mut().push(command));
    }
}

impl human_command_handler::Guest for HumanCommandGuest {
    fn get_handler() -> callback_handlers::HumanCommand {
        callback_handlers::HumanCommand::new()
    }

    async fn execute_command(
        _handler: &callback_handlers::HumanCommand,
        context: &mimir::plugin_runtime::plugin_runtime::CallContext,
        request: human_command_handler::CommandRequest,
    ) -> Result<human_command_handler::CommandOutcome, String> {
        match (request.name.as_str(), request.tail.as_str()) {
            (_, "trap-once") if !COMMAND_TRAPPED.swap(true, Ordering::SeqCst) => {
                panic!("requested one-shot command trap");
            }
            (_, "wait-cancel") => {
                context.cancelled().await;
                Err("cancelled".into())
            }
            (_, "spin") => loop {
                core::hint::spin_loop();
            },
            (_, "fail") => Err("requested command failure".into()),
            ("echo", _) => Ok(human_command_handler::CommandOutcome::Display(format!(
                "guest:{}",
                request.tail
            ))),
            ("ask", _) => Ok(human_command_handler::CommandOutcome::Submit(
                human_command_handler::CommandSubmission {
                    input: mimir::plugin_runtime::session_control::Input {
                        text: format!("prompt:{}", request.tail),
                        images: vec![],
                        skills: vec![],
                    },
                    delivery: mimir::plugin_runtime::session_control::Delivery::Start,
                },
            )),
            ("context", _) => {
                let frontend = match context.snapshot().unwrap().frontend {
                    runtime::Frontend::Tui => "tui",
                    runtime::Frontend::Headless => "headless",
                    runtime::Frontend::Acp => "acp",
                };
                Ok(human_command_handler::CommandOutcome::Display(format!(
                    "frontend:{frontend}"
                )))
            }
            ("operation", _) => {
                let snapshot = context.snapshot().unwrap();
                Ok(human_command_handler::CommandOutcome::Display(format!(
                    "operation:{}:deadline:{}:cancelled:{}",
                    snapshot.operation_id,
                    snapshot.deadline_remaining_ms.is_some(),
                    snapshot.cancelled
                )))
            }
            _ => Err(format!("unknown command {}", request.name)),
        }
    }
}

export!(HumanCommandGuest);
