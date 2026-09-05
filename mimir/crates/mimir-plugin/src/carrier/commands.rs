//! Commands host interface.

use super::{
    Arc, AtomicBool, Future, GuestHumanCommandCallback, GuestInterceptor, GuestStore, Ordering,
    Pin, ServiceKey, bindings, human_commands,
};

impl bindings::mimir::plugin_runtime::human_commands::Host for GuestStore {
    fn add(&mut self, descriptor: human_commands::Descriptor) -> Result<u64, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable".to_string())?
            .human_command
            .ok_or_else(|| "guest did not export a Human Command handler".to_string())?;
        self.register_command(callback, descriptor, None)
    }

    fn replace(
        &mut self,
        expected_generation: u64,
        descriptor: human_commands::Descriptor,
    ) -> Result<u64, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable".to_string())?
            .human_command
            .ok_or_else(|| "guest did not export a Human Command handler".to_string())?;
        self.register_command(callback, descriptor, Some(expected_generation))
    }

    fn withdraw(&mut self, generation: u64) -> Result<(), String> {
        let activation = self.activation().clone();
        if activation.active_callbacks.load(Ordering::Acquire) != 0 {
            return Err(
                "guest command withdrawal is unavailable during a guest callback".to_string(),
            );
        }
        let recovery = {
            let mut registrations = activation
                .command_registrations
                .lock()
                .map_err(|_| "guest command registrations are unavailable".to_string())?;
            let index = registrations
                .iter()
                .position(|entry| entry.generation == generation)
                .ok_or_else(|| format!("unknown guest command generation {generation}"))?;
            let recovery_id = registrations[index].recovery_id;
            let recovery = activation
                .recovery_ledger
                .lock()
                .map_err(|_| "guest recovery ledger is unavailable".to_string())?
                .remove(recovery_id)
                .ok_or_else(|| format!("guest command generation {generation} has no recovery"))?;
            registrations.remove(index);
            recovery
        };
        activation.runtime.block_on(recovery.recover())
    }
}

/// Session service through which guests contribute Human Commands.
pub const HUMAN_COMMANDS_SERVICE: ServiceKey<HumanCommandsService> =
    ServiceKey::new("mimir.human-commands");

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HumanCommandArgument {
    None,
    Optional(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HumanCommandDescriptor {
    pub name: String,
    pub description: String,
    pub aliases: Vec<String>,
    pub argument: HumanCommandArgument,
    pub order: i32,
}

type CommandRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type CommandRegistrar = Arc<
    dyn Fn(
            String,
            String,
            GuestHumanCommandCallback,
            HumanCommandDescriptor,
            Option<u64>,
            GuestInterceptor,
            mimir_runtime::UseGate,
            Arc<AtomicBool>,
        ) -> Result<HumanCommandRegistration, String>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct HumanCommandsService {
    pub(super) register: CommandRegistrar,
}

impl std::fmt::Debug for HumanCommandsService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HumanCommandsService")
            .finish_non_exhaustive()
    }
}

impl HumanCommandsService {
    #[must_use]
    pub fn new<F>(register: F) -> Self
    where
        F: Fn(
                String,
                String,
                GuestHumanCommandCallback,
                HumanCommandDescriptor,
                Option<u64>,
                GuestInterceptor,
                mimir_runtime::UseGate,
                Arc<AtomicBool>,
            ) -> Result<HumanCommandRegistration, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            register: Arc::new(register),
        }
    }
}

pub struct HumanCommandRegistration {
    generation: u64,
    retire: Option<Box<dyn FnOnce() -> CommandRetirement + Send + 'static>>,
}

impl HumanCommandRegistration {
    #[must_use]
    pub fn new<F, Fut>(generation: u64, retire: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation,
            retire: Some(Box::new(move || Box::pin(retire()))),
        }
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub(super) async fn retire(mut self) -> Result<(), String> {
        self.retire
            .take()
            .expect("human command registration retires exactly once")()
        .await
    }
}
