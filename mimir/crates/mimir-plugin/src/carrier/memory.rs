//! Per-plugin accounting of guest Wasm linear memory for the resource log.
//!
//! [`GuestLimits`] enforces the store limits unchanged and records only the
//! growth they allow, so accounting never alters a guest's behavior.
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use wasmtime::ResourceLimiter;

use super::StoreLimits;

/// One plugin's current Wasm linear memory and its largest single instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestMemoryUsage {
    pub plugin_id: String,
    pub instances: usize,
    pub live_bytes: usize,
    pub peak_instance_bytes: usize,
}

#[derive(Default)]
pub(super) struct PluginMemory {
    instances: AtomicUsize,
    live_bytes: AtomicUsize,
    peak_instance_bytes: AtomicUsize,
}

/// Memory accounts of every plugin this runtime has instantiated; accounts are
/// kept after their last instance so the high-water mark survives remounts.
#[derive(Default)]
pub(super) struct PluginMemories(Mutex<BTreeMap<String, Arc<PluginMemory>>>);

impl PluginMemories {
    /// The account for `plugin_id`, looked up once per new instance.
    pub(super) fn account(&self, plugin_id: &str) -> Arc<PluginMemory> {
        let mut accounts = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(accounts.entry(plugin_id.to_string()).or_default())
    }

    pub(super) fn usage(&self) -> Vec<GuestMemoryUsage> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(plugin_id, memory)| GuestMemoryUsage {
                plugin_id: plugin_id.clone(),
                instances: memory.instances.load(Ordering::Relaxed),
                live_bytes: memory.live_bytes.load(Ordering::Relaxed),
                peak_instance_bytes: memory.peak_instance_bytes.load(Ordering::Relaxed),
            })
            .collect()
    }
}

/// The store's resource limiter: the configured limits plus this instance's
/// share of its plugin's memory account, released when the store drops.
pub(super) struct GuestLimits {
    limits: StoreLimits,
    account: Arc<PluginMemory>,
    bytes: usize,
    last_growth: usize,
}

impl GuestLimits {
    pub(super) fn new(limits: StoreLimits, account: Arc<PluginMemory>) -> Self {
        account.instances.fetch_add(1, Ordering::Relaxed);
        Self {
            limits,
            account,
            bytes: 0,
            last_growth: 0,
        }
    }
}

impl Drop for GuestLimits {
    fn drop(&mut self) {
        self.account.instances.fetch_sub(1, Ordering::Relaxed);
        self.account
            .live_bytes
            .fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl ResourceLimiter for GuestLimits {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        let allowed = self.limits.memory_growing(current, desired, maximum)?;
        self.last_growth = if allowed {
            desired.saturating_sub(current)
        } else {
            0
        };
        self.bytes = self.bytes.saturating_add(self.last_growth);
        self.account
            .live_bytes
            .fetch_add(self.last_growth, Ordering::Relaxed);
        self.account
            .peak_instance_bytes
            .fetch_max(self.bytes, Ordering::Relaxed);
        Ok(allowed)
    }

    fn memory_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        // An allowed growth that then failed never happened.
        self.bytes = self.bytes.saturating_sub(self.last_growth);
        self.account
            .live_bytes
            .fetch_sub(self.last_growth, Ordering::Relaxed);
        self.last_growth = 0;
        self.limits.memory_grow_failed(error)
    }

    fn table_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        self.limits.table_growing(current, desired, maximum)
    }

    fn table_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        self.limits.table_grow_failed(error)
    }

    fn instances(&self) -> usize {
        self.limits.instances()
    }

    fn tables(&self) -> usize {
        self.limits.tables()
    }

    fn memories(&self) -> usize {
        self.limits.memories()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmtime::StoreLimitsBuilder;

    #[test]
    fn allowed_growth_is_accounted_until_the_store_drops() {
        let memories = PluginMemories::default();
        let limits = || StoreLimitsBuilder::new().memory_size(1 << 20).build();
        let mut first = GuestLimits::new(limits(), memories.account("dev.mimir.probe"));
        let mut second = GuestLimits::new(limits(), memories.account("dev.mimir.probe"));

        assert!(first.memory_growing(0, 64 << 10, None).unwrap());
        assert!(first.memory_growing(64 << 10, 128 << 10, None).unwrap());
        assert!(second.memory_growing(0, 64 << 10, None).unwrap());
        assert!(!second.memory_growing(64 << 10, 2 << 20, None).unwrap());
        let usage = |memories: &PluginMemories| memories.usage().pop().unwrap();
        assert_eq!(
            usage(&memories),
            GuestMemoryUsage {
                plugin_id: "dev.mimir.probe".into(),
                instances: 2,
                live_bytes: 192 << 10,
                peak_instance_bytes: 128 << 10,
            }
        );

        drop(first);
        let after_drop = usage(&memories);
        assert_eq!(after_drop.instances, 1);
        assert_eq!(after_drop.live_bytes, 64 << 10);
        assert_eq!(after_drop.peak_instance_bytes, 128 << 10);
    }

    #[test]
    fn failed_growth_is_not_accounted() {
        let memories = PluginMemories::default();
        let mut limits = GuestLimits::new(
            StoreLimitsBuilder::new().build(),
            memories.account("dev.mimir.probe"),
        );

        assert!(limits.memory_growing(0, 64 << 10, None).unwrap());
        assert!(limits.memory_growing(64 << 10, 128 << 10, None).unwrap());
        limits
            .memory_grow_failed(wasmtime::format_err!("mmap failed"))
            .unwrap();

        assert_eq!(memories.usage()[0].live_bytes, 64 << 10);
    }
}
