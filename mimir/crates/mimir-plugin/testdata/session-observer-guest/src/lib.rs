use mimir_plugin_sdk::{
    CallContext, Observations, Plugin,
    raw::{
        plugin_runtime,
        session_observation::{Event, Observation},
    },
};
use std::cell::Cell;
struct Observer {
    count: Cell<u32>,
    sequence: Cell<u64>,
}
impl Plugin for Observer {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT plugin ABI fixes activation as async while this fixture completes synchronously"
    )]
    async fn activate(_: &CallContext) -> Result<Self, String> {
        Ok(Self {
            count: Cell::new(0),
            sequence: Cell::new(0),
        })
    }
}
impl Observations for Observer {
    async fn observe(&self, _: &CallContext, observation: Observation) {
        if plugin_runtime::configuration() == "spin" {
            loop {
                core::hint::spin_loop();
            }
        }
        assert!(observation.sequence > self.sequence.replace(observation.sequence));
        assert!(!observation.source.session_id.is_empty());
        match self.count.get() {
            0 => {
                assert_eq!(observation.source.agent_id, "parent");
                assert!(matches!(observation.event, Event::TextDelta(_)));
            }
            1 => {
                assert_eq!(observation.source.agent_id, "child");
                assert!(matches!(observation.event, Event::ToolProgress(_)));
            }
            2 => {
                assert_eq!(observation.source.agent_id, "child");
                assert!(matches!(observation.event, Event::ToolOutputDelta(_)));
            }
            _ => panic!("unexpected observation"),
        }
        self.count.set(self.count.get() + 1);
    }
}
mimir_plugin_sdk::export!(Observer, observations);
