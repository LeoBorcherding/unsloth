wit_bindgen::generate!({ path: "wit", world: "fixture", generate_all });

struct Guest;

impl exports::mimir::plugin_core::lifecycle::Guest for Guest {
    async fn activate(_: &mimir::plugin_core::plugin_runtime::CallContext) {}
}

export!(Guest);
