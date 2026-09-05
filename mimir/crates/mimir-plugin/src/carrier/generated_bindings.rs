mod generated {
    wasmtime::component::bindgen!({
        path: "wit",
        world: "component-full",
    });
}

pub(crate) mod contract {
    pub mod mimir {
        pub use super::super::generated::mimir::plugin_runtime as plugin;
    }

    pub mod exports {
        pub mod mimir {
            pub use super::super::super::generated::exports::mimir::plugin_runtime as plugin;
        }
    }
}
