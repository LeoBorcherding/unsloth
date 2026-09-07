
(component
  (type $runtime-type (instance (export "call-context" (type (sub resource)))))
  (import "mimir:plugin-runtime/plugin-runtime@4.0.0" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $call-context))
  (core func $drop-context (canon resource.drop $call-context))
  (core instance $host (export "drop-context" (func $drop-context)))
  (core module $module
    (import "host" "drop-context" (func $drop-context (param i32)))
    (memory 1)
    (func $activate (export "activate") (param i32)
      i32.const 1024
      memory.grow
      drop
      local.get 0
      call $drop-context))
  (core instance $instance (instantiate $module (with "host" (instance $host))))
  (func $activate (param "context" (borrow $call-context)) (canon lift (core func $instance "activate")))
  (instance $lifecycle (export "activate" (func $activate)))
  (export "mimir:plugin-runtime/lifecycle@4.0.0" (instance $lifecycle)))
