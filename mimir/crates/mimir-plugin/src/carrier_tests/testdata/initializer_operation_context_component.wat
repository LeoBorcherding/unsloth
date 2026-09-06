(component
  (type $runtime-type (instance
    (export "call-context" (type $context (sub resource)))
    (type $cancelled (func (param "self" (borrow $context)) (result bool)))
    (export "[method]call-context.is-cancelled" (func (type $cancelled)))))
  (import "mimir:plugin-runtime/plugin-runtime@2.0.0" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $context))
  (alias export $runtime "[method]call-context.is-cancelled" (func $is-cancelled))
  (core func $cancelled (canon lower (func $is-cancelled)))
  (core module $module
    (import "host" "is-cancelled" (func $is-cancelled (param i32) (result i32)))
    (func $start
      i32.const 0
      call $is-cancelled
      drop)
    (start $start)
    (func (export "activate") (param i32)))
  (core instance $host (export "is-cancelled" (func $cancelled)))
  (core instance $instance (instantiate $module (with "host" (instance $host))))
  (func $activate (param "context" (borrow $context)) (canon lift (core func $instance "activate")))
  (instance $lifecycle (export "activate" (func $activate)))
  (export "mimir:plugin-runtime/lifecycle@2.0.0" (instance $lifecycle)))
