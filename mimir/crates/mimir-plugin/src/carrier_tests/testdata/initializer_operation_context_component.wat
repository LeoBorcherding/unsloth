
(component
  (type $plugin-runtime-type
    (instance
      (type $is-cancelled-type (func (result bool)))
      (export "is-cancelled" (func (type $is-cancelled-type)))))
  (import "mimir:plugin-runtime/plugin-runtime@2.0.0"
    (instance $plugin-runtime (type $plugin-runtime-type)))
  (alias export $plugin-runtime "is-cancelled" (func $is-cancelled))
  (core func $is-cancelled-lowered (canon lower (func $is-cancelled)))
  (core module $module
    (import "host" "is-cancelled" (func $is-cancelled (result i32)))
    (func $start
      call $is-cancelled
      drop)
    (start $start)
    (func (export "activate")))
  (core instance $host
    (export "is-cancelled" (func $is-cancelled-lowered)))
  (core instance $instance
    (instantiate $module
      (with "host" (instance $host))))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
