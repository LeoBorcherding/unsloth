(component
  (type $runtime-type (instance (export "call-context" (type (sub resource)))))
  (import "mimir:plugin-core/plugin-runtime@2.0.0" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $context))
  (core module $module (func (export "activate") (param i32)))
  (core instance $instance (instantiate $module))
  (func $activate (param "context" (borrow $context)) (canon lift (core func $instance "activate")))
  (instance $lifecycle (export "activate" (func $activate)))
  (export "mimir:plugin-core/lifecycle@2.0.0" (instance $lifecycle)))
