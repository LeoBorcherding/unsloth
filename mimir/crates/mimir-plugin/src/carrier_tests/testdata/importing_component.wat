
(component
  (type $host-type (func))
  (import "ambient-authority" (func $host (type $host-type)))
  (core module $module
    (func (export "activate")))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
