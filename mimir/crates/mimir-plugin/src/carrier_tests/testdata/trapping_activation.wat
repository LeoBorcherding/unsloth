
(component
  (core module $module
    (func (export "activate") unreachable))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
