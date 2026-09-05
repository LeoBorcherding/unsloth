
(component
  (core module $module
    (memory 1)
    (func $activate (export "activate")
      i32.const 1024
      memory.grow
      drop))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
