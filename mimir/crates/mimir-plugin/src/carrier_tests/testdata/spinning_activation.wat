
(component
  (core module $module
    (func $activate (export "activate")
      (loop $spin
        br $spin)))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
