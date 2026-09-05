
(component
  (core module $module
    (func $start
      (loop $spin
        br $spin))
    (start $start)
    (func (export "activate")))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
