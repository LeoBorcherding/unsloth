(component
  (type $runtime-type (instance (export "call-context" (type (sub resource)))))
  (import "mimir:plugin-core/plugin-runtime@3.0.0" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $call-context))
  (type $catalog-type (instance
    (export "suppression" (type $suppression (sub resource)))
    (type $suppressed (result (own $suppression) (error string)))
    (export "suppress" (func (param "name" string) (result $suppressed)))))
  (import "mimir:tool-catalog/tool-catalog@6.0.0" (instance $catalog (type $catalog-type)))
  (alias export $catalog "suppression" (type $suppression))
  (alias export $catalog "suppress" (func $suppress))
  (core module $libc
    (memory (export "memory") 1)
    (func (export "realloc") (param i32 i32 i32 i32) (result i32)
      i32.const 256)
    (data (i32.const 16) "read"))
  (core instance $libc (instantiate $libc))
  (alias core export $libc "memory" (core memory $memory))
  (alias core export $libc "realloc" (core func $realloc))
  (core func $suppress (canon lower (func $suppress) (memory $memory) (realloc $realloc)))
  (core func $drop-suppression (canon resource.drop $suppression))
  ;; The start function suppresses `read`, drops the suppression (closing it
  ;; early), and traps before instantiation finishes.
  (core module $module
    (import "host" "suppress" (func $suppress (param i32 i32 i32)))
    (import "host" "drop-suppression" (func $drop (param i32)))
    (import "host" "memory" (memory 1))
    (func $start
      i32.const 16
      i32.const 4
      i32.const 32
      call $suppress
      i32.const 32
      i32.load8_u
      if
        unreachable
      end
      i32.const 36
      i32.load
      call $drop
      unreachable)
    (start $start)
    (func (export "activate") (param i32)))
  (core instance $host
    (export "suppress" (func $suppress))
    (export "drop-suppression" (func $drop-suppression))
    (export "memory" (memory $memory)))
  (core instance $instance (instantiate $module (with "host" (instance $host))))
  (func $activate (param "context" (borrow $call-context))
    (canon lift (core func $instance "activate")))
  (instance $lifecycle (export "activate" (func $activate)))
  (export "mimir:plugin-core/lifecycle@3.0.0" (instance $lifecycle)))
