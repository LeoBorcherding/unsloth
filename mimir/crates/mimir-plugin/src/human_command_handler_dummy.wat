(component $issue30-handler
  (core module $module
    (memory (export "memory") 1)
    (global $heap (mut i32) (i32.const 1024))
    (func $realloc (export "cabi_realloc")
      (param $old i32) (param $old-size i32) (param $align i32) (param $new-size i32)
      (result i32)
      (local $ptr i32)
      local.get $new-size
      i32.eqz
      if (result i32)
        i32.const 0
      else
        global.get $heap
        local.get $align
        i32.const 1
        i32.sub
        i32.add
        local.get $align
        i32.const 1
        i32.sub
        i32.const -1
        i32.xor
        i32.and
        local.tee $ptr
        local.get $new-size
        i32.add
        global.set $heap
        local.get $ptr
      end)
    (func $execute (export "execute")
      (param i32 i32 i32 i32) (result i32)
      i32.const 16
      i32.const 0
      i32.store8
      i32.const 20
      i32.const 0
      i32.store8
      i32.const 24
      i32.const 1
      i32.store
      i32.const 28
      i32.const 0
      i32.store
      i32.const 16)
  )
  (core instance $instance (instantiate $module))
  (alias core export $instance "memory" (core memory $memory))
  (alias core export $instance "execute" (core func $core-execute))
  (alias core export $instance "cabi_realloc" (core func $realloc))
  (type $outcome (variant (case "display" string) (case "prompt" string)))
  (type $result (result $outcome (error string)))
  (type $execute-type (func (param "handler-id" string) (param "tail" string) (result $result)))
  (func $execute (type $execute-type)
    (canon lift (core func $core-execute) (memory $memory) (realloc $realloc) string-encoding=utf8))
  (component $handler-component
    (type $outcome (variant (case "display" string) (case "prompt" string)))
    (import "outcome" (type $imported-outcome (eq $outcome)))
    (type $result (result $imported-outcome (error string)))
    (type $execute-type (func (param "handler-id" string) (param "tail" string) (result $result)))
    (import "execute" (func $execute (type $execute-type)))
    (type $export-outcome (variant (case "display" string) (case "prompt" string)))
    (export $exported-outcome "outcome" (type $export-outcome))
    (type $export-result (result $exported-outcome (error string)))
    (type $export-execute-type (func (param "handler-id" string) (param "tail" string) (result $export-result)))
    (export "execute" (func $execute) (func (type $export-execute-type))))
  (instance $handler (instantiate $handler-component
    (with "outcome" (type $outcome))
    (with "execute" (func $execute))))
  (export "mimir:plugin/human-command-handler@0.1.0" (instance $handler))
)
