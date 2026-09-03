(component
  (type $prompt-context
    (instance
      (type $stability (enum "stable" "request-local"))
      (export "section-stability" (type (eq $stability)))
      (type $generation-result (result u64 (error string)))
      (type $add-section (func
        (param "name" string)
        (param "content" string)
        (param "stability" 1)
        (param "order" s32)
        (result $generation-result)))
      (export "add-section" (func (type $add-section)))
      (type $replace-section (func
        (param "expected-generation" u64)
        (param "name" string)
        (param "content" string)
        (param "stability" 1)
        (param "order" s32)
        (result $generation-result)))
      (export "replace-section" (func (type $replace-section)))
      (type $add-skill (func
        (param "name" string)
        (param "description" string)
        (param "body" string)
        (param "order" s32)
        (result $generation-result)))
      (export "add-skill" (func (type $add-skill)))

      (type $replace-skill (func
        (param "expected-generation" u64)
        (param "name" string)
        (param "description" string)
        (param "body" string)
        (param "order" s32)
        (result $generation-result)))
      (export "replace-skill" (func (type $replace-skill)))
      (type $withdraw-result (result (error string)))
      (type $withdraw (func (param "generation" u64) (result $withdraw-result)))
      (export "withdraw" (func (type $withdraw)))))
  (import "mimir:plugin-runtime/prompt-context@1.0.0"
    (instance $prompt-context-import (type $prompt-context)))

  (core module $memory-module
    (memory (export "memory") 1)
    (global $next (mut i32) (i32.const 1024))
    (func $realloc (export "realloc")
      (param $old i32) (param $old-size i32) (param $align i32) (param $new-size i32)
      (result i32)
      (local $result i32)
      global.get $next
      local.set $result
      global.get $next
      local.get $new-size
      i32.add
      i32.const 7
      i32.add
      i32.const -8
      i32.and
      global.set $next
      local.get $result))
  (core instance $memory (instantiate $memory-module))
  (alias core export $memory "memory" (core memory $canonical-memory))
  (alias core export $memory "realloc" (core func $canonical-realloc))

  (alias export $prompt-context-import "add-section" (func $add-section))
  (core func $lower-add-section
    (canon lower (func $add-section)
      (memory $canonical-memory)
      (realloc $canonical-realloc)
      string-encoding=utf8))
  (alias export $prompt-context-import "replace-section" (func $replace-section))
  (core func $lower-replace-section
    (canon lower (func $replace-section)
      (memory $canonical-memory)
      (realloc $canonical-realloc)
      string-encoding=utf8))
  (alias export $prompt-context-import "add-skill" (func $add-skill))
  (core func $lower-add-skill
    (canon lower (func $add-skill)
      (memory $canonical-memory)
      (realloc $canonical-realloc)
      string-encoding=utf8))

  (alias export $prompt-context-import "replace-skill" (func $replace-skill))
  (core func $lower-replace-skill
    (canon lower (func $replace-skill)
      (memory $canonical-memory)
      (realloc $canonical-realloc)
      string-encoding=utf8))
  (alias export $prompt-context-import "withdraw" (func $withdraw))
  (core func $lower-withdraw
    (canon lower (func $withdraw)
      (memory $canonical-memory)
      (realloc $canonical-realloc)
      string-encoding=utf8))

  (core instance $host
    (export "add-section" (func $lower-add-section))
    (export "replace-section" (func $lower-replace-section))
    (export "add-skill" (func $lower-add-skill))

    (export "replace-skill" (func $lower-replace-skill))
    (export "withdraw" (func $lower-withdraw)))

  (core module $guest
    (import "memory" "memory" (memory 1))
    (import "host" "add-section"
      (func $add-section (param i32 i32 i32 i32 i32 i32 i32)))
    (import "host" "replace-section"
      (func $replace-section (param i64 i32 i32 i32 i32 i32 i32 i32)))
    (import "host" "add-skill"
      (func $add-skill (param i32 i32 i32 i32 i32 i32 i32 i32)))

    (import "host" "replace-skill"
      (func $replace-skill (param i64 i32 i32 i32 i32 i32 i32 i32 i32)))
    (import "host" "withdraw" (func $withdraw (param i64 i32)))

    (data (i32.const 0) "rulesguest rulesguest rules replaceddeployguest deployguest bodytemporarydrop meguest deploy replacednew guest body")

    (func $require-ok (param $result i32)
      local.get $result
      i32.load8_u
      if
        unreachable
      end)

    (func (export "activate")
      (local $generation i64)
      i32.const 0
      i32.const 5
      i32.const 5
      i32.const 11
      i32.const 1
      i32.const 7
      i32.const 256
      call $add-section
      i32.const 256
      call $require-ok

      i32.const 264
      i64.load
      local.set $generation
      local.get $generation
      i32.const 0
      i32.const 5
      i32.const 16
      i32.const 20
      i32.const 1
      i32.const 7
      i32.const 256
      call $replace-section
      i32.const 256
      call $require-ok

      i32.const 64
      i32.const 9
      i32.const 73
      i32.const 7
      i32.const 0
      i32.const 99
      i32.const 256
      call $add-section
      i32.const 256
      call $require-ok

      i32.const 264
      i64.load
      i32.const 256
      call $withdraw
      i32.const 256
      call $require-ok

      i32.const 36
      i32.const 6
      i32.const 42
      i32.const 12
      i32.const 54
      i32.const 10
      i32.const 9
      i32.const 256
      call $add-skill
      i32.const 256
      call $require-ok

      i32.const 264
      i64.load
      local.set $generation
      local.get $generation
      i32.const 36
      i32.const 6
      i32.const 80
      i32.const 21
      i32.const 101
      i32.const 14
      i32.const 9
      i32.const 256
      call $replace-skill
      i32.const 256
      call $require-ok))

  (core instance $guest-instance (instantiate $guest
    (with "memory" (instance $memory))
    (with "host" (instance $host))))
  (alias core export $guest-instance "activate" (core func $activate))
  (type $activate-type (func))
  (func $activate-export (type $activate-type) (canon lift (core func $activate)))
  (export "activate" (func $activate-export)))
