# Coding integration

The Coding route (`/coding`) runs agent conversations in a Mimir process that the Studio backend supervises. The browser calls only `/api/coding`. The backend forwards most calls as JSON commands to Mimir's `studio.frontend` plugin over private pipes. This page covers what Studio needs installed, every route, pending user requests, the shell launcher, and what an operator needs to know. `studio/frontend/src/features/coding/README.md` describes the browser side.

## Install what Coding needs

- **Mimir.** `UNSLOTH_MIMIR_EXECUTABLE` names the executable. Without it, Studio runs `mimir` from `PATH`.
- **`studio.frontend`.** Set `UNSLOTH_MIMIR_PLUGIN_PACKAGE` to the built package folder. Studio checks that its `mimir-plugin.toml` ID is `studio.frontend` and runs `mimir plugin install` before it starts Mimir. At backend startup it does this ahead of time for the owner's process. Without the setting, install the package yourself.
- **`studio.sandbox-terminal` 0.4.0 or later.** This plugin runs the shell. Studio offers terminal permissions only when `mimir plugin list --json` reports the package as compatible, with `session` lifetime, enabled for the `headless` frontend. Studio also requires Linux, a single-owner installation and the owner's interactive sign-in.
- **`studio.tool-rules`.** This plugin applies the owner's tool rules (Settings, the same Ask and Block rules Chat uses) to every Coding tool call. Set `UNSLOTH_MIMIR_TOOL_RULES_PACKAGE` to its built package folder and Studio installs it after `studio.frontend`, or Coding does not start. Without the setting, install the package yourself: every start then checks `mimir plugin list` while a rule is set, and refuses to start if `studio.tool-rules` isn't installed for headless (or the list or the rule store can't be read), since the rules would not apply. With no rule set it starts either way. `scripts/mimir_dev.py` builds and binds it when the Mimir checkout has `plugins/studio-tool-rules`. See [Tool rules](#tool-rules).
- **`dev.mimir.git-workspace`.** This plugin provides Git status, Changes, commits and worktrees through its `git-workspace` command. Studio has no version check for it. The plugin set for this branch ships 0.3.0.

Three more settings change how Studio runs Mimir:

- `UNSLOTH_MIMIR_STUDIO_URL` overrides the origin Mimir uses to reach Studio. It must be a plain `http` loopback address such as `http://127.0.0.1:8888`.
- `UNSLOTH_MIMIR_LOCAL_SERVING=0` turns off Studio's local models in Coding.
- `MIMIR_CODING_AGENT_DIR` is for isolated test runs. Production uses the normal Mimir configuration and history.

## How Studio runs Mimir

- The owner's interactive sign-in gets one Mimir process. Every other account gets its own, and API-key callers get a separate one. All processes share Mimir's saved history, and Mimir's session lease keeps two processes from owning one conversation.
- Studio starts the process on the first command with `mimir plugin run studio.frontend`. It writes length-prefixed JSON frames to stdin and reads replies and view events from stdout. It discards stderr, which can carry credentials. Each command has 60 seconds.
- For the owner, Studio writes a capability file and points `MIMIR_HOST_CONFIG` at it. The file lists Studio's enabled shared HTTP MCP servers, reached through `coding_mcp_bridge.py`, and Studio's enabled skill folders. Studio refreshes it before each create and open.
- On Linux and macOS, Studio passes Mimir a private key and its origin through an inherited pipe. Mimir's `studio-local` provider uses them to reach Studio's downloaded models. On Windows, Coding runs with Mimir's own providers only.
- For an interactive sign-in, Studio syncs the account's saved provider connections into Mimir before each catalog, model list, create, open and configure command. Mimir sends inference for those connections back through Studio, which checks the account and reads the current key on every request.
- Closing a browser tab closes only its view. The conversation keeps running. Studio never restarts Mimir by itself and never replays a command.

## Runtime generation

Each Mimir process gets a new generation number. `POST /conversations` and `POST /conversations/{id}/open` return it as `runtime_generation`. Routes marked G below need it in the `X-Mimir-Runtime-Generation` header. A stale generation fails with HTTP 409 and the header `X-Mimir-Requires-Reopen: true`. Reopen the conversation to get the current generation.

## Routes

Every route below is under `/api/coding` and needs a signed-in Studio account. `{id}` is the conversation ID. G marks a route that needs the runtime generation header.

### Runtime

- `GET /runtime` reads the process state without starting Mimir. It adds `terminal_permissions` (`available`, `plugin_outdated` or `unavailable`) once Studio has checked the terminal plugin.
- `POST /runtime/restart` restarts Mimir for every hosted conversation. The body must be `{"scope":"all_hosted_conversations"}`.

### Projects and files

- `GET /projects/browse` lists up to 200 subfolders of a host folder and marks Git folders. With `complete=true` it completes a partly typed last name.
- `GET /projects/checkouts` lists a repository's Git worktrees, the one holding the given path first.
- `GET /projects/branches` lists a repository's local branches.
- `POST /projects/reveal` opens a project folder in the host file manager. Only the installation owner can call it.
- `GET /project/directory` lists one folder of a project.
- `GET /project/search` finds project paths that contain a query.
- `GET /project/file` reads one section of a project file.

### Models

- `GET /catalog` lists providers and models for a folder, or for the home folder before one is chosen.
- `GET /conversations/{id}/models` lists the models the open conversation accepts.
- `POST /conversations/{id}/models/refresh` rediscovers that list without restarting Mimir.
- `POST /conversations/{id}/configuration` (G) sets the next request's `provider`, `model`, `reasoning` and `preserve_thinking`.
- `GET /model-inventory` lists Studio's downloaded models for the picker.
- `GET /models/{model_id}/state` reads the resident status of one local model.
- `POST /models/{model_id}/load` loads or reloads a local model through Studio's shared loader.
- `POST /models/{model_id}/unload` unloads it. With `load_request_id`, it also cancels that load if it is still pending.
- `GET /summary-model` reads the default model Mimir uses to summarize history.
- `PUT /summary-model` sets it. A `null` target means the conversation's active model.

### Local serving, called by Mimir

These routes need the running process's private key. The browser does not call them.

- `GET /local-models/catalog` lists Studio's downloaded models for Mimir.
- `POST /local-models/acquire` loads and holds a model for one request.
- `POST /local-models/inspect` reads the state of one acquire operation.
- `POST /local-models/release` releases a held model.

### Saved connections, called by Mimir

These routes live in `routes/coding_connections.py` and are left out of the API schema. They accept the Mimir process's connection token instead of a browser sign-in, then check that the account's sign-in is still current.

- `POST /connections/{connection_id}/v1/chat/completions` forwards a Chat Completions request to a saved connection.
- `POST /connections/{connection_id}/v1/responses` forwards a Responses request to a saved connection.

### Conversations

- `GET /conversations` pages through saved conversations with each chat's metadata for this account. Each conversation reply also carries `project`: the main checkout of the repository when its `cwd` is a linked worktree (read from the worktree's Git files), otherwise its `cwd`. The chat list groups a worktree chat under that project.
- `POST /conversations` creates a conversation. `cwd` is optional. `configuration` sets its first model and `mode`. `plan_source` implements a reviewed plan in a fresh chat.
- `POST /conversations/{id}/open` opens a saved conversation in the current process.
- `PATCH /conversations/{id}/meta` sets this account's `title`, `pinned`, `archived`, `unread` or `seen` for one chat.
- `DELETE /conversations/{id}` deletes a chat's saved history for every account, and its worktree when asked. Only the installation owner may call it. See [Delete a chat](#delete-a-chat).
- `GET /conversations/{id}/git-summary` returns the branch, added and deleted line counts, and whether the chat has its own worktree. It returns `null` when the chat is not open in Mimir or Git cannot be read.
- `GET /summaries` streams, as `view` events, the status of every conversation the Mimir process has open: a `reset` with all of them, then each `summary` and `summary_closed`. A summary carries `conversation_id`, `updated_at`, `running`, `waiting` (`approval` and `question` with `request_id`, `plan_review`, `goal_blocked`, `goal_paused`, each with its `source`), `todos.in_progress` and the running `children`. Wait kinds Studio does not know are left out, and a key that may be null may also be missing. An unreadable summary takes that chat's earlier status off the list with `summary_closed`. When the process ends, the stream ends with `event: disconnected`.

### Live view and history

- `GET /conversations/{id}/events` (G) streams the conversation as server-sent events.
- `POST /conversations/{id}/entries` (G) reads a page of history, at most 128 entries and 256 KiB.
- `POST /conversations/{id}/public-entry` (G) streams one full history entry.

### Prompts

- `POST /conversations/{id}/prompts` (G) submits a prompt with `delivery` set to `start`, `queue` or `steer`. It fails with 409 `overlap_required` when another busy conversation uses the same folder, unless `overlap_confirmed` is true.
- `GET /conversations/{id}/overlap` lists other busy conversations in the same folder.
- `POST /conversations/{id}/requests/{request_id}/withdraw` (G) withdraws a queued follow-up before it starts.
- `POST /conversations/{id}/requests/{request_id}/cancel` (G) stops a request. The reply acknowledges the stop. It does not mean cleanup has finished.
- `GET /conversations/{id}/skills` lists the skills a prompt can mention.
- `GET /conversations/{id}/subagents` lists the subagent profiles a prompt can mention.
- `GET /conversations/{id}/files` suggests up to 40 project files for `@` mentions.

### Mode, plans and goals

- `POST /conversations/{id}/mode` (G) selects `build` or `plan`. Studio sends Mimir's `configure` with only `mode` and returns `{conversation_id, mode}`. The next prompt uses the new mode.
- `POST /conversations/{id}/plan-actions` (G) decides a reviewed plan with `implement`, `implement_fresh` or `save_and_stop`.
- `POST /conversations/{id}/goal` (G) starts, edits, pauses, resumes or clears the conversation's goal.

### Permissions and approvals

- `GET /conversations/{id}/permissions` (G) reads `terminal`, `edits` and `allow_edits_until_goal_ends`.
- `PUT /conversations/{id}/permissions` (G) changes any of them. Only the installation owner can set `terminal` to `full`.
- `POST /conversations/{id}/user-requests/{user_request_id}/answers` (G) answers one pending question or tool approval.
- `GET /command-allowlist` reads a project's always-allowed command prefixes.
- `POST /command-allowlist` always allows the prefix of a command in a project. It fails with 409 when the command cannot be always allowed.
- `DELETE /command-allowlist` stops always allowing one prefix.

### Commands and Git

- `GET /conversations/{id}/commands` lists the slash commands the conversation offers.
- `POST /conversations/{id}/commands` (G) runs one command by `operation_id`, `name` and `tail`. A short name two plugins register is refused with 400 and Mimir's message naming the qualified forms (`ambiguous_command`). An `operation_id` Mimir already ran is never run again: the backend reads its receipt and answers with its result or error (504 while it is still running).
- `GET /conversations/{id}/commands/{operation_id}` reads a command's receipt after an uncertain reply.
- `POST /conversations/{id}/commit-message` drafts a commit message with the conversation's loaded local model, outside the conversation.

### Background commands

- `GET /conversations/{id}/terminals` (G) lists the commands every agent of the conversation left running in the background, each with the harness's `agent` (`main` or the subagent's `handle`). Each running one carries `url`, the local address its recent output names, else `null`.
- `POST /conversations/{id}/terminals/{launch_id}/stop` (G) stops one, whichever agent started it, and replies once its processes are gone. A command that already ended is 404.

### Subagents

- `GET /conversations/{id}/children/{handle}/attempts/{attempt}` reads one subagent attempt.
- `POST /conversations/{id}/children/{handle}/attempts/{attempt}/messages` (G) sends that attempt a message of at most 64 KiB.
- `POST /conversations/{id}/children/{handle}/attempts/{attempt}/stop` (G) stops that attempt.

Both subagent controls fail with 409 when the attempt has finished, is writing its report, or has been replaced by a newer attempt.

## Events stream

`GET /conversations/{id}/events` sends `event: view` frames. Each frame carries Mimir's view envelope, its `subscription` ID and Studio's `observation_epoch`. Positions compare only within one epoch. Studio adds two fields to the envelope:

- A shell approval that launches a command (`action` absent or `run`) gets `approval.policy`, whatever else its `input` sets (`timeout_seconds`, `yield_time_ms`). The shell tool has no working-directory argument, so the outside-project check uses `approval.cwd`. Inspecting or terminating a retained session runs no command and gets no policy. See [Command policy](#command-policy).
- A running request's `usage.execution` gets `elapsed_ms`, measured on the backend's clock.

Mimir splits an event over 64 KiB into `fragment` parts. Studio joins the parts, adds its fields to the whole event, and sends it on in parts of at most 64 KiB again, so the browser joins them as it would Mimir's. Studio holds at most one view's backlog of parts. A sequence Mimir never sends, such as a missing part or another event between parts, ends the stream with `event: disconnected` and code `protocol`. A new stream starts without the parts of the one before.

If Mimir stops, or the browser falls too far behind, the stream sends `event: disconnected` with `message`, `code` and `requires_reopen`. When `requires_reopen` is false, opening a new stream is enough. The stream sends a keepalive comment every 10 seconds and ends after a `closed` or `invalidated` event.

## Pending user requests

Questions and tool approvals arrive in `state.user_requests`, oldest first. Each entry has these fields:

- `id` is the only key for answering.
- `questions` holds the native controls. A tool approval has one question, `approve_tool_execution`, with the options `Approve` and `Deny`.
- `source` is `{"kind":"main"}` for the main agent, or `{"kind":"child","handle":...,"attempt":...}` for a subagent attempt.
- `approval` appears only for a tool approval. It has `tool`, `cwd`, `reason` and `input`.

To answer, call `POST /conversations/{id}/user-requests/{user_request_id}/answers` with `{subscription, answers}`. `subscription` is the view ID from the events stream. `answers` has one `{question_id, selected_options, freeform_text}` entry per question. Other pending requests stay pending. A request that is no longer pending fails with 409. To deny with a reason, select `Deny` and send the reason as `freeform_text`. The model then reads `The user denied this tool call and said: <text>`.

## Command policy

`core/coding_command_policy.py` judges a shell command against its project folder. `classify` returns three fields:

- `effect` is `read_only`, `runs_tests`, `writes` or `deletes`. It is `null` when the policy cannot tell.
- `outside_project` is true when a path or a `cd` leaves the folder. It is `null` when an expansion hides a path.
- `always_allow` is the prefix to store, such as `npm test` or `git status`, or `null`.

A command gets an `always_allow` prefix only when all of these hold. It is one simple command, with no pipes, redirections, expansions or variable assignments. Its effect is known and is not `deletes`. It stays inside the folder. Studio stores the prefixes per resolved project folder in its app settings, shared by every account. A stored prefix matters only in Ask mode.

## Shell launcher

Mimir's native `shell` tool is the only shell. The `studio.sandbox-terminal` plugin decides whether each run asks the user, then starts the run through Studio's launcher, `studio/backend/coding_sandbox_terminal.py`. The `inspect` and `terminate` actions are not runs and pass through unchanged.

### Runner variables

`CodingRuntime._environment` sets two variables for the owner's interactive process on a single-owner Linux installation:

- `UNSLOTH_CODING_SANDBOX_PYTHON` is Studio's Python interpreter.
- `UNSLOTH_CODING_SANDBOX_RUNNER` is the launcher's absolute path.

Every other process gets neither. Without them, the plugin registers no `permissions` command, and Mimir refuses every shell run with `Shell launch refused: Studio's terminal runner is unavailable.`

### Check a command

Before a run in Ask or Auto, the plugin runs `python -I <runner> <mode> check` in the project folder. Stdin is exactly `{"command": "<text>"}`. The launcher exits with one of three codes:

- 0 means run without asking.
- 10 means ask.
- 125 means refused. Stderr has one `Studio terminal: <reason>` line.

In `ask`, the check returns 10 unless a stored prefix covers the command. Then the command gets the `auto` verdict, so it still asks whenever Auto would. In `auto` and `off`, a command the coding policy tags read-only inside the project runs without asking. Otherwise Studio's terminal risk check decides, and an absolute path outside the checkout asks. The policy (`core/coding_command_policy.py`) gives a command that names a credential file no read-only or runs-tests tag, so the tag and the check never disagree. `2>&1` and `1>&2` write no file and change neither the tag nor Always allow.

### Ask, Auto, Off and Full

| Mode | Label | What happens before a run |
|---|---|---|
| `ask` | Ask for approval | Check. Exit 0 runs. Any other result asks. |
| `auto` | Approve for me | Check. Exit 0 runs and 10 asks. Any other result denies the run with `Studio could not check this command, so it did not run.` |
| `off` | Run automatically | No check. The run starts in the sandbox. |
| `full` | Full access | No check. In Build mode the run starts outside the sandbox. |

`auto` is the plugin's default. An approval's reason reads `It runs in Studio's sandbox.` The plugin asks only in `ask` and `auto`, whose runs always start in the sandbox, and approving a command does not widen it: a write outside the project fails with `Read-only file system`, and `/tmp` is the sandbox's own. When the check printed something, the approval's reason and the denial both end with `Studio's check said:` and its first KiB, so a launcher refusal is visible before anyone approves. The plugin binds an admitted run to its tool call ID, its command and the mode. If the mode changes before the launch, Mimir refuses it with `Shell launch refused: Studio did not admit this exact command for this call, or its terminal permissions changed. Run it again.`

### Launch a command

For an admitted run, the plugin returns the launcher `python -I <runner> <mode> exec <build|plan> <checkout>`. `<checkout>` is the session's project folder, and `build` or `plan` is the call's session mode. Mimir appends the shell argv, `<shell> -c <script>`, and starts the launcher in the shell's working directory. Stdin is one JSON object, then EOF:

```json
{"env": {"CI": "1", "MY_EXPORT": "value"}, "writable": ["/tmp/mimir-shell-1234.state"]}
```

The launcher exits with 125 before running anything unless `env` and `writable` are the only keys, `env` maps names without `=` to strings, and every `writable` path is absolute. It also checks Linux, a single-owner installation, Full access rights for `full`, and a checkout outside Studio's own storage.

`full` in Build mode replaces the launcher with the command in place. The command stays in the process group Mimir owns, gets Studio's safe environment plus `env`, reads `/dev/null`, and runs outside the sandbox.

Every other case runs the command in the OS sandbox with the checkout as its root:

- The launch fails with 125 when OS isolation is unavailable.
- The command starts in the shell's directory if that is inside the checkout. Otherwise it starts in the checkout, and stderr says so.
- `env` applies after the sandbox sets `HOME`, `PATH` and `TMPDIR`, so the session's exports win.
- Each `writable` path is writable at the same path. Mimir records the shell's `cd` and `export` state there.
- Studio's model folders are not mounted.
- Stdin is `/dev/null`. Stdout and stderr belong to the command. Backend log lines never reach them.
- In a linked worktree, the repository the worktree belongs to (its common Git directory, which holds the worktree's own Git directory) is mounted too, so Git works as in the repository's main checkout. The launcher mounts it only when the checkout's `.git` file names an entry `<repository>/worktrees/<name>` whose `gitdir` file names this checkout and whose `commondir` names a repository. Otherwise nothing extra is mounted and Git fails inside the sandbox.
- In Plan mode the checkout is read-only, even under `full`, and so is a linked worktree's repository. The `writable` paths stay writable.

### Exit status and lifetime

- The launcher exits with the command's status. A command killed by signal `n` exits with `128 + n`.
- Exit 125 with a `Studio terminal:` line on stderr means the launcher refused before the command started.
- The launcher sets no CPU-time limit. Mimir's `timeout_seconds` decides how long a command runs, so a dev server can outlive its turn. Studio's memory limit still applies.
- On SIGTERM from Mimir, the launcher kills the sandbox's process group, waits for it and exits. Studio keeps no process IDs.

### Permissions

`GET /conversations/{id}/permissions` and `PUT /conversations/{id}/permissions` run the terminal plugin's command by its qualified name, `studio.sandbox-terminal:permissions`, through `studio.frontend`'s `command` method, so another plugin's `permissions` command cannot take it over. The plugin keeps a chat's choices across restarts until they are back at the defaults. `PUT` takes at least one of three fields:

- `terminal` is `ask`, `auto`, `off` or `full`.
- `edits` is `ask` or `allow`. With `ask`, every `edit_file` and `write_file` call raises a tool approval. The default is `allow`.
- `allow_edits_until_goal_ends` set to true lets edits through until the active goal ends. It fails when no goal is active.

Both replies carry `notice`, a sentence for the person, only when the plugin could not read the conversation's saved permissions and is using the defaults, or could not save a change that is nonetheless in force. The plugin sends each notice once.

Before a conversation exists, the composer reads `terminal_permissions` from `GET /runtime` to decide whether to show the picker. With `plugin_outdated` (the package is installed but older than 0.4.0 or not compatible with this Mimir), the picker's place reads "Terminal plugin needs updating", on the landing and in a chat.

## Tool rules

`CodingRuntime._environment` gives every Coding process `UNSLOTH_CODING_TOOL_RULES_PYTHON` (Studio's Python) and `UNSLOTH_CODING_TOOL_RULES_CHECK` (`studio/backend/coding_tool_rules.py`). Before each tool call, `studio.tool-rules` runs `python -I <check>` with `{"tool": <name>, "input": <arguments>}` on stdin and reads `state/tool_hooks.py`'s verdict from the exit code:

- 0 runs the call.
- 10 asks. The call waits as a tool approval whose reason names the rule.
- 20 refuses it with the rule's name. Any other exit refuses it with `Studio could not check this tool call against its tool rules, so it did not run.`

A `shell` run is checked as Chat's `terminal` with its `command`, so command patterns and the nested-command guard match the same commands as in Chat. `inspect` and `terminate` run nothing and are not checked. Every other tool is checked by its Mimir name (`write_file`, `edit_file`, `read_file`, MCP tools). Ask and block hold in every mode, Off and Full included. Rules limited to a chat project do not apply here. The plugin registers after Mimir's configured command hooks, which hold a slot reserved before plugins mount and keep it when hooks are reloaded or first added mid-session, so the rules read a hook's rewritten input and a hook's deny ends the call before any rule is checked. Mimir hands an asked call to every later listener before it asks, so a later refusal still wins and the person sees one approval. The terminal check reads the rules too: a deny refuses with exit 125. An ask rule isn't asked about again there when `UNSLOTH_CODING_TOOL_RULES_LIVE=1` (set only for a Mimir process whose start found `studio.tool-rules`), since the plugin asked before the call reached it; otherwise the check asks itself. Saving a rule restarts any running Coding without the plugin (`apply_tool_rules`), so its next start finds the plugin or refuses. The save flags those runtimes before it returns (`hold_new_work_for_rules`), and the restart waits until no conversation is running or waiting on the person, since `prepare_restart` drains idle conversations only. Until then Coding refuses `prompt`, `message_child`, `decide_plan`, `change_goal` and `answer`. Work already running finishes under the old setup: shell commands still pass the terminal check, other tools are not checked until the restart.

## Operator notes

### Projects and No project

The project picker offers a project folder, **No project**, the repository's local checkouts and **Open folder…**. The composer remembers the last choice across New and reloads. Without a `cwd`, `POST /conversations` creates a private folder under `<studio_root>/coding/chats/`. Those chats list with `cwd: null`, show as No project, and never appear in recent projects. A folder is a working directory, not a sandbox.

### Models and Run settings

Coding shares New Chat's model picker, Run settings panel and per-model editor. Studio owns which local models are resident. Mimir owns each conversation's chosen model and effort. `POST /models/{model_id}/load` goes through Studio's shared loader, which applies **Keep models loaded** and slot placement. When `config` is omitted, the load uses the saved settings. An explicit `config`, even `{}`, replaces them for that load. `force_reload` reloads without cancelling active Chat or Coding work.

### Runtime maintenance and restart

`GET /runtime` returns `state`, `generation` and the last `cleanup` record. `state` is `not_started`, `running`, `restarting`, `restart_prepared`, `maintenance_unconfirmed`, `disconnected`, `stopping`, `stopped` or `cleanup_failed`. In any state other than `running` and `not_started`, Coding shows a notice with **Restart Coding**.

A restart asks Mimir to drain every hosted conversation, and Mimir refuses while any of them is busy. Stop the work first. Studio waits for the drain and the process exit before it starts a new process, and an unconfirmed cleanup blocks the restart. If the restart reply is lost, the state is `maintenance_unconfirmed` until the next `GET /runtime` asks Mimir. After a restart, reopen each conversation. If Mimir exits unexpectedly, the state stays `disconnected` until someone restarts it. On backend shutdown, Studio drains and closes every Mimir process.

### Git workspace

Studio reads Git for a project chat through the `git-workspace` command. The backend calls it by its qualified name, `dev.mimir.git-workspace:git-workspace`, so another plugin's command of the same name cannot take its place. The chat list shows each chat's branch and line counts from `git-summary`. Changes compares against `task`, which covers everything since the task started in a plugin worktree, or against `uncommitted`, which compares with `HEAD`. **Add to chat** puts selected diff lines in the draft. The commit box offers only the actions the plugin admits. Its draft button appears only while the conversation uses a Studio local model and no request runs.

### What Git runs on the host

The Git workspace plugin runs Git on the host, outside the sandbox. The agent's sandboxed commands can still write the checkout's Git settings: `.git/config`, `.git/hooks`, `.gitattributes` and nested repositories. In a worktree chat in Build mode the agent can write the settings of the repository the worktree belongs to, which every checkout of that repository uses, exactly as an agent in the main checkout can. Git starts programs those settings name, so this is what the agent can make Studio's Git calls run:

- Reads, including the ones Studio makes without a click for the chat list, Changes and the commit box, never start the repository's filesystem monitor or its hooks, and never start diff drivers or text conversions. They do start the clean filters the repository's settings and attributes name, including those of a nested repository Git checks as a submodule. Turning filters off would show every filtered file, such as a Git LFS file, as changed.
- Commit, amend, push, opening a pull request, starting a task in a worktree and removing one run Git with the repository's hooks, filters, credential helpers, SSH command and signing program, as a terminal would. Whatever the agent wrote there runs on the host when the person clicks.

### Delete a chat

`DELETE /conversations/{id}` takes `{"remove_worktree": bool, "discard": bool}`. Only the installation owner may delete a chat, because history is shared and removing a worktree can discard uncommitted work; any other account gets 403, and its chat list does not offer Delete. It fails with 409 while the chat is working. With `remove_worktree`, Studio asks the Git workspace plugin to remove the chat's worktree. If the plugin refuses, for example over uncommitted work without `discard`, the reply is `{"ok": false, "code": ..., "message": ...}` and the chat stays. Otherwise Studio closes it and calls Mimir's `delete`, which removes its saved history for every account (Mimir's history is shared). The reply is `{"ok": true}`, also for a chat already deleted. When the removed worktree was on a detached HEAD whose commit no branch or tag holds, the reply adds `unreferenced_head`, that commit's ID. Git may delete it later. A chat another Mimir process has open is not deleted: `{"ok": false, "code": "busy", "message": ...}`. Git acts before the close because it needs the open session, so a refusal from the close or the delete can come after the worktree is removed. Then the reply is `{"ok": false, "code": "worktree_removed", "message": ...}`: the worktree is gone, the chat stays, and the message says what to do. A chat Studio opened only to reach Git is closed again however the delete ends.

### Files

Files is a read-only project viewer. It does not create a conversation, load a model or grant the agent trust. The `/project/directory`, `/project/search` and `/project/file` routes forward to `studio.frontend`, which applies these limits:

- A folder lists at most 512 children.
- Search returns at most 100 matches from at most 32,768 scanned entries and never descends into `.git`, `.hg` or `.svn`.
- A file section is 128 KiB by default, at most 256 KiB, and ends by the 4,096th line.
- The next section needs the previous `revision`. A file that changed returns 409.
- Binary and non-UTF-8 files return metadata without text.
