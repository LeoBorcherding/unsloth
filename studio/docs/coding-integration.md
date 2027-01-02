# Coding integration

The Code page at `/code` connects to a Mimir process that Studio supervises. Older `/coding` links redirect with their chat selection intact. Studio loads models, serves inference, manages saved connections and renders the [workspace](../frontend/src/features/coding/README.md#side-panel). Mimir owns conversations, turns, context management, tools, approvals, cancellation and recovery. The backend forwards agent requests from `/api/coding` to the `studio.frontend` plugin over private pipes.

Start a new agent feature in a plugin. When a plugin needs a capability that the SDK lacks, expose a reusable operation or event. Extend the runtime only for state or behavior that Mimir itself must own. For example, `git-workspace` reads changes from Git, and Studio displays them in the shared panel. Closing that panel leaves the turn running.

## Build Code from this checkout

The [Mimir workspace](../../mimir/Cargo.toml) and the [first-party plugins](../../mimir/plugins/) live in this repository. The CLI works independently. Each plugin has its own manifest, lockfile and tests and uses the local SDK.

## How the agent reaches users

The desktop app carries it. `.github/workflows/mimir-build.yml` builds the agent for every desktop platform and the plugins once, and `release-desktop.yml` signs the agent and adds both to the app through `scripts/package_mimir.py` and `studio/src-tauri/tauri.mimir.conf.json`. When the app starts, `mimir_bundle.rs` copies them to `<studio_root>/mimir/<build>` and names that build in `<studio_root>/mimir/current`. It keeps the previous build, which a terminal may still be running. The Studio Python package does not include the agent, so without the app Studio hides Code.

## The `unsloth` command

`unsloth` on its own opens the agent in the current folder, `unsloth -c` continues the last chat there and `unsloth -r` lists saved ones. It uses Studio's profile, so Code and the terminal share chats and the last chosen model. A script gets the usual "Missing command" error, because the agent opens only when a person is at the terminal.

The command starts Studio if none is running, then holds `POST /attach` open for as long as the agent runs. The first line of the reply is what the agent needs:

- `local_models` holds a key and address for Studio's downloaded models. The command passes them through a pipe that only the agent inherits.
- `host_config` names a private file with Studio's connections, shared MCP servers and skill folders.

Closing the request, or the terminal, deletes the key and the file and releases any model the agent still held. Commands in the terminal run like commands the user types, without Code's permission modes.

For development, install the Studio backend dependencies, Node, Python 3.11 or newer and rustup. The [toolchain file](../../mimir/rust-toolchain.toml) selects Rust and the `wasm32-wasip2` target. Run this from the repository root.

```sh
python3 scripts/mimir_dev.py --frontend-build
```

The launcher builds the CLI and packages the three plugins under `mimir/target/studio-plugins/`. It serves Studio at `http://127.0.0.1:8899`. Use `--watch` for native and plugin changes, `--release` for an optimized host or `--mimir PATH` for another checkout. For a single package, run `python3 plugins/build.py git-workspace --output target/studio-plugins/git-workspace` from `mimir/`.

With `--watch`, set `MIMIR_WATCH_PASSWORD` in the launcher's environment for automatic restarts with an existing owner account. The watcher signs out its temporary device after each restart attempt. Without a password, restart Mimir from Code after a rebuild. Studio reserves `UNSLOTH_STUDIO_PASSWORD` for setting the initial owner password.

Studio only checks Code setup when the signed-in owner opens Code. Chat does no plugin installation. The first development launch can take a minute to compile Wasm. Other tabs share that work. If a check fails, repair the installation and choose **Check again**.

| Component | Minimum version | Responsibility |
| --- | --- | --- |
| Mimir CLI | 0.2.55 | Runs sessions and enforces host-required plugins |
| `studio.frontend` | 0.2.2 | Connects Studio to Mimir through the headless runtime protocol |
| `studio.sandbox-terminal` | 0.6.1 | Applies shell and file approval policy, even on hosts without terminal execution |
| `dev.mimir.git-workspace` | 0.4.0 | Provides optional Git comparisons and actions |

For these pre-1.0 contracts Studio accepts stable patch updates within the listed minor versions. `mimir plugin list --json` reports the host version, compatibility, lifetime and enabled frontends. Each plugin must be enabled for `headless`. The frontend has runtime lifetime and the other two have session lifetime. A missing or incompatible Git plugin only removes dependent actions. Folder selection, files, ordinary edits and the independent checkout list remain available.

`UNSLOTH_MIMIR_EXECUTABLE` selects a binary instead of the installed one. The development launcher also sets `UNSLOTH_MIMIR_PLUGINS` to the package root. Studio uses one subfolder per plugin and installs into `<studio_root>/coding/agent` by default. With a selected binary and no package root Studio leaves that profile's plugins alone. Set `MIMIR_CODING_AGENT_DIR` to use a specific profile, including when opening an existing development history. Only point it at a profile whose plugins and history you intend Studio to use.

The local inference bridge has two settings.

- `UNSLOTH_MIMIR_STUDIO_URL` overrides the origin Mimir uses to reach Studio. It must be a plain `http` loopback address such as `http://127.0.0.1:8888`.
- `UNSLOTH_MIMIR_LOCAL_SERVING=0` turns off Studio's local models in Coding.

## How Studio runs Mimir

- Only a signed-in installation owner can use Code. A managed account or Studio API key cannot browse the host, read Mimir history, or start a session. Adding another account leaves the owner's work running. Agent commands need a single-owner installation.
- Studio passes `MIMIR_REQUIRED_SESSION_PLUGINS=studio.sandbox-terminal` to its child. This generic host setting accepts a comma-separated list. Mimir checks actual session activation, including project settings. If a required plugin becomes inactive, tool execution stops for the session and its children until the plugin returns. A standalone CLI without this setting has no such requirement.
- Studio starts the process on the first command with `mimir plugin run studio.frontend`. It writes length-prefixed JSON frames to stdin and reads replies and view events from stdout. Stderr goes to a `mimir` log in **Settings > Logs**. That log has Mimir's version, its plugins, its exit code and only the kinds of stderr lines Mimir is known to print. Credentials and quoted text are masked, because stderr can carry both. Each command has 60 seconds.
- For the owner, Studio writes a capability file and points `MIMIR_HOST_CONFIG` at it. The file lists Studio's enabled shared HTTP MCP servers, reached through `coding_mcp_bridge.py`, and Studio's enabled skill folders. Studio refreshes it before each create and open.
- Studio passes Mimir a private key and its origin through an inherited pipe, on Windows a handle that only this process inherits. Mimir's `studio-local` provider uses them to reach Studio's downloaded models.
- For an interactive sign-in, Studio syncs the account's saved provider connections into Mimir before each catalog, model list, create, open and configure command. Mimir sends inference for those connections back through Studio, which checks the account and reads the current key on every request.
- Closing a tab only detaches its view. Token refresh keeps the same session. Signing out one device ends that device's streams and leaves other signed-in devices working. The last sign-out or an owner password change retires the process and its model credentials. A subsequent login waits for cleanup before starting a replacement. A CLI password reset is detected at the next owner request. Studio never replays a command automatically.

## Runtime generation

Each Mimir process gets a new generation number. `POST /conversations` and `POST /conversations/{id}/open` return it as `runtime_generation`. Routes marked G below need it in the `X-Mimir-Runtime-Generation` header. A stale generation fails with HTTP 409 and the header `X-Mimir-Requires-Reopen: true`. Reopen the conversation to get the current generation.

## Routes

Routes below are under `/api/coding`. Interactive routes require the signed-in owner. Mimir uses separate private credentials for local model leases and saved-connection callbacks. `{id}` is the conversation ID. G marks a route that needs the runtime generation header.

### Runtime

- `GET /runtime` checks setup without starting an agent session. `setup.state` is `checking`, `ready`, `missing` or `incompatible`. When ready it also returns `git_workspace`, `terminal_permissions` (`available` or `unavailable`) and `terminal_sandbox`.
- `POST /runtime/restart` restarts Mimir for every hosted conversation. The body must be `{"scope":"all_hosted_conversations"}`.

### Projects and files

- `GET /projects/browse` lists up to 200 subfolders of a host folder and marks Git folders. With `complete=true` it completes a partly typed last name.
- `GET /projects/checkouts` lists a repository's Git worktrees, the one holding the given path first.
- `GET /projects/sandbox` says whether a folder's commands run in Studio's sandbox.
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

- `GET /connections/{connection_id}/v1/models` lists the models a saved connection offers and their limits. The terminal agent asks for it.
- `POST /connections/{connection_id}/v1/chat/completions` forwards a Chat Completions request to a saved connection.
- `POST /connections/{connection_id}/v1/responses` forwards a Responses request to a saved connection.

### Conversations

- `GET /conversations` pages through saved conversations with each chat's metadata for this account. Each conversation reply also carries `project`: the main checkout of the repository when its `cwd` is a linked worktree (read from the worktree's Git files), otherwise its `cwd`. The chat list groups a worktree chat under that project.
- `POST /conversations` creates a conversation. `cwd` is optional. `configuration` sets its first model and `mode`. `plan_source` implements a reviewed plan in a fresh chat.
- `POST /conversations/{id}/open` opens a saved conversation in the current process.
- `PATCH /conversations/{id}/meta` sets this account's `title`, `pinned`, `archived`, `unread` or `seen` for one chat.
- `DELETE /conversations/{id}` deletes a chat's saved history and its worktree when asked. See [Delete a chat](#delete-a-chat).
- `GET /conversations/{id}/git-summary` returns the branch, added and deleted line counts, and whether the chat has its own worktree. It returns `null` when the chat is not open in Mimir or Git cannot be read.
- `GET /summaries` streams, as `view` events, the status of every conversation the Mimir process has open: a `reset` with all of them, then each `summary` and `summary_closed`. A summary carries `conversation_id`, `updated_at`, `running`, `waiting` (`approval` and `question` with `request_id`, `plan_review`, `goal_blocked`, `goal_paused`, each with its `source`), `todos.in_progress` and the running `children`. Wait kinds Studio does not know are left out, and a key that may be null may also be missing. An unreadable summary takes that chat's earlier status off the list with `summary_closed`. When the process ends, the stream ends with `event: disconnected`.

### Live view and history

- `GET /conversations/{id}/events` (G) streams the conversation as server-sent events.
- `POST /conversations/{id}/entries` (G) reads a page of history, at most 128 entries and 256 KiB.
- `POST /conversations/{id}/public-entry` (G) streams one full history entry.

### Model selection across tabs

The browser sends the reviewed provider and model as `expected_route` on prompt, queue, steer, plan implementation and goal launch requests. The native frontend checks the selection in the same conversation as the action. If another tab changes providers, refresh the selection before sending. A fresh implementation checks the reviewed source and the destination separately. Stopping, pausing and clearing remain available without a working model.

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

A command gets an `always_allow` prefix only when all of these hold. It is one simple command, with no pipes, redirections, expansions or variable assignments. Its effect is known and is not `deletes`. It stays inside the folder. On a computer with a sandbox, the sandbox can hold that folder. Studio stores the prefixes per resolved project folder in its app settings, shared by every account. A stored prefix matters only in Ask mode.

## Shell commands

Mimir's native `shell` tool is the only shell. Before each run the `studio.sandbox-terminal` plugin asks Studio whether it may start. On Linux it then starts the run through Studio's sandbox launcher, `studio/backend/coding_sandbox_terminal.py`. Windows and macOS have no such sandbox, so an admitted run starts directly, like a command the user types. The `inspect` and `terminate` actions are not runs and pass through unchanged.

### Runner variables

Studio gives the signed-in owner's agent process these variables.

- `UNSLOTH_CODING_TERMINAL_HOST` is Studio's loopback address.
- `UNSLOTH_CODING_TERMINAL_KEY` is a key for this process. It opens only the check below.
- On Linux, `UNSLOTH_CODING_SANDBOX_PYTHON` and `UNSLOTH_CODING_SANDBOX_RUNNER` point to Studio's Python interpreter and the launcher.

Studio checks the installation's account policy before approval, and the launcher checks it again at execution. Adding a managed account makes terminal commands unavailable, including for the owner. Deactivated accounts still count. Removing the last managed account restores terminal controls in the current session. File approvals and conversation history remain available throughout.

### Check a command

`POST /terminal/check` takes `{"mode", "command", "cwd"}` and replies with `{"decision", "reason", "sandbox", "outside"}`.

- `run` allows the command. Mimir can still require approval, for example in Plan.
- `ask` requests approval.
- `refuse` stops the command, and `reason` says why. So does a check that fails or gets no answer.

`sandbox` says whether the launcher must sandbox the command. On macOS and Windows, automatic modes run recognized project commands, tests and builds and ask about other commands. In a Linux folder the sandbox cannot contain, such as Home, automatic modes only run bare `pwd` and `ls` without asking. Saved command grants do not apply there. Full access skips these prompts.

For a Linux checkout with a hard link, named pipe, socket or unreadable directory, Code asks before anything beyond a recognized project read. For a checkout too large to finish scanning, risky commands still ask in Run automatically. Studio refuses its own data folder except for the folders it creates for chats without a project.

`outside` lists each path outside the project that a sandboxed command names, as an argument for the launcher. `--read=` and `--write=` open it to the command once the person approves. `--hidden=` keeps it closed and the launcher tells the agent so. `--link=` is an opened path as the command spells it, when that goes through a link: the launcher makes the link in the sandbox too. `--home=` sets `HOME` for a command that names an opened path with `~/`. `--from=` is the folder that relative paths such as `../file` were judged from: when the shell is in another one, the launcher opens nothing and tells the agent to use full paths. `--more` means that the command names more than 32 such paths: the list stops there, and the launcher tells the agent. `--unasked` comes first when Studio lets the command run without a question. The launcher then opens nothing, except in Plan mode, where Mimir itself asks about every command.

### Ask, Auto, Off and Full

| Mode | Label | What happens after the checkout and account checks |
|---|---|---|
| `ask` | Ask for approval | Ask for each command. A stored prefix uses the Auto decision. |
| `auto` | Approve for me | Run read-only commands inside the project. Apply Studio's terminal risk check to other commands. Without a sandbox, also ask about every command Studio doesn't know. |
| `off` | Run automatically | Skip command classification and use the sandbox. Without a sandbox it decides like Auto, and Code does not offer it. |
| `full` | Full access | Skip command classification. In Build the command runs directly. On Linux, Plan keeps it in the sandbox. |

`auto` is the default. The command policy in `core/coding_command_policy.py` leaves credential files out of the read-only and test classifications. Redirects such as `2>&1` and `1>&2` do not write files. Without a sandbox, a command runs unasked only when every part of it is in that file's tables, every path stays in the project after links are followed, and the risk check finds nothing. Windows commands are read as PowerShell, and variables, script blocks and escapes ask. Tests, builds and everyday Git commands are a deliberate exception, because an agent runs them all the time. They run unasked, and the project's own code in them, such as a test, `conftest.py` or a Git hook, can do anything and is not checked. Python asks every time, unless it runs `pytest` or `unittest`. A command that writes in a `.git` folder itself, such as `cp hook.sh .git/hooks/pre-commit`, asks in Ask and Auto, with and without a sandbox, because the changes a person reviews don't show it. Git's own commands don't ask for that. An approved command stays in the sandbox, which then also opens the paths the command names, and the folder of a file it writes, by Chat's rules: never the home folder itself, a folder with credentials in it or Studio's own data, and nothing extra for a command that deletes. Its `/tmp` is private, and other writes outside the project fail.

### Launch a command in the sandbox

The plugin returns the launcher `python -I <runner> <mode> <build|plan> <checkout> <outside>...`. `<outside>` is the check's list. `<checkout>` is the session's project folder, and `build` or `plan` is the call's session mode. Mimir appends the shell argv, `<shell> -c <script>`, and starts the launcher in the shell's working directory. Stdin is one JSON object, then EOF:

```json
{"env": {"CI": "1", "MY_EXPORT": "value"}, "writable": ["/tmp/mimir-shell-1234.state"]}
```

The launcher exits with 125 before running anything unless `env` and `writable` are the only keys, `env` maps names without `=` to strings, and every `writable` path is absolute. It also checks Linux, a single-owner installation, Full access rights for `full`, and a checkout the sandbox can contain.

The command runs in the OS sandbox with the checkout as its root:

- When this computer cannot start the sandbox, the check refuses every command outside Full access, and the reason says how to fix it. It looks again at most every 15 seconds. The launcher also fails with 125.
- The command starts in the shell's directory if that is inside the checkout. Otherwise it starts in the checkout, and stderr says so.
- `env` applies after the sandbox sets `HOME`, `PATH` and `TMPDIR`, so the session's exports win.
- Each `writable` path is writable at the same path. Mimir records the shell's `cd` and `export` state there.
- Studio's model folders are not mounted.
- The user's rustup toolchains, `~/.cargo/bin`, an nvm Node, Studio's Node, uv-managed Pythons and `~/.pyenv` are mounted read-only from their default places. The Node is the one that `.nvmrc` or `.node-version` names, or the newest. Their commands come after the system's on `PATH`.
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
- `edits` is `ask` or `allow`. With `ask`, every `edit_file` and `write_file` call raises a tool approval. The default is `allow`, which still asks before an edit in a `.git` folder unless `terminal` is `full`.
- `allow_edits_until_goal_ends` set to true lets edits through until the active goal ends. It fails when no goal is active.

Both replies carry `notice`, a sentence for the person, only when the plugin could not read the conversation's saved permissions and is using the defaults, or could not save a change that is nonetheless in force. The plugin sends each notice once.

The composer uses `terminal_permissions` and `terminal_sandbox` from `GET /runtime` to decide which commands to show, and `GET /projects/sandbox?path=` to say when the open folder can't be sandboxed. When the terminal is unavailable the menu still offers **Ask before edits**. A file that changes while an approval is pending must be reviewed again. Changing terminal mode invalidates pending shell approvals, even if the mode is changed back.

## Operator notes

### Enabling subagents

Mimir leaves subagent tools disabled by default to save context. To enable them, merge `{"subagents":{"enabled":true}}` into the agent directory's `settings.json` and restart Coding when hosted conversations are idle. The composer lists only profiles available to the running harness. An approved plan or a subagent task can need a larger context window than a short chat.

### Projects and No project

The project picker offers a project folder, **No project**, the repository's local checkouts and **Open folder…**. The composer remembers the last choice across New and reloads. Without a `cwd`, `POST /conversations` creates a private folder under `<studio_root>/coding/chats/`. Those chats list with `cwd: null`, show as No project, and never appear in recent projects. The folder sets the working directory. Terminal access depends on the selected permission and host policy.

Studio respects Mimir's existing project trust when listing models, creating a conversation and reopening one. The default headless policy keeps project-provided settings, hooks, MCP servers, skills and custom agents inactive until the folder is trusted. File access and project instructions in `AGENTS.md` remain available. To grant trust for a new project with local extensions, run interactive `mimir` in the folder using the same profile and choose **Trust this folder**. Reopen the session after changing trust.

### Models and Run settings

Saved connections use Studio's account limits and token accounting. The proxy requests streamed usage only from providers that support it. If the provider omits usage, Studio estimates it. A quota refusal ends the request without spending more tokens. An explicit no-retry response takes precedence over the retry delay. Mimir can still wait for a loading model. The transcript shows a short failure notice and the current request can also show guidance about context or quota. Provider diagnostics stay in the local journal.

Coding shares New Chat's model picker, Run settings panel and per-model editor. Studio owns which local models are resident. Mimir owns each conversation's chosen model and effort. `POST /models/{model_id}/load` goes through Studio's shared loader, which applies **Keep models loaded** and slot placement. When `config` is omitted, the load uses the saved settings. An explicit `config`, even `{}`, replaces them for that load. `force_reload` reloads without cancelling active Chat or Coding work.

### Runtime maintenance and restart

`GET /runtime` returns `state`, `generation` and the last `cleanup` record. `state` is `not_started`, `running`, `restarting`, `restart_prepared`, `maintenance_unconfirmed`, `disconnected`, `stopping`, `stopped` or `cleanup_failed`. In any state other than `running` and `not_started`, Coding shows a notice with **Restart Coding**.

A restart asks Mimir to drain every hosted conversation, and Mimir refuses while any of them is busy. Stop the work first. Studio waits for the drain and the process exit before it starts a new process, and an unconfirmed cleanup blocks the restart. If the restart reply is lost, the state is `maintenance_unconfirmed` until the next `GET /runtime` asks Mimir. After a restart, reopen each conversation. If Mimir exits unexpectedly, the state stays `disconnected` until someone restarts it. On backend shutdown, Studio drains and closes every Mimir process.

### Git workspace

Studio reads Git for a project chat through the `git-workspace` command. The backend calls it by its qualified name, `dev.mimir.git-workspace:git-workspace`, so another plugin's command of the same name cannot take its place. The chat list shows each chat's branch and line counts from `git-summary`. Changes compares against `task`, which covers everything since the task started in a plugin worktree, or against `uncommitted`, which compares with `HEAD`. **Add to chat** puts selected diff lines in the draft. The commit box offers only the actions the plugin admits. Its draft button appears only while the conversation uses a Studio local model and no request runs.

### What Git runs on the host

The Git workspace plugin runs Git on the host. For automatic comparisons it gives Git a temporary configuration and points it at the checkout's index and object store. Review disables hooks, filesystem monitoring, remote fetches, external diff drivers and clean filters. It can fail if local objects are missing. It never retries with the checkout's filters enabled.

Consequently, a filtered file such as a Git LFS object can look modified. A patch can include local text a clean filter normally removes. Review patches before sharing them. Changes shows changed submodule commits and skips uncommitted changes inside submodules.

Explicit actions such as committing, pushing, opening a pull request or creating and removing worktrees use the repository's hooks, filters, credential helpers, SSH command and signing program. Review a project's Git settings before using those actions. A process with write access to the project can change those settings, including settings shared by linked worktrees. GitHub CLI authentication is checked when opening a pull request.

### Delete a chat

`DELETE /conversations/{id}` takes `{"remove_worktree": bool, "discard": bool}`. Removing a worktree can discard uncommitted changes. Deletion fails with 409 while the chat is working. With `remove_worktree`, Studio asks the Git workspace plugin to remove the chat's worktree. If the plugin refuses, for example over uncommitted work without `discard`, the reply is `{"ok": false, "code": ..., "message": ...}` and the chat stays. Otherwise Studio closes it and calls Mimir's `delete`, which removes the saved conversation from this Mimir profile. The reply is `{"ok": true}`, also for a chat already deleted. When the removed worktree was on a detached HEAD whose commit no branch or tag holds, the reply adds `unreferenced_head`, that commit's ID. Git may delete it later. A chat another Mimir process has open is not deleted: `{"ok": false, "code": "busy", "message": ...}`. Git acts before the close because it needs the open session, so a refusal from the close or the delete can come after the worktree is removed. Then the reply is `{"ok": false, "code": "worktree_removed", "message": ...}`: the worktree is gone, the chat stays, and the message says what to do. A chat Studio opened only to reach Git is closed again however the delete ends.

### Files

Files is a read-only project viewer. It does not create a conversation, load a model or grant the agent trust. The `/project/directory`, `/project/search` and `/project/file` routes forward to `studio.frontend`, which applies these limits:

- A folder lists at most 512 children.
- Search returns at most 100 matches from at most 32,768 scanned entries and never descends into `.git`, `.hg` or `.svn`.
- A file section is 128 KiB by default, at most 256 KiB, and ends by the 4,096th line.
- The next section needs the previous `revision`. A file that changed returns 409.
- Binary and non-UTF-8 files return metadata without text.
