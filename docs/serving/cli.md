# Command-line reference

`superfluid` is one binary with a few subcommands. Environment variables and the on-disk layout are in [Configuration](configuration.md).

| command | what it does |
|---|---|
| `superfluid serve <model>` | run the server |
| `superfluid launch <agent>` | run a coding agent against a local model, starting a server if none answers |
| `superfluid stop` | stop the server `launch` started |
| `superfluid fleet token` | print the fleet token, making it the first time |
| `superfluid fleet nodes [<head>]` | list a fleet head's nodes; `--json` prints the head's answer |
| `superfluid fleet remove <name> [<head>]` | remove a node from a fleet head until the head restarts |
| `superfluid node join [<head>] --model <m>` | serve a model to a fleet head from this machine |
| `superfluid runtimes [<model>]` | list runtimes, or say which one serves a model |
| `superfluid runtime <subcommand>` | install, update, repair, remove or pin a runtime |
| `superfluid models` | list the models pulled here, or the hub catalog's |
| `superfluid compat` | what this build was built for: the runtime contracts it checks at load |
| `superfluid self <subcommand>` | update Superfluid itself, or switch between the versions installed here |
| `superfluid session <subcommand>` | inspect or export a session from a running server |
| `superfluid media <subcommand>` | store media in, or sweep, a running server's media pool |
| `superfluid top [<host:port>...]` | live monitor over one or more servers, or a fleet |

```sh
superfluid --help                 # command overview (also: superfluid help; a bare superfluid prints it to stderr and exits 2)
superfluid serve --help           # every serve flag, grouped, with its default
superfluid help runtime           # one command's help
superfluid --version              # also -V, superfluid version
```

`--no-update`, given to any command before a `--`, makes no automatic update for that run ([Updating Superfluid](updating.md#automatic-updates)).

Flags of `serve`, `launch`, `runtime`, `session`, `media` and `self` take their value as `--flag value` or `--flag=value`. `top`, `node join` and `superfluid-noded` take only `--flag value`. The last occurrence of a scalar flag wins; repeatable flags accumulate.

`fleet token` and `node join` are described in [Distributed serving](distributed_serving.md).

## Exit codes

| code | meaning |
|---|---|
| 0 | normal exit (closed socket, quit monitor, finished drain) |
| 1 | run-time failure: a port or socket that cannot be bound, a sessions directory another server holds, a damaged session log, a worker that did not start, a model that did not load, a failed install or pull, a shipped adapter that did not answer `compat` |
| 2 | usage or configuration refusal, before anything loads. An unknown flag names the closest valid one; a bad value names the flag and what it expected |
| 3 | (`superfluid-workerd`, `superfluid-noded`) the model did not load |
| 4 | (`serve`) the runtime for the model is not installed or cannot run here: its engine library is missing or of another ABI. A host that starts Superfluid can tell this from a flag it got wrong (2), and from an install Superfluid tried that failed (1) |
| 5 | (`node join`) the fleet head removed this node; it refuses the node until the head restarts |

`superfluid node join` exits 2 on every failure, including a model that did not load, a failed pull and a head that refused the token.

## `superfluid serve`

```sh
superfluid serve <model> [--model <model> ...] [flags]
```

A model is a path or a Hugging Face-style id `org/model[:tag]`. Everything else has a default: the session log goes to `~/.superfluid/sessions`, the session socket to `~/.superfluid/superfluid.sock`, and the HTTP API listens on `127.0.0.1:8453`. A runtime that was never installed is installed on first use.

```sh
superfluid serve basecompute/Qwen3.8-27B                # BaseRT
superfluid serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M        # llama.cpp
superfluid serve mlx-community/Qwen3-4B-4bit           # MLX (Apple silicon)
superfluid serve ./Qwen3-4B-Q4_K_M.gguf                 # runtime picked by format
superfluid serve ./model.gguf --port 9000 --api-key-file ~/.superfluid/key --max-batch 4
```

### Model

| flag | default | description |
|---|---|---|
| `--model <model>` | required | A model path or id to serve; repeatable. A bare first argument is the same. The first model is the default for requests that name none. |
| `--runtime <id>[@<install>]` | inferred | Runtime for every model: `basert`, `llamacpp`, `mlx` (aliases `native`, `llama.cpp`, `llama-cpp`); `auto` clears it. Repeatable. |
| `--runtime <model>=<id>[@<install>]` | | Runtime for one model, named by path, file stem or id. |
| `--offline` | off | Fetch nothing: look for an id only where its runtime keeps models, and install no runtime. |
| `--pull-<name> [value]` | | Pass `--<name>` to the runtime's pull tool (for example `--pull-file model.gguf`). See [Supported models](../models/supported_models.md#pulling-models-by-id). |
| `--<runtime>-<name> <value>` | the runtime's | A knob of one runtime, for example `--llamacpp-n-gpu-layers 20` or `--mlx-prefill-chunk 512`; `superfluid runtime options <id>` lists them, and [Runtimes](../models/runtimes.md#per-runtime-options) describes them. The value is checked against the runtime's declaration before anything loads, and an option given twice is refused (exit 2); a flag every runtime takes (`--max-context`, `--max-batch`, `--kv-bits`) is never spelled this way. |
| `--model-dir <dir>` | none | Every model under `<dir>` becomes known and loads on first request. See [Serving multiple models](multiple_models.md). |
| `--idle-timeout <sec>` | 0 (never) | Unload a model unused this long, if it can be loaded again; never the default model. |
| `--basert-lib <path>` | search | libbaseRT file or directory for the `basert` runtime (sets `BASERT_LIB`). |

With no `--runtime`, a model id goes to `llamacpp` when its repo name contains `gguf`, to `mlx` when it is `mlx-community/...` or its repo name contains `mlx`, and to `basert` otherwise. A path goes to the runtime that reads its format.

### Server

| flag | default | description |
|---|---|---|
| `--http <addr:port>` | `127.0.0.1:8453` | Address of the OpenAI, Anthropic and Ollama HTTP API. |
| `--no-http` | | Serve the session API on the socket only. |
| `--host <addr>` / `--port <N>` | `127.0.0.1` / `8453` | The HTTP address as two flags; `--http` wins. |
| `--socket <path>` | `$SUPERFLUID_HOME/superfluid.sock` | Native session API socket. Falls back to `$TMPDIR/superfluid-<uid>.sock` (`%TEMP%\superfluid-0.sock` on Windows) when the default path is too long for a unix socket. |
| `--sessions <dir>` | `$SUPERFLUID_HOME/sessions` | Session store: log, parks, media, files, batches. One server per directory. |
| `--api-key <key>` | none | Require `Authorization: Bearer <key>` or `X-Api-Key` on every route but `/health`. `ps` shows it to every user; prefer `--api-key-file` or `SUPERFLUID_API_KEY`. |
| `--api-key-file <path>` | | The key, read from this file with the whitespace around it trimmed; a missing or empty file is refused, one group or others can read is warned about. Refused beside `--api-key`. With neither flag, `SUPERFLUID_API_KEY` gives the key. |
| `--key-policy <file.json>` | none | Per-key class, rate, concurrency and admin rights; turns authentication on. See [Security](../deployment/security.md#key-policy). |
| `--rate-limit <rpm>` | 0 (off) | Requests per minute per client IP. |
| `--drain-timeout <sec>` | 60 | On `SIGUSR1` (`superfluid stop --drain`, or `Ctrl+Break` on Windows), how long in-flight requests get before exit. |
| `--nonstream-keepalive <sec>` | 0 (off) | Write a space every `<sec>` into a pending non-streaming response. |
| `--web <127.0.0.1:port>` | off | Loopback browser transport for the [session API](session_api.md), with a minted token. |
| `--web-origin <url>` | none | An allowed `Origin` for `--web`; repeatable. |

### Generation

| flag | default | description |
|---|---|---|
| `--max-context <N>` | auto | Context window per lane, floor 512. `auto` sizes it for the device: the memory left after the weights and a reserve, 60% of it for KV, divided over the lanes, at least 4096; one conversation may grow past its lane's share into what the others leave, up to the model's trained window. `llamacpp` sizes on Metal and on CUDA with a dedicated GPU, `mlx` on Metal; elsewhere, for models on two runtimes, and with `--model-dir` the window is 8192 and startup says why. |
| `--max-batch <N>` | 8 | Concurrent decode lanes. Alias `--max-batch-size`. |
| `--max-tokens <N>` | fill the context | Generation cap for requests that set none. |
| `--kv-bits <N>` | 0 (auto) | KV cache type: 4 (q4_0), 8 (q8_0), 16 (f16) or 84 (K q8_0 / V q4_0). `basert` only. |
| `--dialect <name>` | `auto` | Chat codec: `auto`, `chatml`, `qwen4`, `template`, `atem` or `raw`. See [Chat templates](../features/chat_templates.md). |
| `--tool-call-parser <name>` | `auto` | Override the tool-call format: `json`, `atem`, `gemma`, `harmony` or `glm`; must agree with the template. |
| `--temperature <F>` | model default | Default temperature, 0-2. |
| `--top-p <F>` | model default | Default nucleus truncation, 0-1. |
| `--top-k <N>` | model default | Default top-k truncation. |
| `--min-p <F>` | model default | Default min-p truncation, 0-1. |
| `--repeat-penalty <F>` | model default, else 1.0 | Default repetition penalty, 0-2; 1.0 disables. |
| `--presence-penalty <F>` | 0 (off) | Default presence penalty, -2 to 2, for models on the `basert` runtime. |

Sampling flags apply only to requests that name no value of their own. See [Sampling](../features/sampling.md).

### Sessions and caching

| flag | default | description |
|---|---|---|
| `--park` / `--no-park` | off | Seal a finishing session's KV to disk and resume from it later. |
| `--park-lossy` | off | Park in the lossy Q8 tier (about half the size). Implies `--park` and `--kv-bits 16`. |
| `--park-budget-gb <N>` | 20 | Size bound per park directory, oldest evicted first; 0 disables the sweep. |
| `--sessions-cache` | off | Start a fresh session log on every start (the old one kept as `wal.log.prev`). Not with `--park`. |
| `--tool-lease-ms <N>` | 0 (none) | Deadline for every tool call; a later result is recorded as expired. |
| `--prefix-blob-budget-mb <N>` | engine default | Recurrent-state snapshot cache on hybrid models (`basert`). |

See [Sessions](../features/sessions.md).

### Files API

| flag | default | description |
|---|---|---|
| `--files-max-bytes <N>` | unbounded | Refuse a `/v1/files` upload past this many stored bytes. |
| `--files-expiry <sec>` | never | Delete a file this long after upload. |
| `--files-sweep <sec>` | 300 | How often the expiry sweep runs. |

### Scheduling and QoS

| flag | default | description |
|---|---|---|
| `--tick-decode-budget <N>` | 0 (`--max-batch` × 32) | Decode tokens per tick across all lanes. |
| `--tick-target-ms <N>` | 2000 | Tick duration while every lane is busy (250 max on `llamacpp`, `mlx`). |
| `--prefill-budget <N>` | 4096 | Prompt tokens per tick, 64-4096; `0` is adaptive. A number given bounds every tick. Not given, a prompt with nothing running beside it may take one whole engine chunk a tick where the engine prefills more than 4096 tokens in one forward. |
| `--starvation-ticks <N>` | 8 | Ticks before a starved lane is served first; also the queue aging period. |
| `--class-lanes <class>=N[,...]` | uncapped | Lane cap per QoS class, e.g. `background=2,agent=6`. |
| `--http-default-qos <class>` | `agent` | Class for HTTP requests that name none. |
| `--no-http-qos-header` | honoured | Ignore the client's `x-superfluid-qos` header. |
| `--http-allow-batch-invariant` | off | Allow `x-superfluid-batch-invariant` requests. |
| `--worker-process` / `--no-worker-process` | on | Run each model in its own worker process. Off only for a single model on a linked runtime. |
| `--os-pressure` / `--no-os-pressure` | on | React to OS memory pressure. |
| `--pressure-high <pct>` | 85 | KV pool occupancy that triggers cache eviction. |
| `--pressure-low <pct>` | 70 | Occupancy eviction brings it down to. |
| `--pin-budget-pct <pct>` | 50 | Share of the pool pinned prefixes may hold; 0 records pins without enforcing. |

See [Scheduling](../features/scheduling.md).

### Speculative decoding

| flag | default | description |
|---|---|---|
| `--speculate <directive>` | `auto` on `basert`, else off | `auto`, `mtp-head`, `prompt-lookup`, `dflash:<path>`, `dspark:<path>`, `eagle3:<path>`, `draft-model:<path>`, a drafter `.base` path, or `off`. On `llamacpp` and `mlx`, only `prompt-lookup` (and `auto`). The default `auto` pulls the drafter the hub catalog marks for the model, as a named one does. |
| `--spec-draft-tokens <N>` | per strategy | Draft depth, 1-15. |
| `--spec-adaptive` / `--no-spec-adaptive` | on | Adapt depth per lane count. |
| `--spec-min-yield <F>` | 0.75 | Accepted tokens per round below which a request stops drafting; 0 disables. |
| `--spec-yield-rounds <N>` | 24 | Rounds observed before the yield floor is judged. |
| `--spec-throughput-gate` / `--no-spec-throughput-gate` | on | Turn speculation off at lane counts where it loses. |
| `--spec-gate-probe-tokens <N>` | 16 | Length of a plain-decode probe. |
| `--spec-min-speedup <F>` | 1.08 | Speed-up the gate requires. |
| `--spec-gate-reprobe <N>` | 32 | Requests after an abandonment before re-measuring; 0 makes it final. |
| `--spec-gate-reprobe-max <N>` | 1024 | Cap on the doubling re-probe window. |
| `--spec-max-temperature <F>` | none | Cap a temperature that comes from the model's default while speculating. |
| `--dspark-confidence <F>` | engine default | DSpark confidence threshold. |
| `--spec-bitexact` / `--no-spec-bitexact` | off | Make speculative and plain decoding bit-exact (slower). |
| `--spec-deterministic` / `--no-spec-deterministic` | engine default | Keep, or give up, the fixed repeatable rounds the engine pins a strategy to (a DFlash 2 drafter on a Qwen4 model). Pinned, the adaptive depth and the speed gates are off whatever their flags say. Repeatable is for one request at a time and is not bit-exact: see the limits under [Gates](../features/speculative_decoding.md#gates). |

See [Speculative decoding](../features/speculative_decoding.md).

### Code completion (FIM)

| flag | default | description |
|---|---|---|
| `--fim-model <path>` | none | A dedicated fill-in-the-middle model in its own worker. |
| `--fim-max-context <N>` | min(window, 8192) | The FIM model's window. |
| `--fim-max-batch <N>` | 2 | The FIM model's lanes. |
| `--completion-deadline-ms <N>` | 0 (none) | A completion that cannot start in time expires. Alias `--request-timeout`. |
| `--completion-rate <F>` | 10 | Completions per second per client; 0 is unmetered. |
| `--completion-burst <N>` | 20 | Burst a client may send back to back. |

### Logging and telemetry

| flag | default | description |
|---|---|---|
| `--log-filter <directive>` | `info` | `EnvFilter` syntax, e.g. `superfluid_daemon::scheduler=debug,info`. |
| `-v`, `--verbose` | | Same as `--log-filter debug`. |
| `--log-dir <dir>` | stderr | JSON log files `superfluid.<n>.jsonl` (64 MiB each, 8 kept). |
| `--log-file <path>` | none | Redirect stderr to this file (append). |
| `--log-format <text\|json>` | `text` | `json`: every stderr line is one JSON event, for a program that runs `serve` ([Start-up events](events.md)). Also `SUPERFLUID_LOG_FORMAT`. |
| `--tui` / `--no-tui` | on in a terminal | Live monitor in the terminal. |
| `--otlp-metrics <url>` | off | Push metrics to `<url>/v1/metrics` (`http://` only). |
| `--otlp-interval-ms <N>` | 15000 | Metrics push interval. |
| `--otlp-endpoint <url>` | off | Push operational spans to `<url>/v1/traces` (`http://` only). |
| `--otlp-header <k=v>` | none | Header on every export; repeatable. |
| `--otlp-service-name <s>` | `superfluid` | `service.name` resource attribute. |
| `--otlp-filter <directive>` | `info,superfluid_daemon::scheduler=debug` | Which spans export. |
| `--otlp-queue <N>` | 8192 | Span queue; full drops spans. |
| `--otlp-batch-ms <N>` | 1000 | Span batch interval. |
| `--otlp-timeout-ms <N>` | 5000 | Export request timeout. |

See [Observability](../deployment/observability.md).

### Fleet head

| flag | default | description |
|---|---|---|
| `--fleet <host:port>[,...]` | off | Serve as a fleet head over these `superfluid-noded` nodes. |
| `--fleet-listen <addr:port>` | off | Take nodes that join (`superfluid node join`), announced on the local network. |
| `--fleet-auth <path>` | `$SUPERFLUID_HOME/fleet/token` | The fleet token; the links to the nodes are encrypted with it. |
| `--fleet-policy <policy>` | `load-aware` | Placement: `load-aware`, `least-loaded` or `round-robin`. |
| `--fleet-pool-high <pct>` | 90 | KV occupancy at which `load-aware` routes around a node. |
| `--fleet-conns-per-node <N>` | the node's lanes | Connections, and so concurrent generations, per node. |

See [Distributed serving](distributed_serving.md).

### Retired flags

Flags from earlier releases are accepted with a notice naming what replaced them: `--paged-kv`, `--prefix-cache`, `--continuous-batching [N]`, `--prefix-cache-file`, `--prefix-cache-save-interval`, `--files-dir`, `--media-dir`, `--metallib`, `--prefill-chunk`, `--gpu-wait-timeout-ms`, `--decode-replay`, `--paged-weights`, `--no-paged-weights-retry`, `--no-baked-decode`.

## `superfluid launch`

```sh
superfluid launch [--json]                          # list the agents and whether each is installed
superfluid launch <agent> [--model <m>] [--http <addr:port>] [--api-key <key>] [--print] [-- <agent args>...]
```

Runs `claude`, `codex`, `pi`, `opencode`, `hermes`, `cline`, `openclaw` or the `ollama` CLI pointed at the server on `--http`, starting `superfluid serve <model>` in the background when nothing answers there and the address is this machine's. At another machine's address it starts nothing and says why it got no answer (on macOS, with a hint when the terminal app is not allowed on the local network). That server's log goes to `$SUPERFLUID_HOME/logs/serve.log`. `--http` defaults to `$SUPERFLUID_HTTP`, else `127.0.0.1:8453`; `--api-key` to `$SUPERFLUID_API_KEY`. `--model` defaults to the model `launch` last started a server with. `--print` shows what would run; arguments after `--` go to the agent. See [Superfluid launch](../integrations/index.md).

`superfluid launch --json` prints the list as one JSON object: `schema` (1; a key is only added under the same number), `agents` (each with `name`, `aliases`, `title`, `binary`, `installed`, `path`, where on `PATH` it was found or null, and `install`), `server` (`pid` and `address` of the server `launch` started, or null) and `last_model` (the model `launch` starts a server with when none answers, or null). With an agent, `--json` is refused.

## `superfluid stop`

```sh
superfluid stop                       # end the server `launch` started
superfluid stop --drain               # ask it to drain, and wait for it to exit
superfluid stop --drain --pid <pid>   # ask a server you started yourself
```

Sends the server `launch` started SIGTERM, which ends it without draining: in-flight requests are cut. It then waits up to 90 s for the process to exit. A server started with `superfluid serve` is not touched.

With `--drain` the server is asked to drain instead (see [Quickstart](../getting_started/quickstart.md#stop)), and the command waits until it has exited. `--pid` names a server you started yourself, or a `superfluid node join` node, which drains the same way ([Failure handling](distributed_serving.md#failure-handling)): what `kill -USR1 <pid>` does, and the way to ask on Windows, which has no signal to send.

## `superfluid runtimes`

```sh
superfluid runtimes [<model>] [--json]
```

Without a model: one row per runtime and install, with state (`ready`, `not installed`, `broken`, `missing`), version, the newest version its adapter installs on its own here (`INSTALLABLE`, marked `(installed)` when an install of it exists; `superfluid runtime versions <id>` lists them all), formats, device and worker location, then each problem with its fix. `INSTALLABLE` is a version the adapter lists, or an installed one newer than all of them that the adapter installs without `--untested` all the same: for basert, a release that states this build's engine ABI, which `superfluid runtime install basert` takes with no version from the release listing (`superfluid runtimes` itself asks the network nothing). The device column gives its memory budget, what the runtime plans a model and its KV cache against there, by the same rule for every runtime: a share of the device's working set, 85% on Apple silicon. The worker column names an install by its name in the runtimes directory (`installed: mlx/0.32.4-metal`) and a worker of Superfluid's own by where it came from (`built in`, `shipped with superfluid`, `beside superfluid`); the release's directory and the runtimes directory are printed once below the table, and your home directory as `~`. With a model: which runtime reads it and what that runtime serves and refuses; exits 1 when none here serves it.

With `--json`, a runtime's row carries `installable`, the versions its adapter installs on its own here, newest first; `worker.path`, the worker's whole path; and per device `memory`, the device's memory as the runtime reads it (llama.cpp's device total, MLX's recommended working set, baseRT's own budget), beside `budget`, the figure the table shows (0 where the runtime plans nothing, such as llama.cpp's CPU); a ready runtime's row carries `abi` when the runtime states a contract number (baseRT's engine ABI) and `options` when the runtime takes knobs of its own on `serve` (each with `name`, `kind`, `choices`, `least` and `most` when the value is bounded, `default` and `about`), and the `basert` row carries `requires`, what this build was built for, whether or not an engine was found. See [Hosting Superfluid in another product](hosts.md).

## `superfluid runtime`

```sh
superfluid runtime versions <id> [--json]
superfluid runtime install <id> [--version V] [--backend B] [--from <url|path>] [--sha256 H] [--untested] [--dry-run]
superfluid runtime update <id>
superfluid runtime repair <id> [<install>]
superfluid runtime remove <id> [<install> | --all]
superfluid runtime use <id> <install> | --auto
superfluid runtime options <id> [--json]
```

`repair`, `remove` and `use` also take an install as `<id>@<install>`, the way `superfluid runtimes` lists one in its RUNTIME column: `superfluid runtime remove basert@0.3.0-metal` is `superfluid runtime remove basert 0.3.0-metal`, and two installs named both ways are refused. The other actions take the id alone and say so.

`remove <id>` with no install removes the runtime's only install; when it has more, it names them and removes nothing, and `--all` removes every one. The bare id is also how `superfluid runtimes` lists the default install.

An install a running server uses (its worker, or a library it loaded) is neither replaced (`install`, `repair`) nor removed (`remove`) until that server stops; the refusal names its pid. Run in a terminal, `install`, `update`, `repair`, `remove` and `use` may first make an automatic update ([Updating Superfluid](updating.md#automatic-updates)).

See [Runtimes](../models/runtimes.md#managing-installs). `options` lists the knobs the runtime takes on `serve` as `--<id>-<name> <value>`, with the shape of each value and its default. It answers before the runtime is installed or runs here, from the adapter that would install it, so `--llamacpp-lib` can be found when the runtime needs it; see [per-runtime options](../models/runtimes.md#per-runtime-options).

## `superfluid models`

```sh
superfluid models [--catalog] [--refresh] [--json]
```

Lists the models pulled here, with their id, runtime, size and path. A pull that succeeds records the model in `$SUPERFLUID_HOME/pulls/`. A model whose path is gone is listed as `missing: <path>`; `superfluid serve <id>` pulls it again. A model pulled before Superfluid kept these records is marked `*`: its id is read back from its lock's name, with the hub catalog's help, and its runtime, size and path are not known. A last line counts the hub catalog's variants and models, how many of them are downloaded here, and when the copy here was fetched.

| flag | meaning |
|---|---|
| `--catalog` | list the hub catalog's models instead (`id:quant`, size, architecture, backend), marking those downloaded here |
| `--refresh` | fetch the hub catalog now; if that fails, list the copy kept here and exit 1 |
| `--json` | print one JSON document with both lists, whatever `--catalog` says |

Without `--refresh` the command never fetches the catalog. `serve` refreshes the copy at `$SUPERFLUID_HOME/cache/hub-catalog.json` once a day.

```json
{"schema": 1, "downloaded": [...], "catalog_updated": "2026-11-06", "catalog_fetched": 1762905600, "catalog": [...]}
```

Each `downloaded` entry has `id` (as pulled, `:tag` included), `served_name`, `runtime`, `path`, `size` (bytes), `pulled_at` (Unix seconds), `exists` and `id_guessed`. A guessed entry has `null` for what its lock does not say. Each `catalog` entry has the fields the cached catalog has, plus `downloaded`. `catalog_updated` is the catalog's own date and `catalog_fetched` is when the copy here was fetched (Unix seconds).

A size counts each file once and follows links to files wherever they lead, so a Hugging Face snapshot whose weights live in the shared `blobs/` directory is counted in full.

## `superfluid compat`

```sh
superfluid compat [--json]
```

What this build was built and tested for, per runtime: for `basert`, the baseRT header version it carries, the engine ABI number it checks at load, the line accepted without one and the engines it installs on its own; for `llamacpp` and `mlx`, the upstream versions the shipped adapter installs on its own. Each shipped adapter answers `superfluid-worker-<id> compat --json` for its part; one that fails or does not answer within a minute is reported under its runtime as `error`, with the last lines it wrote to stderr, and `superfluid compat` then exits 1 after printing the rest. A release carries the same JSON beside its tarball as `compat.json`. See [Hosting Superfluid in another product](hosts.md). For one runtime on this machine, `superfluid runtime versions <id>` says which of those versions install here.

## `superfluid self`

```sh
superfluid self update [--version <v>] [--dry-run] [--yes]
superfluid self check
superfluid self list
superfluid self use <v>
superfluid self auto-update [on|off]
superfluid self auto-update wait <days>
superfluid self install --from <dir> [--prefix <dir>]
```

`update` installs the newest release that fits this machine beside the current one, proves it starts, and makes it current; the version it replaced stays for `use`. For a copy a package manager or basert installed, it runs that one's update instead (asking first, or with `--yes`). `check` asks whether a newer release is out and, when an automatic update would take another under the wait, which. `auto-update on|off` turns automatic updates on or off (kept in `$SUPERFLUID_HOME/settings.json`), and with neither says whether they are on and, when not, what turns them off, and the wait; `auto-update wait <days>` makes automatic updates wait that many days after a release (0, the default, installs a release as soon as it is out); any command takes `--no-update` for one run without them. `install` places an unpacked release, which is what the install script runs. On Windows, where an ordinary user may make no symbolic link, `current` is a file that holds the version's name, and each command on `PATH` is a small launcher that runs the current version's program; a package manager's copy has its update command named there, not run. See [Updating Superfluid](updating.md).

## `superfluid session`

```sh
superfluid session inspect <id> [--socket <path>] [--json]
superfluid session export <id> [--socket <path>] [--format jsonl|otlp-jsonl] [--out <dir>] \
    [--include-content] [--model <name>] [--endpoint <otlp-http-url> [--allow-content-egress]]
```

`inspect` prints a session's summary and events. `export` writes its events as JSONL (the default) or OTLP trace lines, or pushes them to a collector. Content is omitted unless `--include-content`, and leaves the host only with `--allow-content-egress`. `--socket` defaults to `$SUPERFLUID_HOME/superfluid.sock`. See [Sessions](../features/sessions.md#command-line-tools).

## `superfluid media`

```sh
superfluid media put <file> [--socket <path>]    # store a file, print its hash
superfluid media gc [--socket <path>]            # sweep blobs no session references
```

## `superfluid top`

```sh
superfluid top [--api-key <key> | --api-key-file <path>] [<host:port> ...]
```

Live per-node view over each server's `/metrics`. A [fleet head](distributed_serving.md)'s address stands for every node joined to it, and rows appear and go as nodes join and leave. With no address, `top` finds a fleet head on the local network: one of this machine's fleet token if a token is here, else one that announces no network, else any. A keyed server needs its key (`--api-key`, `--api-key-file` or `SUPERFLUID_API_KEY`), else it shows as `401`. `q` or `Esc` quits.

## `superfluid-workerd` and `superfluid-noded`

`superfluid-workerd` is the worker the daemon spawns per model; you do not run it to serve. `superfluid-workerd check --engine <id>` prints the runtime report `superfluid runtimes` reads. Installed runtimes ship their own workers (`superfluid-worker-llamacpp`, `-mlx`, `-basert`) with the same interface; see [Writing a runtime adapter](../design/adapters.md#the-worker-executable).

`superfluid-noded` is the fleet node agent; its flags are in [Distributed serving](distributed_serving.md#run-a-node).
