//! `superfluid launch <agent>`: run a coding agent pointed at a local server, starting one when
//! none answers. Each agent is a row of [`AGENTS`] whose [`Plan`] is what would run.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::cli::DEFAULT_HTTP;

/// The server an agent is pointed at.
#[derive(Debug, Clone)]
pub struct Target {
    /// `http://host:port`, no trailing slash.
    pub base: String,
    /// The served model id the agent asks for.
    pub model: String,
    /// The server's context window per conversation, when it says.
    pub n_ctx: Option<u64>,
    /// The key the server wants, when it runs behind `--api-key`.
    pub api_key: Option<String>,
}

impl Target {
    /// What the agent sends as its API key: the server's, or a placeholder for a keyless server
    /// (agents refuse to start without one).
    fn key(&self) -> &str {
        self.api_key.as_deref().unwrap_or("superfluid")
    }
}

/// What `launch` runs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    /// Variables set only where the user's environment does not already set them.
    pub env_default: Vec<(String, String)>,
    /// Variables removed from the agent's environment.
    pub env_remove: Vec<String>,
    /// Commands of the agent's own run before it starts, each to success (setup it does itself).
    pub before: Vec<Vec<String>>,
    /// Files written before the agent starts (config the agent reads by path), in launch's own
    /// directory: launch never edits an agent's own config.
    pub files: Vec<(PathBuf, String)>,
    /// Lines printed before the agent starts.
    pub notes: Vec<String>,
}

pub struct Agent {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub title: &'static str,
    pub binary: &'static str,
    /// The command that installs the agent, in the shell of the platform this is built for
    /// (PowerShell on Windows), or the page to get it from when no command does.
    pub install: &'static str,
    plan: fn(&Target, &[String]) -> Plan,
}

pub const AGENTS: &[Agent] = &[
    Agent {
        name: "claude",
        aliases: &["claude-code"],
        title: "Claude Code",
        binary: "claude",
        install: if cfg!(windows) { "irm https://claude.ai/install.ps1 | iex" } else { "curl -fsSL https://claude.ai/install.sh | bash" },
        plan: claude,
    },
    Agent {
        name: "codex",
        aliases: &["codex-cli"],
        title: "Codex",
        binary: "codex",
        install: "npm install -g @openai/codex",
        plan: codex,
    },
    Agent {
        name: "pi",
        aliases: &["pi-coding-agent"],
        title: "pi",
        binary: "pi",
        install: "npm install -g @earendil-works/pi-coding-agent",
        plan: pi,
    },
    Agent {
        name: "opencode",
        aliases: &[],
        title: "OpenCode",
        binary: "opencode",
        install: if cfg!(windows) { "npm install -g opencode-ai" } else { "curl -fsSL https://opencode.ai/install | bash" },
        plan: opencode,
    },
    Agent {
        name: "hermes",
        aliases: &["hermes-agent"],
        title: "Hermes Agent",
        binary: "hermes",
        install: if cfg!(windows) {
            "irm https://hermes-agent.nousresearch.com/install.ps1 | iex"
        } else {
            "curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash"
        },
        plan: hermes,
    },
    Agent {
        name: "cline",
        aliases: &["cline-cli"],
        title: "Cline",
        binary: "cline",
        install: "npm install -g cline",
        plan: cline,
    },
    Agent {
        name: "openclaw",
        aliases: &["clawdbot", "moltbot"],
        title: "OpenClaw",
        binary: "openclaw",
        install: "npm install -g openclaw@latest",
        plan: openclaw,
    },
    Agent {
        name: "ollama",
        aliases: &[],
        title: "Ollama CLI",
        binary: "ollama",
        install: "https://ollama.com/download",
        plan: ollama,
    },
];

/// Claude Code over the Anthropic Messages API; every model tier is the served model.
fn claude(t: &Target, extra: &[String]) -> Plan {
    let mut env = vec![
        ("ANTHROPIC_BASE_URL".to_string(), t.base.clone()),
        ("ANTHROPIC_AUTH_TOKEN".to_string(), t.key().to_string()),
    ];
    for var in [
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
    ] {
        env.push((var.to_string(), t.model.clone()));
    }
    // Without this a per-session line at the top of the system prompt defeats prefix reuse.
    env.push(("CLAUDE_CODE_ATTRIBUTION_HEADER".to_string(), "0".to_string()));
    let mut notes = Vec::new();
    // Told the server's window, so a smaller one compacts in time.
    if let Some(n) = t.n_ctx {
        env.push(("CLAUDE_CODE_MAX_CONTEXT_TOKENS".to_string(), n.to_string()));
    }
    if let Some(n) = t.n_ctx.filter(|&n| n < 200_000) {
        env.push(("CLAUDE_CODE_AUTO_COMPACT_WINDOW".to_string(), n.to_string()));
        if n < 32_768 {
            notes.push(format!(
                "the server's context window is {n} tokens; Claude Code's first request alone is about 17k. \
                 Restart the server with --max-context 65536 or more."
            ));
        }
    }
    Plan {
        program: "claude".into(),
        args: extra.to_vec(),
        env,
        // Auto mode's permission classifier runs on Anthropic's servers unless told otherwise.
        env_default: vec![("CLAUDE_CODE_AUTO_MODE_SERVER".into(), "0".into())],
        // An API key in the environment would be sent beside the token above.
        env_remove: vec!["ANTHROPIC_API_KEY".into()],
        notes,
        ..Plan::default()
    }
}

/// The window an agent is told when the server does not say.
const FALLBACK_WINDOW: u64 = 128_000;

/// A TOML string (`-c key=value` values are TOML).
fn toml_str(s: &str) -> String {
    serde_json::to_string(s).expect("a string serializes")
}

/// Codex over the Responses API: a provider declared with `-c` overrides and a one-model catalog
/// carrying the window. Hosted web search is off; `apply_patch` is sent as a function.
fn codex(t: &Target, extra: &[String]) -> Plan {
    let catalog = state_dir().join("codex-models.json");
    let entry = serde_json::json!({
        "slug": t.model,
        "display_name": t.model,
        "context_window": t.n_ctx.unwrap_or(FALLBACK_WINDOW),
        "shell_type": "default",
        "visibility": "list",
        "supported_in_api": true,
        "priority": 0,
        "truncation_policy": {"mode": "bytes", "limit": 10000},
        "input_modalities": ["text"],
        "base_instructions": "",
        "support_verbosity": false,
        "supports_parallel_tool_calls": false,
        "supports_reasoning_summaries": false,
        "supported_reasoning_levels": [],
        "experimental_supported_tools": [],
    });
    let text = serde_json::to_string_pretty(&serde_json::json!({"models": [entry]})).expect("json") + "\n";
    let mut args = Vec::new();
    for (k, v) in [
        ("model_provider", toml_str("superfluid")),
        ("model_providers.superfluid.name", toml_str("Superfluid")),
        ("model_providers.superfluid.base_url", toml_str(&format!("{}/v1", t.base))),
        ("model_providers.superfluid.wire_api", toml_str("responses")),
        ("model_providers.superfluid.env_key", toml_str("SUPERFLUID_LAUNCH_KEY")),
        ("model_catalog_json", toml_str(&catalog.to_string_lossy())),
        ("web_search", toml_str("disabled")),
    ] {
        args.push("-c".to_string());
        args.push(format!("{k}={v}"));
    }
    args.push("-m".into());
    args.push(t.model.clone());
    args.extend(extra.iter().cloned());
    Plan {
        program: "codex".into(),
        args,
        env: vec![("SUPERFLUID_LAUNCH_KEY".into(), t.key().to_string())],
        files: vec![(catalog, text)],
        ..Plan::default()
    }
}

/// pi over Chat Completions, through a provider an extension loaded for this run registers.
fn pi(t: &Target, extra: &[String]) -> Plan {
    let ext = state_dir().join("pi-superfluid.ts");
    let window = t.n_ctx.unwrap_or(FALLBACK_WINDOW);
    let provider = serde_json::json!({
        "name": "Superfluid",
        "baseUrl": format!("{}/v1", t.base),
        "apiKey": t.key(),
        "api": "openai-completions",
        "models": [{
            "id": t.model,
            "name": t.model,
            "reasoning": false,
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": window,
            "maxTokens": window.min(16_384),
        }],
    });
    let text = format!(
        "// Written by `superfluid launch pi` for one run: the server at {}.\n\
         export default function (pi: any) {{\n  pi.registerProvider(\"superfluid\", {});\n}}\n",
        t.base,
        serde_json::to_string_pretty(&provider).expect("json").replace('\n', "\n  ")
    );
    let mut args = vec!["-e".to_string(), ext.to_string_lossy().into_owned()];
    args.extend(["--provider".into(), "superfluid".into(), "--model".into(), t.model.clone()]);
    args.extend(extra.iter().cloned());
    Plan { program: "pi".into(), args, files: vec![(ext, text)], ..Plan::default() }
}

/// OpenCode over Chat Completions, through a provider passed in `OPENCODE_CONFIG_CONTENT`.
fn opencode(t: &Target, extra: &[String]) -> Plan {
    let window = t.n_ctx.unwrap_or(FALLBACK_WINDOW);
    let mut models = serde_json::Map::new();
    models.insert(
        t.model.clone(),
        serde_json::json!({"name": t.model, "limit": {"context": window, "output": window.min(16_384)}}),
    );
    let config = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {"superfluid": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Superfluid",
            "options": {"baseURL": format!("{}/v1", t.base), "apiKey": t.key()},
            "models": models,
        }},
        "model": format!("superfluid/{}", t.model),
    });
    Plan {
        program: "opencode".into(),
        args: extra.to_vec(),
        env: vec![("OPENCODE_CONFIG_CONTENT".into(), config.to_string())],
        ..Plan::default()
    }
}

/// Hermes over Chat Completions, through its `custom` provider at `CUSTOM_BASE_URL`; a key is
/// sent only beside an `OPENAI_BASE_URL` naming this server.
fn hermes(t: &Target, extra: &[String]) -> Plan {
    let v1 = format!("{}/v1", t.base);
    let mut env = vec![("CUSTOM_BASE_URL".to_string(), v1.clone())];
    if let Some(key) = &t.api_key {
        env.push(("OPENAI_BASE_URL".into(), v1));
        env.push(("OPENAI_API_KEY".into(), key.clone()));
    }
    let mut notes = Vec::new();
    if let Some(n) = t.n_ctx.filter(|&n| n < 64_000) {
        notes.push(format!(
            "the server's context window is {n} tokens; Hermes refuses a model with less than 64000. \
             Restart the server with --max-context 65536 or more."
        ));
    }
    let mut args = vec!["--provider".to_string(), "custom".into(), "-m".into(), t.model.clone()];
    args.extend(extra.iter().cloned());
    Plan { program: "hermes".into(), args, env, notes, ..Plan::default() }
}

/// Cline over Chat Completions, through a provider settings file of launch's own named by
/// `CLINE_PROVIDER_SETTINGS_PATH`. It needs an `updatedAt`, and no `-P`/`-m` (saved over the file).
fn cline(t: &Target, extra: &[String]) -> Plan {
    // RFC 3339 to the millisecond, as Cline writes it.
    let mut updated = crate::ollama::timestamp(std::time::SystemTime::now());
    updated.truncate(23);
    updated.push('Z');
    let path = state_dir().join("cline-providers.json");
    let settings = serde_json::json!({
        "version": 1,
        "lastUsedProvider": "openai-compatible",
        "modes": {},
        "providers": {"openai-compatible": {
            "settings": {
                "provider": "openai-compatible",
                "apiKey": t.key(),
                "model": t.model,
                "baseUrl": format!("{}/v1", t.base),
            },
            "updatedAt": updated,
            "tokenSource": "manual",
        }},
    });
    let text = serde_json::to_string_pretty(&settings).expect("json") + "\n";
    Plan {
        program: "cline".into(),
        args: extra.to_vec(),
        env: vec![("CLINE_PROVIDER_SETTINGS_PATH".into(), path.to_string_lossy().into_owned())],
        files: vec![(path, text)],
        ..Plan::default()
    }
}

/// The OpenClaw profile launch keeps, apart from the user's own.
const OPENCLAW_PROFILE: &str = "superfluid";

/// OpenClaw over Chat Completions: the provider and default model are set in launch's own profile
/// with `config set`, then `tui --local` opens (or the arguments after `--`).
fn openclaw(t: &Target, extra: &[String]) -> Plan {
    let window = t.n_ctx.unwrap_or(FALLBACK_WINDOW);
    let provider = serde_json::json!({
        "baseUrl": format!("{}/v1", t.base),
        "apiKey": t.key(),
        "api": "openai-completions",
        "models": [{
            "id": t.model,
            "name": t.model,
            "input": ["text"],
            "reasoning": false,
            "contextWindow": window,
            "maxTokens": window.min(16_384),
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        }],
    });
    let profile = |rest: &[&str]| -> Vec<String> {
        ["--profile", OPENCLAW_PROFILE].iter().chain(rest).map(|s| s.to_string()).collect()
    };
    let mut before = Vec::new();
    let config = std::env::home_dir().map(|h| h.join(format!(".openclaw-{OPENCLAW_PROFILE}")).join("openclaw.json"));
    if !config.is_some_and(|c| c.exists()) {
        before.push(profile(&["setup", "--baseline"]));
    }
    before.push(profile(&["config", "set", "models.providers.superfluid", &provider.to_string(), "--strict-json"]));
    before.push(profile(&["config", "set", "agents.defaults.model.primary", &format!("superfluid/{}", t.model)]));
    let mut args = profile(&[]);
    if extra.is_empty() {
        args.extend(["tui".to_string(), "--local".to_string()]);
    } else {
        args.extend(extra.iter().cloned());
    }
    Plan { program: "openclaw".into(), args, before, ..Plan::default() }
}

/// The `ollama` command line with `OLLAMA_HOST` set to the server: `run <model>`, or the
/// arguments after `--`.
fn ollama(t: &Target, extra: &[String]) -> Plan {
    let host = t.base.trim_start_matches("http://").to_string();
    let args = if extra.is_empty() { vec!["run".to_string(), t.model.clone()] } else { extra.to_vec() };
    Plan { program: "ollama".into(), args, env: vec![("OLLAMA_HOST".into(), host)], ..Plan::default() }
}

pub fn find(name: &str) -> Option<&'static Agent> {
    AGENTS.iter().find(|a| a.name == name || a.aliases.contains(&name))
}

pub const HELP: &str = "Run a coding agent against a local model.

Usage: superfluid launch <agent> [options] [-- <agent arguments>...]
       superfluid launch [--json]   List the agents and whether each is installed

  Agents: claude, codex, pi, opencode, hermes, cline, openclaw, ollama (its CLI's chat).

  Points the agent at the server on --http. When none answers there, starts
  `superfluid serve <model>` in the background first (its log goes to
  $SUPERFLUID_HOME/logs/serve.log) and leaves it running; `superfluid stop` stops it.
  The model is --model, or the one launch last started a server with. An --http of
  another machine is never started on: launch says why it got no answer there.

Options:
  --model <path|org/model[:tag]>   The model to serve, and the one the agent uses on a server
                                   that serves several [default: the server's first]
  --http <addr:port>               The server [default: $SUPERFLUID_HTTP, else 127.0.0.1:8453]
  --api-key <key>                  The server's key, for one behind --api-key
                                   [default: $SUPERFLUID_API_KEY]
  --print                          Print what would run instead of running it
  --json                           With no agent: print the list as JSON, with where each
                                   agent is installed, the server launch started and the
                                   model it starts one with

Examples:
  superfluid launch claude --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
  superfluid launch claude -- --continue
";

pub const STOP_HELP: &str = "Stop the server `superfluid launch` started.

Usage: superfluid stop [--drain [--pid <pid>]]

  Ends it without draining (SIGTERM; in-flight requests are cut) and waits up to 90 s for it
  to exit. A server you started yourself with `superfluid serve` is yours to stop.

  --drain        Ask it to drain instead: it stops accepting connections, gives in-flight
                 requests its --drain-timeout, and exits. This waits for that.
  --pid <pid>    With --drain: the server or `superfluid node join` node to ask, one you
                 started yourself. What `kill -USR1 <pid>` does, and the way to ask on
                 Windows, where one with a console also drains on Ctrl+Break. A node takes
                 no new work from its head, lets what it runs finish within its
                 --drain-timeout, and exits.
";

#[derive(Debug, Default, PartialEq)]
struct Args {
    agent: Option<String>,
    model: Option<String>,
    http: Option<String>,
    api_key: Option<String>,
    print: bool,
    json: bool,
    extra: Vec<String>,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut out = Args::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        let mut value = |flag: &str| inline.clone().or_else(|| it.next().cloned()).ok_or(format!("{flag} needs a value"));
        match flag {
            "--" => {
                out.extra = it.cloned().collect();
                break;
            }
            "--model" => out.model = Some(value(flag)?),
            "--http" => out.http = Some(value(flag)?),
            "--api-key" => out.api_key = Some(value(flag)?),
            "--print" => out.print = true,
            "--json" => out.json = true,
            f if f.starts_with('-') => {
                let known = ["--model", "--http", "--api-key", "--print", "--json"];
                return Err(match crate::cli::suggest(f, known) {
                    Some(s) => format!("unknown flag {f} (did you mean {s}?); pass the agent's own flags after --"),
                    None => format!("unknown flag {f}; pass the agent's own flags after --"),
                });
            }
            name if out.agent.is_none() => out.agent = Some(name.to_string()),
            other => return Err(format!("unexpected argument {other}; pass the agent's own arguments after --")),
        }
    }
    if out.json {
        if let Some(agent) = &out.agent {
            return Err(format!(
                "--json prints the list of agents, and running {agent} has no JSON to print; \
                 `superfluid launch --json` lists them"
            ));
        }
    }
    Ok(out)
}

/// A served model, as `/v1/models` lists it.
#[derive(Debug, Clone, PartialEq)]
struct Served {
    id: String,
    n_ctx: Option<u64>,
}

enum Probe {
    Up(Vec<Served>),
    Unauthorized,
    Down(Down),
}

/// Why no server answered as one.
#[derive(Debug, Clone, PartialEq)]
struct Down {
    why: String,
    /// The system said there is no route to the host or its network, which on macOS is also
    /// what a program the Local Network setting keeps off the network gets.
    no_route: bool,
}

impl Down {
    fn because(why: impl Into<String>) -> Down {
        Down { why: why.into(), no_route: false }
    }
}

/// How long a server has to be reached in: its name looked up and a connection made.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a server that was reached has to answer in. It is time of its own: where the
/// connection alone takes a second or two, an answer that shared its time was cut off, and a
/// server that is there was said not to be.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(5);

/// Asks the server at `base` what it serves: reached within [`CONNECT_TIMEOUT`], it has
/// [`ANSWER_TIMEOUT`] to answer in. A request the HTTP client sends through a proxy
/// (`HTTP_PROXY` and the like, less `NO_PROXY`) is the client's to connect, as the proxy may
/// reach, or resolve, what this machine cannot.
fn probe(base: &str, api_key: Option<&str>) -> Probe {
    probe_with(ureq::Agent::config_builder().http_status_as_error(false).build(), base, api_key, CONNECT_TIMEOUT, ANSWER_TIMEOUT)
}

/// [`probe`], with `config` the HTTP client's, which carries the proxy it uses, and the time
/// the server has to be reached in and then to answer in.
fn probe_with(config: ureq::config::Config, base: &str, api_key: Option<&str>, reach: Duration, answer: Duration) -> Probe {
    let url = format!("{base}/v1/models");
    let direct = !through_proxy(config.proxy(), &url);
    let agent = if !direct {
        ureq::Agent::new_with_config(config)
    } else {
        // The connection is made here, as the system says why one cannot be made more exactly
        // than the HTTP client does, and the client asks over that same connection: a second
        // one would take as long again to make.
        match connect(base.trim_start_matches("http://"), Instant::now() + reach) {
            Ok((made, at)) => ureq::Agent::with_parts(config, Made(std::sync::Mutex::new(Some(made))), At(at)),
            Err(down) => return Probe::Down(down),
        }
    };
    let mut asked = agent.get(&url).config().timeout_global(Some(answer));
    if direct {
        // Its one connection is asked once. A redirect was followed only where the server kept
        // that connection open, and a server that closed it was said to be down; neither now,
        // and the redirect is the answer, said as any other that is not a model list.
        asked = asked.max_redirects(0);
    }
    let mut req = asked.build();
    if let Some(key) = api_key {
        req = req.header("authorization", &format!("Bearer {key}"));
    }
    let mut resp = match req.call() {
        Ok(resp) => resp,
        Err(ureq::Error::Timeout(_)) => return Probe::Down(Down::because(no_answer())),
        Err(e) => {
            let no_route = matches!(&e, ureq::Error::Io(io) if matches!(io.kind(), std::io::ErrorKind::HostUnreachable | std::io::ErrorKind::NetworkUnreachable));
            return Probe::Down(Down { why: e.to_string(), no_route });
        }
    };
    match resp.status().as_u16() {
        200 => {}
        401 | 403 => return Probe::Unauthorized,
        status => return Probe::Down(Down::because(format!("GET /v1/models answered HTTP {status}"))),
    }
    let body = match resp.body_mut().read_to_string() {
        Ok(body) => body,
        Err(ureq::Error::Timeout(_)) => return Probe::Down(Down::because(no_answer())),
        Err(e) => return Probe::Down(Down::because(format!("GET /v1/models: {e}"))),
    };
    match parse_models(&body) {
        Some(models) => Probe::Up(models),
        None => Probe::Down(Down::because("GET /v1/models answered something that is not a model list")),
    }
}

/// What a server that was reached and did not answer in time is said to have done.
fn no_answer() -> String {
    format!("GET /v1/models got no answer within {} s", ANSWER_TIMEOUT.as_secs())
}

/// Gives the HTTP client the connection [`connect`] made, once: the request it is for follows
/// no redirect, so it wants no other.
#[derive(Debug)]
struct Made(std::sync::Mutex<Option<std::net::TcpStream>>);

impl ureq::unversioned::transport::Connector for Made {
    type Out = Wire;

    fn connect(&self, details: &ureq::unversioned::transport::ConnectionDetails, _chained: Option<()>) -> Result<Option<Wire>, ureq::Error> {
        let made = self.0.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(stream) = made else {
            return Err(std::io::Error::new(std::io::ErrorKind::NotConnected, "the one connection made to the server was already used").into());
        };
        if details.config.no_delay() {
            stream.set_nodelay(true)?;
        }
        let buffers = ureq::unversioned::transport::LazyBuffers::new(details.config.input_buffer_size(), details.config.output_buffer_size());
        Ok(Some(Wire { stream, buffers }))
    }
}

/// [`Made`]'s connection as the HTTP client uses one: its own type for a TCP connection takes
/// only a connection the client made.
#[derive(Debug)]
struct Wire {
    stream: std::net::TcpStream,
    buffers: ureq::unversioned::transport::LazyBuffers,
}

impl Wire {
    /// The time a read or write has, or the client's error for having none left. The client's
    /// own transport gives a read another second at that point ([`NextTimeout::not_zero`]),
    /// each time it is asked, so an answer that trickles in outlived the time it had.
    ///
    /// [`NextTimeout::not_zero`]: ureq::unversioned::transport::NextTimeout::not_zero
    fn left(timeout: ureq::unversioned::transport::NextTimeout) -> Result<Option<Duration>, ureq::Error> {
        if timeout.after.is_zero() {
            return Err(ureq::Error::Timeout(timeout.reason));
        }
        Ok(timeout.not_zero().map(|t| *t))
    }

    /// `e` as the client's error: a read or write that ran out of time comes back as one that
    /// would block (Unix) or one that timed out (Windows).
    fn failed(e: std::io::Error, timeout: ureq::unversioned::transport::NextTimeout) -> ureq::Error {
        match e.kind() {
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => ureq::Error::Timeout(timeout.reason),
            _ => e.into(),
        }
    }
}

impl ureq::unversioned::transport::Transport for Wire {
    fn buffers(&mut self) -> &mut dyn ureq::unversioned::transport::Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, timeout: ureq::unversioned::transport::NextTimeout) -> Result<(), ureq::Error> {
        use std::io::Write;
        use ureq::unversioned::transport::Buffers;
        self.stream.set_write_timeout(Wire::left(timeout)?)?;
        self.stream.write_all(&self.buffers.output()[..amount]).map_err(|e| Wire::failed(e, timeout))
    }

    fn await_input(&mut self, timeout: ureq::unversioned::transport::NextTimeout) -> Result<bool, ureq::Error> {
        use std::io::Read;
        use ureq::unversioned::transport::Buffers;
        self.stream.set_read_timeout(Wire::left(timeout)?)?;
        let amount = self.stream.read(self.buffers.input_append_buf()).map_err(|e| Wire::failed(e, timeout))?;
        self.buffers.input_appended(amount);
        Ok(amount > 0)
    }

    fn is_open(&mut self) -> bool {
        true
    }
}

/// The address [`Made`]'s connection is to, for the HTTP client to look nothing up.
#[derive(Debug)]
struct At(std::net::SocketAddr);

impl ureq::unversioned::resolver::Resolver for At {
    fn resolve(
        &self,
        _uri: &ureq::http::Uri,
        _config: &ureq::config::Config,
        _timeout: ureq::unversioned::transport::NextTimeout,
    ) -> Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
        let mut addrs = self.empty();
        addrs.push(self.0);
        Ok(addrs)
    }
}

/// Whether the HTTP client sends a request for `url` through `proxy`, as it decides: any proxy
/// it has, unless `NO_PROXY` names the host.
fn through_proxy(proxy: Option<&ureq::Proxy>, url: &str) -> bool {
    let Some(proxy) = proxy else { return false };
    url.parse::<ureq::http::Uri>().map_or(true, |uri| !proxy.is_no_proxy(&uri))
}

/// A connection to `addr` and the address it is to, or why none can be made, as the system
/// says it: the HTTP client words it less exactly (a connection that timed out can come back
/// from it as refused).
fn connect(addr: &str, by: Instant) -> Result<(std::net::TcpStream, std::net::SocketAddr), Down> {
    let addrs = resolve_within(addr, by).map_err(Down::because)?;
    connect_within(&addrs, by).and_then(|made| made.peer_addr().map(|at| (made, at))).map_err(|e| {
        let no_route = matches!(e.kind(), std::io::ErrorKind::HostUnreachable | std::io::ErrorKind::NetworkUnreachable);
        Down { why: format!("connect: {e}"), no_route }
    })
}

/// The addresses `addr` names, looked up by `by`: the system's lookup takes no timeout, so it
/// runs on a thread of its own, left to finish when the time is up.
fn resolve_within(addr: &str, by: Instant) -> Result<Vec<std::net::SocketAddr>, String> {
    use std::net::ToSocketAddrs;
    let (found, finds) = std::sync::mpsc::channel();
    let name = addr.to_string();
    std::thread::Builder::new()
        .name("launch-resolve".into())
        .spawn(move || {
            let _ = found.send(name.to_socket_addrs().map(Iterator::collect));
        })
        .map_err(|e| format!("resolving {}: {e}", host_of(addr)))?;
    match finds.recv_timeout(by.saturating_duration_since(Instant::now())) {
        Ok(Ok(addrs)) => Ok(addrs),
        Ok(Err(e)) => Err(format!("cannot resolve {addr}: {e}")),
        Err(_) => Err(format!("resolving {}: no answer within {} s", host_of(addr), CONNECT_TIMEOUT.as_secs())),
    }
}

/// Connects to the first of `addrs` that answers by `by`. The time left is shared among the
/// addresses left, so one that never answers leaves the others theirs, and a name with several
/// addresses takes no longer than one.
fn connect_within(addrs: &[std::net::SocketAddr], by: Instant) -> std::io::Result<std::net::TcpStream> {
    let mut last = std::io::Error::new(std::io::ErrorKind::NotFound, "the name resolves to no address");
    for (i, at) in addrs.iter().enumerate() {
        let left = by.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "connection timed out"));
        }
        let share = (left / (addrs.len() - i) as u32).max(Duration::from_millis(1));
        match std::net::TcpStream::connect_timeout(at, share) {
            Ok(made) => return Ok(made),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// The IP address `host` is, without the zone a link-local IPv6 address may carry
/// (`fe80::1%7`, `fe80::1%en0`; [`zone_of`] gives it).
/// An IPv4 address written as IPv6 (`::ffff:127.0.0.1`) is that IPv4 address, as interfaces
/// list it.
fn ip_of(host: &str) -> Option<std::net::IpAddr> {
    host.split_once('%').map_or(host, |(ip, _zone)| ip).parse::<std::net::IpAddr>().ok().map(|ip| ip.to_canonical())
}

/// The zone a link-local IPv6 address names its interface by, `7` or `en0` in `fe80::1%7`.
fn zone_of(host: &str) -> Option<&str> {
    host.split_once('%').map(|(_, zone)| zone)
}

/// The host of `addr`, `host:port` or `[v6]:port`.
fn host_of(addr: &str) -> &str {
    match addr.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(rest),
        None => addr.rsplit_once(':').map_or(addr, |(host, _)| host),
    }
}

/// Whether a server at `addr` would run on this machine, which launch may start one at: a
/// loopback or unspecified address, `localhost`, or an address assigned to one of this
/// machine's interfaces. Any other host, a name among them, is another machine's, where a
/// server launch started could never listen.
fn is_local(addr: &str) -> bool {
    is_local_among(addr, || {
        if_addrs::get_if_addrs()
            .map(|all| all.into_iter().map(|i| Assigned { ip: i.ip(), name: i.name, index: i.index }).collect())
            .unwrap_or_default()
    })
}

/// An address one of this machine's interfaces holds, and that interface.
struct Assigned {
    ip: std::net::IpAddr,
    name: String,
    index: Option<u32>,
}

impl Assigned {
    /// Whether `zone`, a number or a name, is this address's interface.
    fn on(&self, zone: &str) -> bool {
        match zone.parse::<u32>() {
            Ok(index) => self.index == Some(index),
            Err(_) => self.name == zone,
        }
    }
}

/// [`is_local`], with `assigned` the addresses this machine's interfaces hold: those, not
/// whether a socket can be bound to an address, which a system may allow for any address
/// (Linux with `net.ipv4.ip_nonlocal_bind`). An address named with a zone is this machine's
/// only on the interface the zone names: the same link-local address on another link may be
/// another machine's, and a server can't be started at it here.
fn is_local_among(addr: &str, assigned: impl FnOnce() -> Vec<Assigned>) -> bool {
    let host = host_of(addr).trim_end_matches('.');
    let name = host.to_ascii_lowercase();
    if name == "localhost" || name.ends_with(".localhost") {
        return true;
    }
    let zone = zone_of(host);
    match ip_of(host) {
        Some(ip) => {
            ip.is_loopback()
                || ip.is_unspecified()
                || assigned().iter().any(|a| a.ip.to_canonical() == ip && zone.is_none_or(|z| a.on(z)))
        }
        None => false,
    }
}

/// Whether `host` is on a local network, which macOS's Local Network setting governs: a
/// private or link-local address, or a `.local` name.
fn on_local_network(host: &str) -> bool {
    match ip_of(host) {
        Some(std::net::IpAddr::V4(ip)) => ip.is_private() || ip.is_link_local(),
        // Unique local fc00::/7 and link-local fe80::/10.
        Some(std::net::IpAddr::V6(ip)) => (ip.segments()[0] & 0xfe00) == 0xfc00 || (ip.segments()[0] & 0xffc0) == 0xfe80,
        None => host.trim_end_matches('.').to_ascii_lowercase().ends_with(".local"),
    }
}

/// What launch says when the server at another machine's `addr` does not answer. On macOS a
/// program started from a terminal that is not allowed on the local network gets "no route to
/// host" for every address there, while the system's own tools reach it, so it says where
/// that is allowed: `term` is `$TERM_PROGRAM`, the terminal app.
fn cant_reach(addr: &str, down: &Down, macos: bool, term: Option<&str>) -> String {
    let mut msg = format!("can't reach the server at {addr}: {}", down.why);
    if macos && down.no_route && on_local_network(host_of(addr)) {
        let app = match term {
            Some("Apple_Terminal") => "Terminal",
            Some("iTerm.app") => "iTerm",
            _ => "your terminal app",
        };
        msg.push_str(&format!(
            "\n  macOS keeps programs started from {app} off the local network until it is allowed: \
             turn {app} on under System Settings › Privacy & Security › Local Network, then run this again"
        ));
    }
    msg
}

fn parse_models(body: &str) -> Option<Vec<Served>> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let data = v.get("data")?.as_array()?;
    Some(
        data.iter()
            .filter_map(|m| {
                Some(Served {
                    id: m.get("id")?.as_str()?.to_string(),
                    n_ctx: m.pointer("/meta/n_ctx").and_then(serde_json::Value::as_u64),
                })
            })
            .collect(),
    )
}

/// The served model `wanted` names, by id or by its file or repo name; with nothing wanted, the
/// server's first.
fn pick<'a>(served: &'a [Served], wanted: Option<&str>) -> Option<&'a Served> {
    let Some(wanted) = wanted else { return served.first() };
    if let Some(m) = served.iter().find(|m| m.id == wanted) {
        return Some(m);
    }
    let stem = |s: &str| {
        let s = s.split_once(':').map_or(s, |(s, _)| s);
        let s = s.rsplit('/').next().unwrap_or(s);
        s.strip_suffix(".gguf").unwrap_or(s).to_ascii_lowercase()
    };
    let w = stem(wanted);
    served.iter().find(|m| stem(&m.id) == w)
}

/// The id `serve <model>` lists the model under.
fn served_id(model: &str) -> String {
    if crate::pulls::looks_like_id(model) {
        crate::pulls::served_name(model)
    } else {
        crate::registry::model_id_for(Path::new(model))
    }
}

fn on_path(binary: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let names: Vec<String> = if cfg!(windows) {
        // An agent npm installs is a `.cmd` beside a script of the bare name, which is not a program.
        ["exe", "cmd", "bat"].iter().map(|ext| format!("{binary}.{ext}")).collect()
    } else {
        vec![binary.to_string()]
    };
    std::env::split_paths(&path).flat_map(|d| names.iter().map(move |n| d.join(n)).collect::<Vec<_>>()).find(|p| crate::sys::is_executable(p))
}

/// What to hand `Command` to run `program`. On Windows it is the path `find` gives: `Command`
/// looks on PATH only for `<program>.exe`, so the `.cmd` an agent npm installs is not found by
/// its bare name, while given the full path std runs it through `cmd.exe`, quoting the
/// arguments for it. Elsewhere `Command`'s own PATH search finds the program as `find` does.
fn program_path(program: &str, find: impl Fn(&str) -> Option<PathBuf>) -> PathBuf {
    let found = if cfg!(windows) { find(program) } else { None };
    found.unwrap_or_else(|| PathBuf::from(program))
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("superfluid launch: {msg}");
    std::process::exit(1);
}

/// `$SUPERFLUID_HOME/launch/`: the model launch last started a server with, and that server.
fn state_dir() -> PathBuf {
    crate::runtimes::default_home().join("launch")
}

/// The server `launch` started: its pid and address, one per line.
fn server_file() -> PathBuf {
    state_dir().join("server")
}

fn read_server() -> Option<(i32, String)> {
    let text = std::fs::read_to_string(server_file()).ok()?;
    let mut lines = text.lines();
    let pid = lines.next()?.trim().parse().ok()?;
    let addr = lines.next()?.trim().to_string();
    alive(pid).then_some((pid, addr))
}

fn alive(pid: i32) -> bool {
    crate::sys::alive(pid)
}

pub fn run(args: &[String]) {
    let a = parse(args).unwrap_or_else(|e| {
        eprintln!("superfluid launch: {e}\n\n{HELP}");
        std::process::exit(2);
    });
    let Some(name) = a.agent.as_deref() else {
        if a.json {
            let listing = listing(on_path, read_server(), remembered());
            println!("{}", serde_json::to_string_pretty(&listing).expect("the listing is JSON"));
        } else {
            list();
        }
        return;
    };
    let agent = find(name).unwrap_or_else(|| {
        let names = AGENTS.iter().map(|a| a.name);
        match crate::cli::suggest(name, names) {
            Some(s) => fail(format!("no agent called {name} (did you mean {s}?); `superfluid launch` lists them")),
            None => fail(format!("no agent called {name}; `superfluid launch` lists them")),
        }
    });
    if !a.print && on_path(agent.binary).is_none() {
        fail(format!("{} is not installed ({} not on PATH). Install it with:\n  {}", agent.title, agent.binary, agent.install));
    }
    let addr = a
        .http
        .clone()
        .or_else(|| std::env::var("SUPERFLUID_HTTP").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| DEFAULT_HTTP.to_string());
    let addr = addr.trim_start_matches("http://").trim_end_matches('/').to_string();
    let base = format!("http://{addr}");
    let api_key = a.api_key.clone().or_else(|| std::env::var(crate::keypolicy::API_KEY_ENV).ok().filter(|s| !s.is_empty()));
    let mut started = false;
    let served = match probe(&base, api_key.as_deref()) {
        Probe::Up(served) => served,
        Probe::Unauthorized => fail(format!("the server at {addr} wants a key: pass --api-key or set SUPERFLUID_API_KEY")),
        Probe::Down(_) if a.print => {
            let id = a.model.clone().or_else(remembered).map_or_else(|| "<model>".into(), |m| served_id(&m));
            vec![Served { id, n_ctx: None }]
        }
        Probe::Down(down) if !is_local(&addr) => {
            let term = std::env::var("TERM_PROGRAM").ok();
            fail(cant_reach(&addr, &down, cfg!(target_os = "macos"), term.as_deref()))
        }
        Probe::Down(_) => {
            let model = a.model.clone().or_else(remembered).unwrap_or_else(|| {
                fail(format!(
                    "no server at {addr}, and no model to start one with. Pass one:\n  \
                     superfluid launch {} --model <path|org/model[:tag]>",
                    agent.name
                ))
            });
            started = true;
            start_server(&model, &addr, api_key.as_deref())
        }
    };
    // A server launch started serves the model it was started with, under whatever id.
    let wanted = if started { None } else { a.model.as_deref() };
    let model = pick(&served, wanted).unwrap_or_else(|| {
        let ids: Vec<&str> = served.iter().map(|m| m.id.as_str()).collect();
        fail(format!(
            "the server at {addr} does not serve {}; it serves: {}",
            a.model.as_deref().unwrap_or("any model"),
            if ids.is_empty() { "nothing".to_string() } else { ids.join(", ") }
        ))
    });
    let target = Target { base, model: model.id.clone(), n_ctx: model.n_ctx, api_key };
    let plan = (agent.plan)(&target, &a.extra);
    if a.print {
        print!("{}", render(&plan));
        return;
    }
    for (path, text) in &plan.files {
        if let Err(e) = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(path, text)) {
            fail(format!("could not write {}: {e}", path.display()));
        }
    }
    for args in &plan.before {
        let out = std::process::Command::new(program_path(&plan.program, on_path))
            .args(args)
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap_or_else(|e| fail(format!("could not run {}: {e}", plan.program)));
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            let tail: Vec<&str> = err.lines().rev().take(10).collect();
            fail(format!(
                "`{} {}` failed ({}):\n{}",
                plan.program,
                args.join(" "),
                out.status,
                tail.into_iter().rev().collect::<Vec<_>>().join("\n")
            ));
        }
    }
    for note in &plan.notes {
        eprintln!("superfluid launch: {note}");
    }
    eprintln!("superfluid launch: {} on {} at {}", agent.title, target.model, target.base);
    exec(&plan);
}

fn list() {
    println!("Agents (superfluid launch <agent>):\n");
    for a in AGENTS {
        let state = if on_path(a.binary).is_some() { "installed".to_string() } else { format!("install: {}", a.install) };
        println!("  {:<10} {:<14} {state}", a.name, a.title);
    }
    match read_server() {
        Some((pid, addr)) => println!("\nServer started by launch: {addr} (pid {pid}); `superfluid stop` stops it."),
        None => {
            if let Some(m) = remembered() {
                println!("\nWith no server running, launch starts one with {m}.");
            }
        }
    }
}

/// The version of [`Listing`]'s shape. A key is only ever added under the same number; one
/// renamed, removed or changed in meaning bumps it.
const LISTING_SCHEMA: u32 = 1;

/// `superfluid launch --json`: what `list` prints, for a program to read.
#[derive(serde::Serialize)]
struct Listing {
    schema: u32,
    agents: Vec<ListedAgent>,
    /// The server launch started, while its process lives; null when there is none.
    server: Option<ListedServer>,
    /// The model launch last started a server with, which it starts one with when none answers
    /// and no --model is given; null before the first.
    last_model: Option<String>,
}

#[derive(serde::Serialize)]
struct ListedAgent {
    name: &'static str,
    aliases: &'static [&'static str],
    title: &'static str,
    /// The program launch runs, looked for on PATH.
    binary: &'static str,
    installed: bool,
    /// Where on PATH the binary was found; null when it was not.
    path: Option<String>,
    /// The command (or, for Ollama, the page) that installs the agent.
    install: &'static str,
}

#[derive(serde::Serialize)]
struct ListedServer {
    pid: i32,
    /// `host:port`, as --http takes it.
    address: String,
}

fn listing(on_path: impl Fn(&str) -> Option<PathBuf>, server: Option<(i32, String)>, last_model: Option<String>) -> Listing {
    let agents = AGENTS
        .iter()
        .map(|a| {
            let path = on_path(a.binary).map(|p| p.to_string_lossy().into_owned());
            ListedAgent {
                name: a.name,
                aliases: a.aliases,
                title: a.title,
                binary: a.binary,
                installed: path.is_some(),
                path,
                install: a.install,
            }
        })
        .collect();
    Listing {
        schema: LISTING_SCHEMA,
        agents,
        server: server.map(|(pid, address)| ListedServer { pid, address }),
        last_model,
    }
}

fn remembered() -> Option<String> {
    std::fs::read_to_string(state_dir().join("model")).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Starts `superfluid serve <model>` in its own session, so it outlives the agent and the
/// terminal, and waits until it lists its models.
fn start_server(model: &str, addr: &str, api_key: Option<&str>) -> Vec<Served> {
    let exe = std::env::current_exe().unwrap_or_else(|e| fail(format!("could not find this program: {e}")));
    let logs = crate::runtimes::default_home().join("logs");
    let log = logs.join("serve.log");
    if let Err(e) = std::fs::create_dir_all(&logs).and_then(|()| std::fs::create_dir_all(state_dir())) {
        fail(format!("could not create {}: {e}", logs.display()));
    }
    let start_len = std::fs::metadata(&log).map(|m| m.len()).unwrap_or(0);
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("serve").arg(model).args(["--http", addr, "--no-tui", "--log-file"]).arg(&log);
    // In the environment, not on the command line, where `ps` would show it to every user.
    match api_key {
        Some(key) => cmd.env(crate::keypolicy::API_KEY_ENV, key),
        None => cmd.env_remove(crate::keypolicy::API_KEY_ENV),
    };
    let stdout = std::fs::OpenOptions::new().create(true).append(true).open(&log);
    cmd.stdin(std::process::Stdio::null())
        .stdout(stdout.map(std::process::Stdio::from).unwrap_or_else(|_| std::process::Stdio::null()))
        .stderr(std::process::Stdio::null());
    crate::sys::detached(&mut cmd);
    let mut child = cmd.spawn().unwrap_or_else(|e| fail(format!("could not start the server: {e}")));
    let pid = child.id() as i32;
    let _ = std::fs::write(server_file(), format!("{pid}\n{addr}\n"));
    let _ = std::fs::write(state_dir().join("model"), format!("{model}\n"));
    eprintln!("superfluid launch: starting `superfluid serve {model}` on {addr} (log: {})", log.display());
    let base = format!("http://{addr}");
    let started = Instant::now();
    let tty = std::io::IsTerminal::is_terminal(&std::io::stderr());
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            if tty {
                eprint!("\r\x1b[2K");
            }
            let _ = std::fs::remove_file(server_file());
            fail(format!("the server exited ({status}) before it was ready:\n{}", tail(&log, start_len, 15)));
        }
        if let Probe::Up(served) = probe(&base, api_key) {
            if tty {
                eprint!("\r\x1b[2K");
            }
            eprintln!("superfluid launch: server ready in {:.0} s", started.elapsed().as_secs_f64());
            return served;
        }
        if tty {
            let last = tail(&log, start_len, 1);
            let last: String = last.trim().chars().take(90).collect();
            eprint!("\r\x1b[2K  {:>4.0} s  {last}", started.elapsed().as_secs_f64());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// The last `n` lines `log` gained past byte `from`.
fn tail(log: &Path, from: u64, n: usize) -> String {
    let Ok(bytes) = std::fs::read(log) else { return String::new() };
    let text = String::from_utf8_lossy(bytes.get(from as usize..).unwrap_or_default());
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

fn exec(plan: &Plan) -> ! {
    let mut cmd = std::process::Command::new(program_path(&plan.program, on_path));
    cmd.args(&plan.args);
    for k in &plan.env_remove {
        cmd.env_remove(k);
    }
    cmd.envs(plan.env.iter().map(|(k, v)| (k, v)));
    for (k, v) in &plan.env_default {
        if std::env::var_os(k).is_none() {
            cmd.env(k, v);
        }
    }
    let err = crate::sys::replace_process(&mut cmd);
    fail(format!("could not run {}: {err}", plan.program))
}

/// The plan as a shell command line, for `--print`.
pub fn render(plan: &Plan) -> String {
    let mut out = String::new();
    for k in &plan.env_remove {
        out.push_str(&format!("unset {k}\n"));
    }
    for args in &plan.before {
        let line: Vec<String> = std::iter::once(&plan.program).chain(args).map(|a| quote(a)).collect();
        out.push_str(&line.join(" "));
        out.push('\n');
    }
    for (path, text) in &plan.files {
        out.push_str(&format!("# {}:\n{}", path.display(), text.lines().map(|l| format!("#   {l}\n")).collect::<String>()));
    }
    for (k, v) in &plan.env_default {
        out.push_str(&format!("export {k}=\"${{{k}:-{v}}}\"\n"));
    }
    let mut line: Vec<String> = plan.env.iter().map(|(k, v)| format!("{k}={}", quote(v))).collect();
    line.push(quote(&plan.program));
    line.extend(plan.args.iter().map(|a| quote(a)));
    out.push_str(&line.join(" \\\n  "));
    out.push('\n');
    out
}

fn quote(s: &str) -> String {
    if !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_./:=@,+%".contains(c)) {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', r"'\''"))
    }
}

/// `stop`'s arguments: whether to drain, and the server to ask when it is not `launch`'s.
fn parse_stop(args: &[String]) -> Result<(bool, Option<i32>), String> {
    let (mut drain, mut pid) = (false, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--drain" => drain = true,
            "--pid" => {
                let given = it.next().ok_or("--pid needs a process id")?;
                pid = Some(given.parse::<i32>().ok().filter(|p| *p > 0).ok_or(format!("--pid {given}: not a process id"))?);
            }
            _ => return Err(format!("unexpected argument {a}")),
        }
    }
    if pid.is_some() && !drain {
        return Err("--pid goes with --drain: a server you started yourself is yours to end".into());
    }
    Ok((drain, pid))
}

pub fn stop(args: &[String]) {
    let (drain, named) = parse_stop(args).unwrap_or_else(|e| {
        eprintln!("superfluid stop: {e}\n\n{STOP_HELP}");
        std::process::exit(2);
    });
    let (pid, server) = match named {
        Some(pid) if alive(pid) => (pid, format!("pid {pid}")),
        Some(pid) => {
            eprintln!("superfluid stop: no process {pid} is running");
            std::process::exit(1);
        }
        None => match read_server() {
            Some((pid, addr)) => (pid, format!("the server on {addr} (pid {pid})")),
            None => {
                let _ = std::fs::remove_file(server_file());
                eprintln!("superfluid stop: no server started by `superfluid launch` is running");
                std::process::exit(1);
            }
        },
    };
    // A drain ends within the server's own --drain-timeout, which is not known here.
    let wait = if drain { Duration::from_secs(60 * 60) } else { Duration::from_secs(90) };
    if drain {
        if let Err(e) = crate::sys::ask_to_drain(pid) {
            eprintln!("superfluid stop: {server} could not be asked to drain: {e}");
            std::process::exit(1);
        }
        eprintln!("superfluid stop: asked {server} to drain; waiting for it to exit");
    } else {
        crate::sys::terminate(pid);
    }
    let started = Instant::now();
    while alive(pid) && started.elapsed() < wait {
        std::thread::sleep(Duration::from_millis(200));
    }
    if alive(pid) {
        let got = if drain { "was asked to drain" } else { "got SIGTERM" };
        eprintln!("superfluid stop: {server} is still finishing; it {got}");
        std::process::exit(1);
    }
    if named.is_none() {
        let _ = std::fs::remove_file(server_file());
    }
    eprintln!("superfluid stop: {} {server}", if drain { "drained and stopped" } else { "stopped" });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn target(n_ctx: Option<u64>) -> Target {
        Target { base: "http://127.0.0.1:8453".into(), model: "Qwen3.6-27B-Q4_K_M".into(), n_ctx, api_key: None }
    }

    fn env<'a>(p: &'a Plan, k: &str) -> Option<&'a str> {
        p.env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }

    #[test]
    fn flags_go_to_launch_and_everything_after_the_dashes_to_the_agent() {
        let a = parse(&strings(&["claude", "--model=m.gguf", "--http", "127.0.0.1:9000", "--", "--continue", "-p", "hi"])).unwrap();
        assert_eq!(a.agent.as_deref(), Some("claude"));
        assert_eq!(a.model.as_deref(), Some("m.gguf"));
        assert_eq!(a.http.as_deref(), Some("127.0.0.1:9000"));
        assert_eq!(a.extra, strings(&["--continue", "-p", "hi"]));
        assert!(parse(&strings(&["claude", "--continue"])).unwrap_err().contains("after --"));
        assert!(parse(&strings(&["claude", "--modle", "x"])).unwrap_err().contains("--model"));
        assert!(parse(&strings(&["claude", "extra"])).is_err());
        assert_eq!(parse(&[]).unwrap(), Args::default());
    }

    #[test]
    fn claude_code_is_pointed_at_the_server_for_every_model_tier() {
        let p = claude(&target(Some(262_144)), &strings(&["--continue"]));
        assert_eq!(p.program, "claude");
        assert_eq!(p.args, strings(&["--continue"]));
        assert_eq!(env(&p, "ANTHROPIC_BASE_URL"), Some("http://127.0.0.1:8453"));
        assert_eq!(env(&p, "ANTHROPIC_AUTH_TOKEN"), Some("superfluid"));
        for k in ["ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"] {
            assert_eq!(env(&p, k), Some("Qwen3.6-27B-Q4_K_M"), "{k}");
        }
        assert_eq!(env(&p, "CLAUDE_CODE_AUTO_COMPACT_WINDOW"), None, "a window past 200k needs no cap");
        assert_eq!(env(&p, "CLAUDE_CODE_MAX_CONTEXT_TOKENS"), Some("262144"));
        assert_eq!(env(&p, "CLAUDE_CODE_ATTRIBUTION_HEADER"), Some("0"));
        assert_eq!(p.env_default, vec![("CLAUDE_CODE_AUTO_MODE_SERVER".to_string(), "0".to_string())]);
        assert_eq!(p.env_remove, strings(&["ANTHROPIC_API_KEY"]));
        assert!(p.notes.is_empty());
    }

    #[test]
    fn a_small_window_makes_claude_code_compact_sooner_and_a_tiny_one_is_called_out() {
        let p = claude(&target(Some(65_536)), &[]);
        assert_eq!(env(&p, "CLAUDE_CODE_AUTO_COMPACT_WINDOW"), Some("65536"));
        assert!(p.notes.is_empty());
        let p = claude(&target(Some(8192)), &[]);
        assert!(p.notes[0].contains("--max-context"), "{:?}", p.notes);
        let p = claude(&Target { api_key: Some("k1".into()), ..target(None) }, &[]);
        assert_eq!(env(&p, "ANTHROPIC_AUTH_TOKEN"), Some("k1"));
    }

    #[test]
    fn codex_gets_a_provider_of_its_own_and_a_catalog_with_the_window() {
        let p = codex(&target(Some(131_072)), &strings(&["exec", "hi"]));
        assert_eq!(p.program, "codex");
        let joined = p.args.join(" ");
        assert!(joined.contains(r#"model_provider="superfluid""#), "{joined}");
        assert!(joined.contains(r#"model_providers.superfluid.base_url="http://127.0.0.1:8453/v1""#), "{joined}");
        assert!(joined.contains(r#"model_providers.superfluid.wire_api="responses""#), "{joined}");
        assert!(joined.contains(r#"web_search="disabled""#), "{joined}");
        assert!(joined.ends_with("-m Qwen3.6-27B-Q4_K_M exec hi"), "{joined}");
        assert_eq!(env(&p, "SUPERFLUID_LAUNCH_KEY"), Some("superfluid"));
        let (path, text) = &p.files[0];
        assert!(joined.contains(&toml_str(&path.to_string_lossy())), "{joined}");
        let catalog: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(catalog["models"][0]["slug"], "Qwen3.6-27B-Q4_K_M");
        assert_eq!(catalog["models"][0]["context_window"], 131_072);
        assert!(catalog["models"][0].get("apply_patch_tool_type").is_none());
    }

    #[test]
    fn pi_loads_a_one_run_extension_that_registers_the_server() {
        let p = pi(&target(Some(262_144)), &strings(&["-p", "hi"]));
        let (path, text) = &p.files[0];
        assert_eq!(p.args[..2], [String::from("-e"), path.to_string_lossy().into_owned()]);
        assert_eq!(p.args[2..], strings(&["--provider", "superfluid", "--model", "Qwen3.6-27B-Q4_K_M", "-p", "hi"]));
        assert!(text.contains(r#"pi.registerProvider("superfluid", {"#), "{text}");
        assert!(text.contains(r#""baseUrl": "http://127.0.0.1:8453/v1""#), "{text}");
        assert!(text.contains(r#""contextWindow": 262144"#) && text.contains(r#""maxTokens": 16384"#), "{text}");
    }

    #[test]
    fn opencode_gets_a_provider_in_its_per_run_config() {
        let p = opencode(&target(Some(65_536)), &strings(&["run", "hi"]));
        assert_eq!(p.args, strings(&["run", "hi"]));
        let config: serde_json::Value = serde_json::from_str(env(&p, "OPENCODE_CONFIG_CONTENT").unwrap()).unwrap();
        assert_eq!(config["model"], "superfluid/Qwen3.6-27B-Q4_K_M");
        let provider = &config["provider"]["superfluid"];
        assert_eq!(provider["npm"], "@ai-sdk/openai-compatible");
        assert_eq!(provider["options"]["baseURL"], "http://127.0.0.1:8453/v1");
        assert_eq!(provider["models"]["Qwen3.6-27B-Q4_K_M"]["limit"]["context"], 65_536);
    }

    #[test]
    fn hermes_uses_its_custom_provider_and_a_key_only_for_this_host() {
        let p = hermes(&target(Some(262_144)), &strings(&["-z", "hi"]));
        assert_eq!(p.args, strings(&["--provider", "custom", "-m", "Qwen3.6-27B-Q4_K_M", "-z", "hi"]));
        assert_eq!(env(&p, "CUSTOM_BASE_URL"), Some("http://127.0.0.1:8453/v1"));
        assert_eq!(env(&p, "OPENAI_API_KEY"), None);
        let p = hermes(&Target { api_key: Some("k1".into()), ..target(Some(32_768)) }, &[]);
        assert_eq!((env(&p, "OPENAI_BASE_URL"), env(&p, "OPENAI_API_KEY")), (Some("http://127.0.0.1:8453/v1"), Some("k1")));
        assert!(p.notes[0].contains("64000"), "{:?}", p.notes);
    }

    #[test]
    fn cline_reads_a_provider_settings_file_of_launchs_own() {
        let p = cline(&target(None), &strings(&["-y", "hi"]));
        assert_eq!(p.args, strings(&["-y", "hi"]));
        let (path, text) = &p.files[0];
        assert_eq!(env(&p, "CLINE_PROVIDER_SETTINGS_PATH"), Some(path.to_string_lossy().as_ref()));
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(v["lastUsedProvider"], "openai-compatible");
        let s = &v["providers"]["openai-compatible"]["settings"];
        assert_eq!((s["model"].as_str(), s["baseUrl"].as_str()), (Some("Qwen3.6-27B-Q4_K_M"), Some("http://127.0.0.1:8453/v1")));
        let updated = v["providers"]["openai-compatible"]["updatedAt"].as_str().unwrap_or_default();
        assert!(updated.len() == 24 && updated.ends_with('Z') && updated.as_bytes()[19] == b'.', "{updated}");
    }

    #[test]
    fn openclaw_is_set_up_in_a_profile_of_its_own_and_opens_the_local_terminal_ui() {
        let p = openclaw(&target(Some(262_144)), &[]);
        assert_eq!(p.args, strings(&["--profile", "superfluid", "tui", "--local"]));
        let sets: Vec<&Vec<String>> = p.before.iter().filter(|b| b.get(2).map(String::as_str) == Some("config")).collect();
        assert_eq!(sets.len(), 2);
        assert!(p.before.iter().all(|b| b[..2] == strings(&["--profile", "superfluid"])));
        let provider: serde_json::Value = serde_json::from_str(&sets[0][5]).unwrap();
        assert_eq!(sets[0][4], "models.providers.superfluid");
        assert_eq!(provider["baseUrl"], "http://127.0.0.1:8453/v1");
        assert_eq!(provider["models"][0]["contextWindow"], 262_144);
        assert_eq!(sets[1][4..], strings(&["agents.defaults.model.primary", "superfluid/Qwen3.6-27B-Q4_K_M"]));
        let p = openclaw(&target(None), &strings(&["agent", "--local", "-m", "hi"]));
        assert_eq!(p.args, strings(&["--profile", "superfluid", "agent", "--local", "-m", "hi"]));
    }

    #[test]
    fn the_ollama_cli_is_pointed_at_the_server_and_chats_with_the_model() {
        let p = ollama(&target(None), &[]);
        assert_eq!(p.args, strings(&["run", "Qwen3.6-27B-Q4_K_M"]));
        assert_eq!(env(&p, "OLLAMA_HOST"), Some("127.0.0.1:8453"));
        assert_eq!(ollama(&target(None), &strings(&["ps"])).args, strings(&["ps"]));
    }

    #[test]
    fn a_model_is_found_by_id_or_by_the_name_it_was_served_from() {
        let served = vec![
            Served { id: "Qwen3.6-27B-Q4_K_M".into(), n_ctx: Some(262_144) },
            Served { id: "gemma-4-E4B".into(), n_ctx: None },
        ];
        assert_eq!(pick(&served, None).unwrap().id, "Qwen3.6-27B-Q4_K_M");
        assert_eq!(pick(&served, Some("gemma-4-E4B")).unwrap().id, "gemma-4-E4B");
        assert_eq!(pick(&served, Some("./models/Qwen3.6-27B-Q4_K_M.gguf")).unwrap().id, "Qwen3.6-27B-Q4_K_M");
        assert_eq!(pick(&served, Some("google/gemma-4-E4B")).unwrap().id, "gemma-4-E4B");
        assert_eq!(pick(&[Served { id: "unsloth/Qwen3.8-27B-GGUF".into(), n_ctx: None }], Some("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M")).unwrap().id, "unsloth/Qwen3.8-27B-GGUF");
        assert!(pick(&served, Some("llama-3")).is_none());
        assert!(pick(&served, Some("Qwen3.6")).is_none(), "a prefix is not a name");
        assert!(pick(&[], None).is_none());
    }

    #[test]
    fn models_and_their_windows_are_read_from_the_model_list() {
        let body = r#"{"object":"list","data":[{"id":"a","meta":{"n_ctx":131072}},{"id":"b","meta":{}}]}"#;
        assert_eq!(
            parse_models(body).unwrap(),
            vec![Served { id: "a".into(), n_ctx: Some(131_072) }, Served { id: "b".into(), n_ctx: None }]
        );
        assert!(parse_models("<html>").is_none());
    }

    #[test]
    fn print_renders_a_command_a_shell_runs_as_is() {
        let p = Plan {
            program: "claude".into(),
            args: strings(&["-p", "it's here"]),
            env: vec![("A".into(), "http://x:1".into()), ("B".into(), "two words".into())],
            env_remove: strings(&["K"]),
            ..Plan::default()
        };
        assert_eq!(render(&p), "unset K\nA=http://x:1 \\\n  B='two words' \\\n  claude \\\n  -p \\\n  'it'\\''s here'\n");
    }

    #[test]
    fn json_lists_the_agents_and_is_refused_beside_an_agent() {
        let a = parse(&strings(&["--json"])).unwrap();
        assert!(a.json && a.agent.is_none());
        let e = parse(&strings(&["claude", "--json"])).unwrap_err();
        assert!(e.contains("--json") && e.contains("superfluid launch --json"), "{e}");
        assert!(parse(&strings(&["--json", "codex"])).is_err(), "the order does not matter");
        assert_eq!(parse(&strings(&["claude", "--", "--json"])).unwrap().extra, strings(&["--json"]), "after -- it is the agent's");
        assert!(parse(&strings(&["--jsn"])).unwrap_err().contains("--json"));
    }

    #[test]
    fn the_json_listing_names_every_agent_where_it_is_installed_and_the_server_launch_started() {
        let installed = |binary: &str| (binary == "codex").then(|| PathBuf::from("/opt/bin/codex"));
        let v = serde_json::to_value(listing(installed, Some((4242, "127.0.0.1:8453".into())), Some("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M".into())))
            .unwrap();
        let keys = |v: &serde_json::Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&v), strings(&["schema", "agents", "server", "last_model"]));
        assert_eq!(v["schema"], 1);
        let agents = v["agents"].as_array().unwrap();
        assert_eq!(agents.len(), AGENTS.len());
        for (row, a) in agents.iter().zip(AGENTS) {
            assert_eq!(keys(row), strings(&["name", "aliases", "title", "binary", "installed", "path", "install"]));
            assert_eq!((row["name"].as_str(), row["binary"].as_str()), (Some(a.name), Some(a.binary)));
            assert_eq!(row["install"].as_str(), Some(a.install));
        }
        let codex = agents.iter().find(|r| r["name"] == "codex").unwrap();
        assert_eq!((&codex["installed"], &codex["path"]), (&serde_json::json!(true), &serde_json::json!("/opt/bin/codex")));
        assert_eq!(codex["aliases"], serde_json::json!(["codex-cli"]));
        let claude = &agents[0];
        assert_eq!((&claude["installed"], &claude["path"]), (&serde_json::json!(false), &serde_json::Value::Null));
        assert_eq!(claude["title"], "Claude Code");
        assert_eq!(v["server"], serde_json::json!({"pid": 4242, "address": "127.0.0.1:8453"}));
        assert_eq!(v["last_model"], "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M");
    }

    #[test]
    fn with_no_server_and_no_model_yet_the_json_listing_says_null() {
        let v = serde_json::to_value(listing(|_| None, None, None)).unwrap();
        assert_eq!((&v["server"], &v["last_model"]), (&serde_json::Value::Null, &serde_json::Value::Null));
        assert!(v["agents"].as_array().unwrap().iter().all(|r| r["installed"] == false));
        let ollama = v["agents"].as_array().unwrap().iter().find(|r| r["name"] == "ollama").unwrap();
        assert_eq!(ollama["aliases"], serde_json::json!([]), "an agent with no alias has an empty list");
    }

    #[test]
    fn a_server_is_started_only_at_an_address_of_this_machine() {
        let on = |ip: &str, name: &str, index: u32| Assigned { ip: ip.parse().unwrap(), name: name.into(), index: Some(index) };
        let assigned = || vec![on("10.17.0.42", "en0", 7), on("fd00::7", "en0", 7), on("fe80::1234", "en0", 7)];
        for here in ["127.0.0.1:8453", "localhost:8453", "LocalHost.:8453", "api.localhost:1", "0.0.0.0:8453", "[::1]:8453", "[::]:8453", "127.0.0.2:9", "10.17.0.42:8453", "[fd00::7]:8453", "[fe80::1234]:8453", "[fe80::1234%7]:8453", "[fe80::1234%en0]:8453", "[::ffff:127.0.0.1]:8453", "[::ffff:0.0.0.0]:8453", "[::ffff:10.17.0.42]:8453"] {
            assert!(is_local_among(here, assigned), "{here}");
        }
        // fe80::1234 on another link than en0, by its index or its name, is not this machine's.
        for there in ["10.17.0.171:8453", "10.255.255.1:8453", "192.0.2.7:8453", "[2001:db8::1]:8453", "[fd00::8]:8453", "[fe80::99%7]:8453", "[fe80::1234%9]:8453", "[fe80::1234%en1]:8453", "[fe80::1234%EN0]:8453", "[::ffff:10.17.0.171]:8453", "head.example.com:8453", "mac-mini.local:8453"] {
            assert!(!is_local_among(there, assigned), "{there}");
        }
        // What this machine's interfaces hold is read from them.
        assert!(is_local("127.0.0.1:8453") && !is_local("192.0.2.7:8453"));
        assert_eq!(host_of("[fe80::1]:8453"), "fe80::1");
        assert_eq!(host_of("10.0.0.1:8453"), "10.0.0.1");
        assert_eq!(host_of("box"), "box");
    }

    #[test]
    fn a_remote_server_not_reached_says_why_and_on_macos_where_the_local_network_is_allowed() {
        let no_route = Down { why: "connect: No route to host (os error 65)".into(), no_route: true };
        let said = cant_reach("10.17.0.171:8453", &no_route, true, Some("Apple_Terminal"));
        assert_eq!(
            said,
            "can't reach the server at 10.17.0.171:8453: connect: No route to host (os error 65)\n  macOS keeps programs \
             started from Terminal off the local network until it is allowed: turn Terminal on under System Settings \
             › Privacy & Security › Local Network, then run this again"
        );
        assert!(cant_reach("192.168.1.4:8453", &no_route, true, Some("iTerm.app")).contains("turn iTerm on"));
        assert!(cant_reach("mac-mini.local:8453", &no_route, true, Some("WezTerm")).contains("from your terminal app off"));
        assert!(cant_reach("[fe80::1]:8453", &no_route, true, None).contains("Local Network"));
        assert!(cant_reach("[fe80::1%en0]:8453", &no_route, true, None).contains("Local Network"));
        assert!(cant_reach("[::ffff:10.17.0.171]:8453", &no_route, true, None).contains("Local Network"));
        assert!(!cant_reach("[::ffff:203.0.113.9]:8453", &no_route, true, None).contains("Local Network"));
        // No hint off macOS, for an address beyond the local network, or for another reason.
        let plain = "can't reach the server at 10.17.0.171:8453: connect: No route to host (os error 65)";
        assert_eq!(cant_reach("10.17.0.171:8453", &no_route, false, Some("Apple_Terminal")), plain);
        assert!(!cant_reach("203.0.113.9:8453", &no_route, true, None).contains("Local Network"));
        let timeout = Down::because("connect: Operation timed out (os error 60)");
        assert_eq!(cant_reach("10.255.255.1:8453", &timeout, true, None), "can't reach the server at 10.255.255.1:8453: connect: Operation timed out (os error 60)");
    }

    #[test]
    fn the_addresses_of_a_name_share_one_deadline() {
        // Addresses that may never answer (or say at once they cannot be reached): together
        // they take no longer than the time given.
        let addrs: Vec<std::net::SocketAddr> = ["10.255.255.1:9", "10.255.255.2:9", "10.255.255.3:9"].iter().map(|a| a.parse().unwrap()).collect();
        let started = Instant::now();
        assert!(connect_within(&addrs, started + Duration::from_millis(600)).is_err());
        assert!(started.elapsed() < Duration::from_millis(1500), "{:?}", started.elapsed());
        assert_eq!(connect_within(&[], Instant::now() + Duration::from_secs(1)).unwrap_err().kind(), std::io::ErrorKind::NotFound);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let open = listener.local_addr().unwrap();
        assert!(connect_within(&[addrs[0], open], Instant::now() + Duration::from_secs(2)).is_ok(), "the second answers in its share");
    }

    #[test]
    fn a_server_reached_through_a_proxy_is_asked_through_it() {
        use std::io::{BufRead, Write};
        // A proxy that answers for any host, as one that reaches what this machine cannot.
        let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_at = format!("http://{}", proxy.local_addr().unwrap());
        std::thread::spawn(move || {
            for sock in proxy.incoming().flatten() {
                let mut read = std::io::BufReader::new(sock.try_clone().unwrap());
                let mut out = sock;
                let head = |read: &mut std::io::BufReader<std::net::TcpStream>| {
                    let mut first = String::new();
                    let _ = read.read_line(&mut first);
                    let mut line = String::new();
                    while read.read_line(&mut line).is_ok_and(|n| n > 2) {
                        line.clear();
                    }
                    first
                };
                if head(&mut read).starts_with("CONNECT") {
                    let _ = out.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n");
                    head(&mut read);
                }
                let body = r#"{"data":[{"id":"m"}]}"#;
                let _ = write!(out, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
            }
        });
        let through = |proxy: ureq::Proxy| ureq::Agent::config_builder().http_status_as_error(false).proxy(Some(proxy)).build();
        let (reach, answer) = (CONNECT_TIMEOUT, ANSWER_TIMEOUT);
        let base = "http://proxy-only.invalid:8453";
        match probe_with(through(ureq::Proxy::new(&proxy_at).unwrap()), base, None, reach, answer) {
            Probe::Up(models) => assert_eq!(models, vec![Served { id: "m".into(), n_ctx: None }]),
            Probe::Down(down) => panic!("not asked through the proxy: {}", down.why),
            Probe::Unauthorized => panic!("unauthorized"),
        }
        // A host NO_PROXY names is connected to directly, and is said why when it can't be.
        let bypassed = ureq::Proxy::builder(ureq::ProxyProtocol::Http)
            .host("127.0.0.1")
            .port(1)
            .no_proxy("proxy-only.invalid")
            .build()
            .unwrap();
        assert!(!through_proxy(Some(&bypassed), &format!("{base}/v1/models")));
        assert!(through_proxy(Some(&bypassed), "http://10.17.0.171:8453/v1/models"));
        assert!(!through_proxy(None, "http://10.17.0.171:8453/v1/models"));
        match probe_with(through(bypassed), base, None, reach, answer) {
            Probe::Down(down) => assert!(down.why.contains("proxy-only.invalid"), "{}", down.why),
            _ => panic!("a bypassed host that does not resolve answered"),
        }
    }

    #[test]
    fn a_name_not_looked_up_in_time_is_said_so() {
        let why = resolve_within("head.example.com:8453", Instant::now()).unwrap_err();
        assert!(why == "resolving head.example.com: no answer within 3 s" || why.starts_with("cannot resolve"), "{why}");
        assert_eq!(resolve_within("127.0.0.1:8453", Instant::now() + Duration::from_secs(3)).unwrap(), vec!["127.0.0.1:8453".parse().unwrap()]);
    }

    #[test]
    fn a_probe_says_why_no_server_answered() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let Probe::Down(down) = probe(&format!("http://{addr}"), None) else { panic!("nothing listens there") };
        assert!(down.why.starts_with("connect: ") && !down.no_route, "{down:?}");
    }

    /// A server at an address of this machine that answers each connection `after` it is made,
    /// with a model list, or not at all: where it listens, and how many connections it took.
    fn slow_server(after: Option<Duration>) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::{BufRead, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let taken = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = std::sync::Arc::clone(&taken);
        std::thread::spawn(move || {
            for sock in listener.incoming().flatten() {
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                std::thread::spawn(move || {
                    let mut read = std::io::BufReader::new(sock.try_clone().unwrap());
                    let mut line = String::new();
                    while read.read_line(&mut line).is_ok_and(|n| n > 2) {
                        line.clear();
                    }
                    let Some(after) = after else {
                        // Holds the connection open and says nothing.
                        let _ = read.read_line(&mut line);
                        return;
                    };
                    std::thread::sleep(after);
                    let body = r#"{"data":[{"id":"m"}]}"#;
                    let mut out = sock;
                    let _ = write!(out, "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
                });
            }
        });
        (base, taken)
    }

    #[test]
    fn a_probe_asks_over_the_one_connection_it_makes() {
        // Where a connection takes a second to make, a second one took the answer's time.
        let (base, taken) = slow_server(Some(Duration::ZERO));
        match probe(&base, Some("key")) {
            Probe::Up(models) => assert_eq!(models, vec![Served { id: "m".into(), n_ctx: None }]),
            Probe::Down(down) => panic!("{}", down.why),
            Probe::Unauthorized => panic!("unauthorized"),
        }
        assert_eq!(taken.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn a_server_that_was_reached_has_time_of_its_own_to_answer() {
        let config = || ureq::Agent::config_builder().http_status_as_error(false).build();
        // An answer that comes after the time the server had to be reached in is still one.
        let (base, _) = slow_server(Some(Duration::from_millis(700)));
        let reach = Duration::from_millis(400);
        assert!(matches!(probe_with(config(), &base, None, reach, Duration::from_secs(10)), Probe::Up(_)));
        // One that never comes is waited for no longer than the answer's time, and is said so.
        let (base, taken) = slow_server(None);
        let started = Instant::now();
        let Probe::Down(down) = probe_with(config(), &base, None, reach, Duration::from_millis(300)) else { panic!("it never answers") };
        assert_eq!(down.why, "GET /v1/models got no answer within 5 s");
        assert!(!down.no_route && started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
        assert_eq!(taken.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn a_read_or_write_with_no_time_left_is_not_given_more() {
        use std::io::Write;
        use ureq::unversioned::transport::{time, LazyBuffers, NextTimeout, Transport};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        // An answer still arriving when its time is up: the bytes wait on the connection.
        server.write_all(b"HTTP/1.1 200 OK\r\n").unwrap();
        let mut wire = Wire { stream, buffers: LazyBuffers::new(1024, 1024) };
        let within = |after: Duration| NextTimeout { after: time::Duration::from(after), reason: ureq::Timeout::Global };
        let none_left = within(Duration::ZERO);
        assert!(matches!(wire.await_input(none_left), Err(ureq::Error::Timeout(ureq::Timeout::Global))));
        assert!(matches!(wire.transmit_output(0, none_left), Err(ureq::Error::Timeout(ureq::Timeout::Global))));
        assert!(wire.buffers().input().is_empty(), "nothing was read past the time");
        // With time left the same bytes are read.
        assert!(wire.await_input(within(Duration::from_secs(5))).unwrap());
        assert_eq!(wire.buffers().input(), b"HTTP/1.1 200 OK\r\n");
    }

    /// A server that answers every `GET` with a redirect to `/v1/models/`, keeping the
    /// connection open for another request or closing it: where it listens, and how many
    /// connections and requests it took.
    fn redirecting_server(keep_open: bool) -> (String, [std::sync::Arc<std::sync::atomic::AtomicUsize>; 2]) {
        use std::io::{BufRead, Write};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let counts = [std::sync::Arc::new(AtomicUsize::new(0)), std::sync::Arc::new(AtomicUsize::new(0))];
        let [connections, requests] = counts.clone();
        std::thread::spawn(move || {
            for sock in listener.incoming().flatten() {
                connections.fetch_add(1, Ordering::SeqCst);
                let requests = std::sync::Arc::clone(&requests);
                std::thread::spawn(move || {
                    let mut read = std::io::BufReader::new(sock.try_clone().unwrap());
                    let mut out = sock;
                    loop {
                        let mut first = String::new();
                        if !read.read_line(&mut first).is_ok_and(|n| n > 0) {
                            return;
                        }
                        let mut line = String::new();
                        while read.read_line(&mut line).is_ok_and(|n| n > 2) {
                            line.clear();
                        }
                        requests.fetch_add(1, Ordering::SeqCst);
                        let connection = if keep_open { "keep-alive" } else { "close" };
                        let _ = write!(out, "HTTP/1.1 307 Temporary Redirect\r\nlocation: /v1/models/\r\ncontent-length: 0\r\nconnection: {connection}\r\n\r\n");
                        if !keep_open {
                            return;
                        }
                    }
                });
            }
        });
        (base, counts)
    }

    #[test]
    fn a_server_asked_directly_is_asked_once_and_a_redirect_is_its_answer() {
        use std::sync::atomic::Ordering;
        // Whether the server keeps the connection open decided what a redirect came to: followed
        // over the open one, and said to be a server that is down over the closed one.
        for keep_open in [true, false] {
            let (base, [connections, requests]) = redirecting_server(keep_open);
            let Probe::Down(down) = probe(&base, None) else { panic!("a redirect is no model list (keep_open: {keep_open})") };
            assert_eq!(down.why, "GET /v1/models answered HTTP 307", "keep_open: {keep_open}");
            assert_eq!((connections.load(Ordering::SeqCst), requests.load(Ordering::SeqCst)), (1, 1), "keep_open: {keep_open}");
        }
    }

    #[test]
    fn stop_drains_when_asked_and_takes_a_pid_only_to_drain() {
        assert_eq!(parse_stop(&[]), Ok((false, None)));
        assert_eq!(parse_stop(&strings(&["--drain"])), Ok((true, None)));
        assert_eq!(parse_stop(&strings(&["--pid", "4242", "--drain"])), Ok((true, Some(4242))));
        assert!(parse_stop(&strings(&["--pid", "4242"])).unwrap_err().contains("--drain"), "ending a named process is not stop's");
        for bad in [&["--pid"][..], &["--drain", "--pid", "0"], &["--drain", "--pid", "x"], &["now"]] {
            assert!(parse_stop(&strings(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn on_windows_an_agent_is_run_by_the_path_it_was_found_at() {
        let npm = PathBuf::from(r"C:\Users\me\AppData\Roaming\npm\pi.cmd");
        let found = |binary: &str| (binary == "pi").then(|| npm.clone());
        let want = if cfg!(windows) { npm.clone() } else { PathBuf::from("pi") };
        assert_eq!(program_path("pi", found), want, "elsewhere Command searches PATH itself");
        assert_eq!(program_path("codex", found), PathBuf::from("codex"), "not found, it is left to Command to report");
    }

    #[cfg(windows)]
    #[test]
    fn a_cmd_found_on_path_runs_with_its_arguments_intact() {
        let dir = std::env::temp_dir().join(format!("superfluid-launch-cmd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shim = dir.join("agent.cmd");
        std::fs::write(&shim, "@echo [%~1] [%~2]\r\n").unwrap();
        let out = std::process::Command::new(program_path("agent", |_| Some(shim.clone()))).args(["two words", "-p"]).output();
        let _ = std::fs::remove_dir_all(&dir);
        let out = out.expect("a .cmd runs by its full path");
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "[two words] [-p]");
    }

    #[test]
    fn install_commands_run_in_the_platforms_own_shell() {
        let install = |name: &str| find(name).unwrap().install;
        for a in AGENTS {
            // PowerShell has no bash, and its `curl` is Invoke-WebRequest, without curl's flags.
            assert!(!(cfg!(windows) && (a.install.contains("bash") || a.install.contains("curl"))), "{}: {}", a.name, a.install);
        }
        if cfg!(windows) {
            assert_eq!(install("claude"), "irm https://claude.ai/install.ps1 | iex");
            assert_eq!(install("hermes"), "irm https://hermes-agent.nousresearch.com/install.ps1 | iex");
            assert_eq!(install("opencode"), "npm install -g opencode-ai");
        } else {
            assert_eq!(install("claude"), "curl -fsSL https://claude.ai/install.sh | bash");
        }
        assert_eq!(install("codex"), "npm install -g @openai/codex", "npm runs the same in both");
        assert_eq!(install("ollama"), "https://ollama.com/download");
    }

    #[test]
    fn every_agent_is_found_by_name_and_alias() {
        for a in AGENTS {
            assert!(find(a.name).is_some_and(|f| f.name == a.name));
            for al in a.aliases {
                assert!(find(al).is_some_and(|f| f.name == a.name));
            }
        }
        assert!(find("nope").is_none());
    }
}
