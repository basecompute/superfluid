//! baseRT's native engine as a runtime.

pub mod recipe;

use std::path::Path;
use std::sync::Arc;

use superfluid_adapter_kit::install::{Candidate, Host, Plan, Request, Unlisted};
use superfluid_adapter_kit::{Pull, PullOption};
use superfluid_adapter_kit::{option, OptionKind, ServeOption};
use superfluid_adapter_kit::{ring_specs_for, Device, Format, Loaded, Probe, Runtime, RuntimeInfo, Tokenizer, TokenizerSource, WorkerArgs};
use superfluid_engine_ffi::{libbasert, FfiEngineConfig, NativeEngine, TokenizerHandle};

pub struct Basert;

/// The options `superfluid serve` takes for this runtime, as `--basert-<name> <value>`.
const OPTIONS: &[ServeOption] = &[
    ServeOption {
        name: "neural-engine",
        kind: OptionKind::OnOff,
        default: "on",
        about: "Run part of each prefill on the Neural Engine where that is faster (Apple silicon); off runs it on the GPU alone.",
    },
    ServeOption {
        name: "npu",
        kind: OptionKind::OnOff,
        default: "on",
        about: "Run part of each prefill on the XDNA NPU where the machine has one and its runtime (AMD Strix on Linux); off runs it on the GPU alone. The same switch as --basert-neural-engine.",
    },
];

/// The option that turns the prefill's coprocessor split off, when one does: the engine has one switch
/// (`baseRT_set_neural_engine`) for whichever split its backend has, the Neural Engine's on Metal and the XDNA NPU's
/// on ROCm, and each machine's users know it by their own name. Either one `off` is off.
fn split_off(args: &WorkerArgs) -> Option<&'static str> {
    ["neural-engine", "npu"].into_iter().find(|name| option(args, name) == Some("off"))
}

impl Runtime for Basert {
    fn compat(&self) -> serde_json::Value {
        let abi = libbasert::abi_built_for();
        let pins = recipe::pinned();
        // Named `pinned_engines`, not `tested`, as each carries the ABI number it states; `versions` lists them itself.
        serde_json::json!({
            "basert_version": libbasert::BUILT_FOR,
            "abi": abi,
            "unnumbered_minor": abi.and_then(libbasert::unnumbered_minor_for),
            "pinned_engines": recipe::driven(&pins).iter().map(|p| serde_json::json!({"version": p.version, "abi": p.abi})).collect::<Vec<_>>(),
        })
    }

    fn info(&self) -> RuntimeInfo {
        RuntimeInfo {
            id: "basert",
            aliases: &["native"],
            formats: vec![Format::file("base", "a .base bundle", &["base"], Some(b"BASE"))],
            tokenizer: TokenizerSource::Engine,
        }
    }

    fn flags(&self) -> &'static [&'static str] {
        &["--kv-bits", "--basert-lib"]
    }

    fn options(&self) -> &'static [ServeOption] {
        OPTIONS
    }

    fn prepare(&self, args: &WorkerArgs) {
        if let Some(lib) = args.extra("--basert-lib") {
            libbasert::set_library(lib.into());
        }
    }

    fn ahead(&self, args: &WorkerArgs) -> Result<Option<String>, String> {
        if split_off(args).is_some() {
            return Ok(None);
        }
        let model = superfluid_adapter_kit::model(args)?;
        let trained = || {
            TokenizerHandle::load(model)
                .map(|t| i32::try_from(t.trained_context()).unwrap_or(i32::MAX))
                .map_err(|e| format!("reading its trained window: {e}"))
        };
        Ok(match prepare_ahead(args.max_context, |window| libbasert::prepare_neural_engine(model, window), trained)? {
            Some(n) if n > 0 => Some(format!("compiled {n} Neural Engine program{} for its prefill", if n == 1 { "" } else { "s" })),
            _ => None,
        })
    }

    fn named(&self, args: &WorkerArgs) -> Option<String> {
        if args.extra("--basert-lib").is_some() {
            return Some("--basert-lib".into());
        }
        std::env::var_os("BASERT_LIB").filter(|p| !p.is_empty()).map(|_| "BASERT_LIB".into())
    }

    fn probe(&self, _args: &WorkerArgs) -> Result<Probe, String> {
        let lib = libbasert::load()?;
        Ok(Probe { version: format!("{} ({})", lib.version, lib.path.display()), devices: devices(), abi: lib.abi.map(u64::from) })
    }

    fn reads(&self, path: &Path) -> Result<(), String> {
        if path.is_dir() {
            return Err(format!("{} is a directory; a .base bundle is one file", path.display()));
        }
        let mut magic = [0u8; 4];
        std::fs::File::open(path)
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if &magic != b"BASE" {
            return Err(format!("{} is not a .base bundle (no BASE magic)", path.display()));
        }
        Ok(())
    }

    fn open(&self, args: &WorkerArgs) -> Result<Loaded, String> {
        let model = superfluid_adapter_kit::model(args)?.to_path_buf();
        superfluid_engine_ffi::set_kv_bits(args.kv_bits);
        if let Some(name) = split_off(args) {
            if !libbasert::set_neural_engine(false) {
                return Err(format!(
                    "--basert-{name} off: the libbaseRT at {} has no switch for the prefill's split (an older engine; it predates the option)",
                    libbasert::load()?.path.display()
                ));
            }
        }
        let engine = NativeEngine::load(FfiEngineConfig {
            model_path: model,
            max_context: args.max_context,
            max_batch_size: args.max_batch,
            seed_ttl_ticks: 64,
        })
        .map_err(|e| e.to_string())?;
        let rings = ring_specs_for(superfluid_adapter_kit::context(args), engine.vocab());
        Ok(Loaded::engine(engine, Some(rings)))
    }

    fn tokenizer(&self, model: &Path) -> Option<Result<Arc<dyn Tokenizer>, String>> {
        Some(
            TokenizerHandle::load(model)
                .map(|t| Arc::new(t) as Arc<dyn Tokenizer>)
                .map_err(|e| format!("tokenizer load failed for {}: {e}", model.display())),
        )
    }

    fn pull_options(&self) -> Option<&'static [PullOption]> {
        Some(&[
            PullOption { name: "target", value: true, about: "the quant scheme a model fetched from its source is converted to (base-q4, base-q8, ...)" },
            PullOption { name: "profile", value: true, about: "a quant profile JSON, instead of the auto-selected one" },
            PullOption { name: "revision", value: true, about: "the Hugging Face revision, branch or tag" },
            PullOption { name: "file", value: true, about: "the .base file to take from a repo that holds several (e.g. Foo-Medium.base); a release in sizes gives its Medium without one" },
            PullOption { name: "force", value: false, about: "fetch and convert again, even if installed" },
        ])
    }

    fn pull(&self, pull: &Pull, _args: &WorkerArgs) -> Result<std::path::PathBuf, String> {
        let (id, variant) = pull.split()?;
        let tool = basert_tool()?;
        let file = pull.option("file").flatten();
        // The variant basert takes for this pull, once it has been asked.
        let mut planned = None;
        if !pull.offline {
            let installed = if variant.is_some() { installed_list(&tool, false).unwrap_or_default() } else { String::new() };
            if needs_pull(&installed, id, variant, pull.option("force").is_some()) {
                let version = if variant.is_some() { tool_version(&tool) } else { String::new() };
                let args = pull_args(pull, id, variant, &version);
                let mut cmd = std::process::Command::new(&tool);
                cmd.arg("pull").args(&args);
                // the catalog or the Hub sizes the bar; not under HF_HUB_OFFLINE, which keeps off the network
                let mut total = None;
                if !superfluid_adapter_kit::install::hf_offline() {
                    let remote = said(std::process::Command::new(&tool).args(["list", "--remote", "--json"]));
                    // a file named is the file; an id the catalog does not hold has no variant to ask after
                    if file.is_none() && remote.as_deref().is_some_and(|remote| catalog_holds(remote, id)) {
                        planned = plan(&tool, &args, id);
                    }
                    total = expected_bytes(remote.as_deref(), planned.as_deref(), id, variant, file, pull.option("revision").flatten());
                }
                let watch = superfluid_adapter_kit::progress::Watch {
                    // a finished download is moved from the repository's staging into the install tree: followed there
                    roots: vec![staging_dir(id)],
                    follow: vec![models_dir()],
                    total,
                };
                superfluid_adapter_kit::progress::watched(Some(watch), || {
                    superfluid_adapter_kit::run_tool(&mut cmd, &format!("basert pull {}", args[0]))
                })?;
            }
        }
        let list = present(&installed_list(&tool, pull.offline)?);
        match (variant, file) {
            // a file taken by name is served from the install basert records it in
            (None, Some(file)) => installed_file(&list, id, file),
            (None, None) => {
                // basert planned a variant where there was a pull to ask it about. With none, the quant the pull
                // names, or where it names none and several are installed, the catalog's default for the id: q4, or
                // what the catalog publishes where it publishes no q4. That is read off the catalog's rows alone
                // ([`catalog_listing`]), and the variant is chosen among the installs listed: nothing that could
                // plan a pull is started, so nothing of a lookup can reach the Hub, whatever is installed or removed
                // meanwhile.
                let several = || planned.is_none() && installed_count(&list, id) > 1;
                let default = || catalog_listing(&tool).and_then(|listed| catalog_default(&listed, id));
                let wanted = wanted_quant(pull).or_else(|| several().then(default).flatten());
                served_path(&list, id, planned.as_deref(), wanted.as_deref(), own_slot())
            }
            _ => installed_path(&list, id, variant),
        }
        .map_err(|why| if pull.offline { format!("{why} (offline: nothing was pulled)") } else { why })
    }

    fn plan(&self, req: &Request, host: &Host) -> Option<Result<Vec<Plan>, String>> {
        Some(recipe::plan(req, host))
    }

    fn versions(&self, host: &Host) -> Vec<Candidate> {
        // The pins alone, offline: `plan` would consult the release listing when a pin fails.
        recipe::versions(host)
    }

    fn unlisted(&self) -> Option<Unlisted> {
        Some(recipe::unlisted())
    }
}

/// Prepares, through `prepare`, the Neural Engine programs of the window the model will be served at, `given` (as
/// `--max-context` gives it to the load). With none given (0: a pull's `ahead`, before any serve picks one), those of
/// both ends of the windows a serve can pick: the one a load given 0 picks (a few thousand tokens) and the model's
/// trained one, from `trained`. The engine builds the programs for the prefill chunk, which it sizes by the window
/// and widens only for a long one (a Qwen3.5/3.6 MoE on an M5 with 40 GiB or more to plan with: 16384 rows from a
/// 16384-token window, 4096 below it), so the two ends' programs serve every window between; where both ends size
/// one chunk, the second call finds them compiled. The programs compiled, or none where the split takes nothing of
/// the model (and then the trained window is not read).
fn prepare_ahead(
    given: i32,
    mut prepare: impl FnMut(i32) -> Result<Option<u32>, String>,
    trained: impl FnOnce() -> Result<i32, String>,
) -> Result<Option<u32>, String> {
    if given > 0 {
        return prepare(given);
    }
    let Some(short) = prepare(0)? else { return Ok(None) };
    Ok(Some(short + prepare(trained()?)?.unwrap_or(0)))
}

/// Keeps `basert` to the catalog it has: `BASERT_CATALOG_OFFLINE`, without which any command that loads the catalog
/// (its list too) fetches it when the copy it has is past its hours.
fn cached(basert: &mut std::process::Command) -> &mut std::process::Command {
    basert.env("BASERT_CATALOG_OFFLINE", "1")
}

/// The name basert gives the copy of its catalog it keeps in its models directory, every basert since 0.4.2.
const CATALOG_CACHE: &str = ".catalog-cache.json";

/// What `basert list --remote --json` lists of the catalog alone: the rows of the catalog basert has (the copy in its
/// models directory, else the catalog it was built with) that this client can run, and no install. In the models
/// directory an installed variant stands in for the catalog's row of it, with the size of the file on disk, so basert
/// lists in a models directory of its own, empty but for a copy of that catalog, and kept to it
/// (`BASERT_CATALOG_OFFLINE`): it writes nothing there, and a list plans no pull, so nothing of it reaches the
/// network. None when basert cannot list.
fn catalog_listing(tool: &std::path::Path) -> Option<String> {
    static LISTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = LISTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let scratch = std::env::temp_dir().join(format!("superfluid-basert-catalog-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).ok()?;
    // where there is no copy to take, the catalog basert was built with answers
    let _ = std::fs::copy(models_dir().join(CATALOG_CACHE), scratch.join(CATALOG_CACHE));
    let mut basert = std::process::Command::new(tool);
    basert.args(["list", "--remote", "--json"]).env("BASERT_MODELS_DIR", &scratch);
    let listed = said(cached(&mut basert));
    let _ = std::fs::remove_dir_all(&scratch);
    listed
}

/// The quant a pull of `id` that names none takes, from the catalog's rows ([`catalog_listing`]), as basert has it
/// (`pull_quant` in its `hub.rs`): q4 where the catalog has a q4 row of the id, else the quant of its first row
/// (`bf16` for a model published in BF16 alone). None where the catalog has no row of the id: a repository it does not
/// hold is pulled as q4. The rows are those this client can run, where basert looks at every backend's: for a model
/// whose only q4 is another backend's, basert refuses the pull, and this answers what the catalog has for this one.
fn catalog_default(catalog_json: &str, id: &str) -> Option<String> {
    let entries: Vec<serde_json::Value> = serde_json::from_str(catalog_json).ok()?;
    let rows: Vec<&str> = entries.iter().filter(|m| m["id"] == id).filter_map(|m| m["variant"].as_str()).collect();
    let first = rows.first()?;
    if rows.iter().any(|variant| width_of(variant) == Some("q4")) {
        return Some("q4".into());
    }
    Some(width_of(first).unwrap_or_else(|| slotted(first).map_or(first, |(_, named)| named)).to_string())
}

/// `basert list --json` without the installs whose file is not there now: a cache cleaner, or another basert, may
/// have removed one since it was listed, and the model served is a file that is there. As listed where it is not a
/// list.
fn present(list_json: &str) -> String {
    let Ok(entries) = serde_json::from_str::<Vec<serde_json::Value>>(list_json) else {
        return list_json.to_string();
    };
    let there = |m: &serde_json::Value| m["installed"] != true || m["path"].as_str().is_some_and(|path| Path::new(path).is_file());
    serde_json::Value::Array(entries.into_iter().filter(there).collect()).to_string()
}

/// How many variants of `id` `basert list --json` holds installed.
fn installed_count(list_json: &str, id: &str) -> usize {
    let entries: Vec<serde_json::Value> = serde_json::from_str(list_json).unwrap_or_default();
    entries.iter().filter(|m| m["id"] == id && m["installed"] == true && m["path"].is_string()).count()
}

/// What `basert list --json` prints. `offline` keeps basert off the network for it.
fn installed_list(tool: &std::path::Path, offline: bool) -> Result<String, String> {
    let mut basert = std::process::Command::new(tool);
    basert.args(["list", "--json"]);
    if offline {
        cached(&mut basert);
    }
    let list = basert.output().map_err(|e| format!("basert list --json: {e}"))?;
    if !list.status.success() {
        return Err(format!("basert list --json failed ({}): {}", list.status, String::from_utf8_lossy(&list.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&list.stdout).into_owned())
}

/// Where basert keeps its models, sources it downloads under `.src`: `BASERT_MODELS_DIR`, else
/// `baseRT/models` under the platform's cache directory.
fn models_dir() -> std::path::PathBuf {
    std::env::var_os("BASERT_MODELS_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| superfluid_adapter_kit::install::platform_cache_dir().join("baseRT").join("models"))
}

/// Where basert stages what it fetches for the repository `id` (a catalog model's or a raw
/// one's), before converting or moving it into place: `.src/hf/models--org--name` under its
/// models directory, as the Hub cache names a repository. Another pull's staging is beside
/// it, not under it.
fn staging_dir(id: &str) -> std::path::PathBuf {
    models_dir().join(".src").join("hf").join(format!("models--{}", id.replace('/', "--")))
}

/// What `basert` printed, when it ran and succeeded.
fn said(basert: &mut std::process::Command) -> Option<String> {
    let out = basert.output().ok().filter(|o| o.status.success())?;
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The variant of `id` that basert says `basert pull <args>` takes: [`planned_variant`] of its `--dry-run`. Which of
/// an id's variants a pull takes is basert's call (the bundle of the machine's own backend before the one for every
/// backend, of the quant `--target` names or else the catalog's default for the id), so basert is asked and its rule
/// is not copied. For a pull only: a dry run reads the catalog as a pull does, and where the catalog and the installs
/// do not answer it, it lists the repository on the Hub.
fn plan(tool: &std::path::Path, args: &[String], id: &str) -> Option<String> {
    planned_variant(&said(std::process::Command::new(tool).arg("pull").args(args).arg("--dry-run"))?, id)
}

/// What a pull of `id` fetches, in bytes, for its progress bar: a catalog model's `.base` as
/// `basert list --remote --json` (`remote`) sizes it, or a raw Hub repository's weights as the
/// Hub lists them. Where basert planned a variant for a bare id (`planned`), that variant's row
/// sizes the pull and no other does: the list holds the installs too, and the size of another
/// variant that is installed is not this pull's. Best effort: with no row for it, or a listing
/// that fails, the bar has no total.
fn expected_bytes(remote: Option<&str>, planned: Option<&str>, id: &str, variant: Option<&str>, file: Option<&str>, revision: Option<&str>) -> Option<u64> {
    if let Some(remote) = remote {
        let by_plan = planned.and_then(|planned| catalog_size(remote, id, Some(planned), None));
        // what the pull itself names (a variant, a size, a file) is no guess; a bare id's `default-q4` or sole row is
        let named = variant.is_some() || file.is_some() || planned.is_none();
        match by_plan.or_else(|| named.then(|| catalog_size(remote, id, variant, file)).flatten()) {
            Some(bytes) => return Some(bytes),
            None if planned.is_some() => return None,
            None => {}
        }
    }
    let listing = superfluid_adapter_kit::install::hf_repo_listing(id, revision).ok()?;
    let base = listing.files.iter().any(|f| f.path.ends_with(".base"));
    let safetensors = listing.files.iter().any(|f| f.path.ends_with(".safetensors"));
    match (file, base, safetensors) {
        (Some(file), _, _) => Some(listing.to_fetch(|p| p == file || p.rsplit('/').next() == Some(file))),
        (None, true, _) => None, // which of its `.base` files basert takes is basert's call
        (None, false, true) => Some(listing.to_fetch(|p| p.ends_with(".safetensors") || p.ends_with(".json"))),
        (None, false, false) => None,
    }
}

/// Whether `basert list --remote --json` lists `id`.
fn catalog_holds(remote_json: &str, id: &str) -> bool {
    serde_json::from_str::<Vec<serde_json::Value>>(remote_json).is_ok_and(|entries| entries.iter().any(|m| m["id"] == id))
}

/// The variant of `id` that `basert pull … --dry-run` says the pull takes. Its `plan:` line
/// names the variant in brackets after the id, for a bundle it will fetch (`plan: pull
/// pre-converted org/a [cuda-q4mix] from org/a/a-cuda-q4mix.base@main (no conversion)`) and for
/// one it has (`plan: org/a [default-q4] already installed at …`), as every basert that takes a
/// variant has printed it. None from a plan that names no variant.
fn planned_variant(plan: &str, id: &str) -> Option<String> {
    let named = format!("{id} [");
    plan.lines().filter(|line| line.starts_with("plan: ")).find_map(|line| {
        let after = &line[line.find(&named)? + named.len()..];
        let variant = &after[..after.find(']')?];
        (!variant.is_empty()).then(|| variant.to_string())
    })
}

/// The size `basert list --remote --json` gives the catalog's `id[:variant]` (or its `file`):
/// the variant named (a size names the file of that size), else `default-q4`, else the Medium
/// of a release in sizes, else the sole entry. A bare id's is right only where basert takes
/// that one: [`expected_bytes`] is given the variant basert plans to take.
fn catalog_size(remote_json: &str, id: &str, variant: Option<&str>, file: Option<&str>) -> Option<u64> {
    let entries: Vec<serde_json::Value> = serde_json::from_str(remote_json).ok()?;
    let mine: Vec<&serde_json::Value> = entries.iter().filter(|m| m["id"] == id && m["size_bytes"].is_u64()).collect();
    let bare = |s: &str| s.strip_suffix(".base").unwrap_or(s).to_string();
    let of_file = |file: &str| mine.iter().find(|m| m["file"].as_str().is_some_and(|f| bare(f.rsplit('/').next().unwrap_or(f)) == bare(file)));
    let of_size = |size: &str| mine.iter().find(|m| m["file"].as_str().and_then(size_of_file) == Some(size));
    let chosen = match (file, variant) {
        (Some(file), _) => of_file(file)?,
        (None, Some(v)) => mine.iter().find(|m| m["variant"] == v).or_else(|| size_name(v).and_then(of_size))?,
        (None, None) => match mine.as_slice() {
            [] => return None,
            [one] => one,
            many => many.iter().find(|m| m["variant"] == "default-q4").or_else(|| of_size(DEFAULT_SIZE))?,
        },
    };
    chosen["size_bytes"].as_u64()
}

/// Whether `basert pull` has to run for `id[:variant]`. A named variant that is installed already is
/// used as it is: a basert before 0.4.2 takes no variant, so pulling would fetch another quant, or fail
/// where the repo has no default one (a `file-…` variant taken with `--file`), and a later one leaves
/// it as it is. `--force` always pulls.
fn needs_pull(list_json: &str, id: &str, variant: Option<&str>, force: bool) -> bool {
    force || variant.is_none() || installed_path(list_json, id, variant).is_err()
}

/// What follows `basert pull` for `id[:variant]`. A basert whose `--version` printed `version`
/// takes the variant with the id when [`takes_variant`] says so, with every option but `--file`,
/// `--profile` and `--target`, which it refuses beside a variant as naming it twice; an older one
/// takes the id alone, with every option. A size (`small`) is a variant to basert 0.4.5 and later;
/// a 0.4.2–0.4.4 is given the file the releases in sizes name it (`--file <repo>-Small.base`).
fn pull_args(pull: &Pull, id: &str, variant: Option<&str>, version: &str) -> Vec<String> {
    let by_file = variant.and_then(size_name).filter(|_| takes_variant(version) && !takes_size(version)).map(|s| size_file(id, s));
    let variant = variant.filter(|_| takes_variant(version) && by_file.is_none());
    let mut args = vec![variant.map_or_else(|| id.to_string(), |v| format!("{id}:{v}"))];
    if let Some(file) = &by_file {
        args.extend(["--file".to_string(), file.clone()]);
    }
    for (name, value) in &pull.options {
        if (variant.is_some() || by_file.is_some()) && ["file", "profile", "target"].contains(&name.as_str()) {
            continue;
        }
        args.push(format!("--{name}"));
        args.extend(value.clone());
    }
    args
}

/// The sizes a release names its `.base` files by instead of a quant (the BaseQuant repos'
/// `-XS`/`-Small`/`-Medium`/`-Large`/`-XL`), smallest first, and how each is spelled in a file
/// name. `basert pull` reads these releases: a plain pull takes the Medium, a size names a
/// variant, and each file installs under a `file-…` variant recording the file.
const SIZES: [(&str, &str); 5] = [("xs", "XS"), ("small", "Small"), ("medium", "Medium"), ("large", "Large"), ("xl", "XL")];

/// The size a pull takes when nothing names one.
const DEFAULT_SIZE: &str = "medium";

/// The size `name` spells, case aside.
fn size_name(name: &str) -> Option<&'static str> {
    let n = name.to_ascii_lowercase();
    SIZES.iter().find(|(s, _)| *s == n).map(|(s, _)| *s)
}

/// The size a `.base` is named by (`Foo-Medium.base` → `medium`), if any.
fn size_of_file(file: &str) -> Option<&'static str> {
    let name = file.rsplit('/').next().unwrap_or(file);
    let stem = name.strip_suffix(".base").unwrap_or(name);
    size_name(stem.rsplit(['-', '_']).next().unwrap_or(stem))
}

/// The file a release in sizes names its `size` of `id` (`org/Foo`, `small` → `Foo-Small.base`).
fn size_file(id: &str, size: &str) -> String {
    let repo = id.rsplit('/').next().unwrap_or(id);
    format!("{repo}-{}.base", SIZES.iter().find(|(s, _)| *s == size).map_or(size, |(_, spelled)| spelled))
}

/// Whether the basert whose `--version` printed `version` (`basert 0.4.2`) takes `pull <id>:<variant>`,
/// as 0.4.2 and later do.
fn takes_variant(version: &str) -> bool {
    at_least(version, (0, 4, 2))
}

/// Whether that basert takes a size as a variant (`pull <id>:small`), as 0.4.5 and later do.
fn takes_size(version: &str) -> bool {
    at_least(version, (0, 4, 5))
}

/// Whether `version` (`basert 0.4.2`) is `want` or later. A pre-release of `want` may predate
/// what `want` brings, and output naming no version is taken as an older basert's.
fn at_least(version: &str, want: (u64, u64, u64)) -> bool {
    let Some(v) = version.split_whitespace().find(|w| w.starts_with(|c: char| c.is_ascii_digit())) else {
        return false;
    };
    let v = v.split_once('+').map_or(v, |(v, _build)| v);
    let (core, pre) = v.split_once('-').map_or((v, false), |(core, _)| (core, true));
    let parts: Result<Vec<u64>, _> = core.split('.').map(str::parse).collect();
    matches!(parts.as_deref(), Ok(&[major, minor, patch]) if (major, minor, patch, !pre) >= (want.0, want.1, want.2, true))
}

/// What `basert --version` prints, or nothing when it fails.
fn tool_version(tool: &std::path::Path) -> String {
    std::process::Command::new(tool)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

/// The `.base` file `basert list --json` holds for `id` that was pulled from `file`, matched
/// as `basert pull --file` matches it: by the whole path when `file` has a directory, else by
/// its name, the `.base` extension optional either way.
fn installed_file(list_json: &str, id: &str, file: &str) -> Result<std::path::PathBuf, String> {
    let entries: Vec<serde_json::Value> = serde_json::from_str(list_json).map_err(|e| format!("basert list --json: {e}"))?;
    let bare = |s: &str| s.strip_suffix(".base").unwrap_or(s).to_string();
    let names = |f: &str| match file.contains('/') {
        true => bare(f) == bare(file),
        false => bare(f.rsplit('/').next().unwrap_or(f)) == bare(file),
    };
    entries
        .iter()
        .find(|m| m["id"] == id && m["installed"] == true && m["file"].as_str().is_some_and(names))
        .and_then(|m| m["path"].as_str())
        .map(std::path::PathBuf::from)
        .ok_or_else(|| format!("basert lists no install of {id} pulled from {file} (a basert whose list reports `file` is needed)"))
}

/// The `.base` file `basert list --json` holds for `id`: the variant named with the id (a size
/// names the `file-…` install of the file of that size), else the one variant installed, else
/// `default-q4` among several, else the Medium of a release in sizes, else the first. Among
/// several, a bare id is first the variant basert takes for the pull: [`served_path`].
fn installed_path(list_json: &str, id: &str, variant: Option<&str>) -> Result<std::path::PathBuf, String> {
    let entries: Vec<serde_json::Value> = serde_json::from_str(list_json).map_err(|e| format!("basert list --json: {e}"))?;
    let mine: Vec<&serde_json::Value> =
        entries.iter().filter(|m| m["id"] == id && m["installed"] == true && m["path"].is_string()).collect();
    let variants = || mine.iter().filter_map(|m| m["variant"].as_str()).collect::<Vec<_>>().join(", ");
    let of_size = |size: &str| {
        mine.iter().find(|m| {
            m["variant"].as_str().is_some_and(|v| v.starts_with("file-")) && m["file"].as_str().and_then(size_of_file) == Some(size)
        })
    };
    let chosen = match variant {
        Some(v) => mine
            .iter()
            .find(|m| m["variant"] == v)
            .or_else(|| size_name(v).and_then(of_size))
            .ok_or_else(|| format!("basert has no installed variant {v} of {id} (installed: {})", variants()))?,
        None => match mine.as_slice() {
            [] => return Err(format!("basert has no installed model {id}")),
            [one] => one,
            many => many.iter().find(|m| m["variant"] == "default-q4").or_else(|| of_size(DEFAULT_SIZE)).unwrap_or(&many[0]),
        },
    };
    Ok(std::path::PathBuf::from(chosen["path"].as_str().unwrap_or_default()))
}

/// The `.base` file a bare `id` is served from, among those `basert list --json` holds: the variant basert planned
/// (`planned`, as [`plan`] has it) when that one is installed, so the model served is the one pulled. With no plan,
/// the install of the quant the pull names (`wanted`, as [`wanted_quant`] reads it), or of q4 when it names none, as
/// [`installed_of_quant`] picks one. Else as [`installed_path`] picks one.
fn served_path(list_json: &str, id: &str, planned: Option<&str>, wanted: Option<&str>, own: &str) -> Result<std::path::PathBuf, String> {
    let taken = planned.and_then(|planned| installed_path(list_json, id, Some(planned)).ok());
    match taken.or_else(|| installed_of_quant(list_json, id, wanted.unwrap_or("q4"), own)) {
        Some(path) => Ok(path),
        None => installed_path(&loadable(list_json, id, own), id, None),
    }
}

/// `basert list --json` without the installs of `id` under another backend's slot than `own`, where it holds one
/// under no other: a bundle this engine does not load is no model to serve while there is one it does. As listed
/// where every install is another backend's.
fn loadable(list_json: &str, id: &str, own: &str) -> String {
    let Ok(entries) = serde_json::from_str::<Vec<serde_json::Value>>(list_json) else {
        return list_json.to_string();
    };
    let foreign = |m: &serde_json::Value| m["id"] == id && m["installed"] == true && m["variant"].as_str().is_some_and(|v| !loads(v, own));
    let mine = |m: &&serde_json::Value| m["id"] == id && m["installed"] == true && m["path"].is_string();
    if !entries.iter().filter(mine).any(|m| !foreign(m)) {
        return list_json.to_string();
    }
    serde_json::Value::Array(entries.into_iter().filter(|m| !foreign(m)).collect()).to_string()
}

/// The slots basert installs a backend's own bundles under (`cuda-q4mix`): `KNOWN_BACKENDS` in its `hub.rs`. A
/// bundle of every backend is `default-…`.
const SLOTS: [&str; 4] = ["cuda", "rocm", "cpu", "metal"];

/// The slot of the basert this adapter drives: Metal's on macOS and CUDA's everywhere else, its ROCm builds
/// included (`client_backend` in basert's registry).
fn own_slot() -> &'static str {
    if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cuda"
    }
}

/// The slot a variant is installed under and the name after it (`cuda-q4mix` is `cuda` and `q4mix`), where it is
/// under one: `default`, or a backend's.
fn slotted(variant: &str) -> Option<(&str, &str)> {
    variant.split_once('-').filter(|(slot, _)| *slot == "default" || SLOTS.contains(slot))
}

/// Whether an install of `variant` is one the engine of the `own` slot loads: a bundle for every backend
/// (`default-…`), its own backend's, or one named under no slot. A bundle under another backend's slot is not (a cache
/// copied from another machine has them).
fn loads(variant: &str, own: &str) -> bool {
    slotted(variant).is_none_or(|(slot, _)| slot == "default" || slot == own)
}

/// The width a quant's name carries, as basert reads one (`quant_bits` in its registry): the first `q4`, `f16` or
/// `bf16` in it. `default-q4`, `cuda-q4mix` and `q4` are all `q4`. None for a name that carries none (`mxfp4`).
fn width_of(name: &str) -> Option<&str> {
    let b = name.as_bytes();
    let digit = |at: usize| b.get(at).is_some_and(u8::is_ascii_digit);
    let digits_end = |from: usize| (from..b.len()).find(|&at| !digit(at)).unwrap_or(b.len());
    (0..b.len()).find_map(|i| {
        let f = if b[i] == b'f' { Some(i) } else { (b[i] == b'b' && b.get(i + 1) == Some(&b'f')).then_some(i + 1) };
        match f {
            Some(f) if digit(f + 1) => Some(&name[i..digits_end(f + 1)]),
            _ if b[i] == b'q' && digit(i + 1) => Some(&name[i..digits_end(i + 1)]),
            _ => None,
        }
    })
}

/// The quant a pull names, as basert reads its options: the last word of the name of `--profile`'s file
/// (`quant_token` in its `hub.rs`), else `--target`'s value without the prefix a target may carry (`base-q8` and
/// `base_q8` are `q8`, `base-nvfp4` is `nvfp4`: its `target_alias`). None for a pull that names none, whose quant is
/// the catalog's default for the id.
fn wanted_quant(pull: &Pull) -> Option<String> {
    let profile = pull.option("profile").flatten().and_then(|path| Path::new(path).file_stem()?.to_str());
    profile.map(|stem| stem.rsplit(['-', '_']).next().unwrap_or(stem).to_ascii_lowercase()).or_else(|| {
        let target = pull.option("target").flatten()?.to_ascii_lowercase();
        let quant = ["default-", "base-", "base_"].iter().find_map(|prefix| target.strip_prefix(prefix)).unwrap_or(&target);
        Some(quant.to_string())
    })
}

/// The `.base` file of `id` that is of `quant`, among those `basert list --json` holds, chosen as basert chooses
/// among its installs: the bundle under the machine's `own` slot before any other, in the list's order. A quant
/// that carries a width is any install of that width (`q4` is `default-q4` and `cuda-q4mix`: `installed_best_variant`
/// in basert's `hub.rs`); one that carries none is the install named for it under a slot (`mxfp4` is
/// `default-mxfp4`, which is not `default-nvfp4`). A bundle under another backend's slot is not one this engine
/// loads (a cache copied from another machine has them), and a file taken by name answers only to its own variant:
/// neither counts.
fn installed_of_quant(list_json: &str, id: &str, quant: &str, own: &str) -> Option<std::path::PathBuf> {
    let entries: Vec<serde_json::Value> = serde_json::from_str(list_json).ok()?;
    let ours = |variant: &str| slotted(variant).is_some_and(|(slot, _)| slot == own);
    let is = |variant: &str| match width_of(quant) {
        Some(width) => width_of(variant) == Some(width),
        None => slotted(variant).map_or(variant, |(_, named)| named) == quant,
    };
    let mut fitting: Vec<(&str, &str)> = entries
        .iter()
        .filter(|m| m["id"] == id && m["installed"] == true)
        .filter_map(|m| Some((m["variant"].as_str()?, m["path"].as_str()?)))
        .filter(|(variant, _)| !variant.starts_with("file-") && loads(variant, own) && is(variant))
        .collect();
    fitting.sort_by_key(|(variant, _)| !ours(variant));
    fitting.first().map(|(_, path)| std::path::PathBuf::from(path))
}

fn basert_tool() -> Result<std::path::PathBuf, String> {
    let beside = || libbasert::load().ok().and_then(|lib| lib.path.parent().map(Path::to_path_buf));
    find_tool(std::env::var_os("BASERT_CLI"), beside, std::env::var_os("PATH"), std::env::consts::EXE_SUFFIX)
}

/// The `basert` tool: the one `named` (BASERT_CLI), else the one in `beside` (libbaseRT's directory), else the first in
/// the directories of `path` (PATH). It is looked for by the name its file has, which ends in the platform's
/// `exe_suffix`: `basert.exe` on Windows, where no file is named `basert`.
fn find_tool(
    named: Option<std::ffi::OsString>,
    beside: impl FnOnce() -> Option<std::path::PathBuf>,
    path: Option<std::ffi::OsString>,
    exe_suffix: &str,
) -> Result<std::path::PathBuf, String> {
    if let Some(p) = named.filter(|p| !p.is_empty()) {
        return Ok(p.into());
    }
    let name = format!("basert{exe_suffix}");
    if let Some(p) = beside().map(|d| d.join(&name)).filter(|p| p.is_file()) {
        return Ok(p);
    }
    path.into_iter()
        .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>())
        .map(|d| d.join(&name))
        .find(|p| p.is_file())
        .ok_or_else(|| {
            format!(
                "no `basert` tool to pull basert models with: no {name} beside libbaseRT or on PATH, and BASERT_CLI is not set \
                 (`superfluid runtime install basert` brings it)"
            )
        })
}

pub fn suggest_max_context(
    models: &[std::path::PathBuf],
    speculators: &[(std::path::PathBuf, bool, Option<usize>)],
    lanes: i32,
    kv_bits: i32,
) -> Option<i32> {
    superfluid_engine_ffi::suggest_max_context(models, speculators, lanes, kv_bits)
}

pub fn devices() -> Vec<Device> {
    let Some(memory) = libbasert::device_memory_budget() else {
        return Vec::new();
    };
    // baseRT's engines: Metal on Apple silicon, CUDA on Linux arm64, ROCm on Linux x86-64.
    let backend = if cfg!(target_os = "macos") { "Metal" } else if cfg!(target_arch = "x86_64") { "ROCm" } else { "CUDA" };
    // baseRT states its budget alone, the share of the device it plans a model against.
    vec![Device { backend: backend.into(), name: gpu_name(backend), memory, budget: memory }]
}

#[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
fn gpu_name(backend: &str) -> String {
    #[cfg(target_os = "macos")]
    if let Some(chip) = sysctl_string("machdep.cpu.brand_string") {
        return chip;
    }
    #[cfg(target_os = "linux")]
    if let Some(name) = linux_gpu_name(backend, nvidia_model, || superfluid_adapter_kit::install::amd_gpus().into_iter().next()) {
        return name;
    }
    "GPU".into()
}

/// The GPU the engine runs on: the ROCm engine on HIP device 0 (the first AMD GPU as HIP numbers them), the CUDA engine on
/// the NVIDIA GPU. A machine can have both, so the name follows the backend, not whichever driver answers first.
#[cfg(any(target_os = "linux", test))]
fn linux_gpu_name(backend: &str, nvidia: impl FnOnce() -> Option<String>, amd: impl FnOnce() -> Option<String>) -> Option<String> {
    match backend {
        "ROCm" => amd().map(|gfx| format!("AMD {gfx}")),
        _ => nvidia(),
    }
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    use std::ffi::{c_char, c_int, c_void, CString};
    extern "C" {
        fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> c_int;
    }
    let key = CString::new(name).ok()?;
    let mut buf = [0u8; 256];
    let mut len = buf.len();
    // SAFETY: a read-only query into a buffer of the length passed.
    let rc = unsafe { sysctlbyname(key.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) };
    if rc != 0 {
        return None;
    }
    let text = String::from_utf8_lossy(&buf[..len]);
    let text = text.trim_end_matches('\0').trim();
    (!text.is_empty()).then(|| text.to_string())
}

#[cfg(target_os = "linux")]
fn nvidia_model() -> Option<String> {
    let from_driver = std::fs::read_dir("/proc/driver/nvidia/gpus").ok().and_then(|dir| {
        dir.flatten().find_map(|gpu| model_line(&std::fs::read_to_string(gpu.path().join("information")).ok()?))
    });
    from_driver.or_else(|| {
        let out = std::process::Command::new("nvidia-smi").args(["--query-gpu=name", "--format=csv,noheader"]).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).lines().next().map(str::trim).map(str::to_string))?
            .filter(|name| named(name))
    })
}

#[cfg(any(target_os = "linux", test))]
fn model_line(information: &str) -> Option<String> {
    information.lines().find_map(|l| l.strip_prefix("Model:")).map(str::trim).filter(|m| named(m)).map(str::to_string)
}

#[cfg(any(target_os = "linux", test))]
fn named(name: &str) -> bool {
    !name.is_empty() && !name.eq_ignore_ascii_case("unknown")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn either_name_turns_the_prefill_split_off() {
        superfluid_adapter_kit::check_declaration(OPTIONS).unwrap();
        // The worker gets `--basert-<name> <value>` as `--<name> <value>`.
        let with = |pairs: &[(&str, &str)]| WorkerArgs {
            extra: pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            ..Default::default()
        };
        assert_eq!(split_off(&with(&[])), None, "on by default");
        assert_eq!(split_off(&with(&[("--neural-engine", "on"), ("--npu", "on")])), None);
        assert_eq!(split_off(&with(&[("--neural-engine", "off")])), Some("neural-engine"));
        assert_eq!(split_off(&with(&[("--npu", "off")])), Some("npu"));
        assert_eq!(split_off(&with(&[("--neural-engine", "on"), ("--npu", "off")])), Some("npu"), "either one off is off");
    }

    #[test]
    fn the_device_is_named_by_the_gpu_the_engine_runs_on() {
        let nvidia = || Some("NVIDIA GeForce RTX 4060 Laptop GPU".to_string());
        let amd = || Some("gfx1150".to_string());
        // A Strix Point laptop with an NVIDIA GPU beside it: the ROCm engine runs on the AMD GPU.
        assert_eq!(linux_gpu_name("ROCm", nvidia, amd).as_deref(), Some("AMD gfx1150"));
        assert_eq!(linux_gpu_name("CUDA", nvidia, amd).as_deref(), Some("NVIDIA GeForce RTX 4060 Laptop GPU"));
        assert_eq!(linux_gpu_name("CUDA", || None, amd), None, "the CUDA engine never runs on an AMD GPU");
        assert_eq!(linux_gpu_name("ROCm", nvidia, || None), None, "nor the ROCm engine on an NVIDIA one");
    }

    #[test]
    fn compat_names_only_the_engines_that_install_without_untested() {
        let named: Vec<String> =
            Basert.compat()["pinned_engines"].as_array().unwrap().iter().map(|p| p["version"].as_str().unwrap().to_string()).collect();
        let installs: Vec<String> = recipe::versions(&Host { os: "macos".into(), arch: "arm64".into(), ..Host::default() })
            .into_iter()
            .filter(|c| c.here.is_ok())
            .map(|c| c.version)
            .collect();
        assert!(!named.is_empty(), "the recipe pins an engine this build drives");
        let mut sorted = named.clone();
        sorted.sort_by_key(|v| std::cmp::Reverse(superfluid_adapter_kit::install::version_key(v)));
        // The recipe also pins 0.2.6, of a line this build does not drive: listed with why, and not named.
        assert_eq!(sorted, installs, "what compat names is what installs on its own");
    }

    #[test]
    fn a_bundle_is_read_by_its_magic_and_its_format_names_it() {
        let dir = std::env::temp_dir().join(format!("superfluid-basert-reads-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bundle = dir.join("m.base");
        std::fs::write(&bundle, b"BASE\x01\x00").unwrap();
        let gguf = dir.join("m.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        assert_eq!(Basert.reads(&bundle), Ok(()));
        assert!(Basert.reads(&gguf).unwrap_err().ends_with("is not a .base bundle (no BASE magic)"));
        assert!(Basert.reads(&dir).unwrap_err().ends_with("is a directory; a .base bundle is one file"));
        let base = &Basert.info().formats[0];
        assert!(base.matches(&bundle) && !base.matches(&gguf));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `prepare_ahead` with an engine that compiles `per_window` programs at each window, recording the windows it
    /// was asked for and whether the trained window was read.
    fn ahead_at(given: i32, splits: bool, trained: i32) -> (Result<Option<u32>, String>, Vec<i32>, bool) {
        let mut asked = Vec::new();
        let mut read = false;
        let compiled = prepare_ahead(
            given,
            |w| {
                asked.push(w);
                Ok(splits.then_some(if w >= 16384 { 7 } else { 4 }))
            },
            || {
                read = true;
                Ok(trained)
            },
        );
        (compiled, asked, read)
    }

    #[test]
    fn the_programs_prepared_ahead_are_those_of_the_window_served_at() {
        // A serving window reaches the engine as the load takes it, short or long, and only it.
        assert_eq!(ahead_at(4096, true, 262144), (Ok(Some(4)), vec![4096], false));
        assert_eq!(ahead_at(32768, true, 262144), (Ok(Some(7)), vec![32768], false));
        // None yet (a pull): the window a load given 0 picks and the trained one, whose chunk can be wider.
        assert_eq!(ahead_at(0, true, 262144), (Ok(Some(11)), vec![0, 262144], true));
        // A split that takes nothing of the model asks nothing more.
        assert_eq!(ahead_at(0, false, 262144), (Ok(None), vec![0], false));
        let failed = prepare_ahead(0, |w| if w == 0 { Ok(Some(4)) } else { Err("compile failed".into()) }, || Ok(40960));
        assert_eq!(failed, Err("compile failed".into()));
    }

    #[test]
    fn a_driver_that_names_no_model_is_not_a_name() {
        let named = "Model: \t\t NVIDIA GeForce RTX 4090\nIRQ:   \t\t 142\n";
        assert_eq!(model_line(named).as_deref(), Some("NVIDIA GeForce RTX 4090"));
        let spark = "Model: \t\t Unknown\nIRQ:   \t\t 0\nGPU UUID: \t GPU-00000000\n";
        assert_eq!(model_line(spark), None);
        assert_eq!(model_line("IRQ: 1\n"), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_chip_names_the_gpu_on_apple_silicon() {
        assert!(!gpu_name("Metal").is_empty());
    }
}

#[cfg(test)]
mod pull_tests {
    use super::{
        catalog_default, catalog_holds, catalog_size, expected_bytes, installed_count, installed_file, installed_of_quant, installed_path, loadable,
        needs_pull, planned_variant, present, pull_args, served_path, takes_size, takes_variant, wanted_quant, width_of, Basert,
    };
    use superfluid_adapter_kit::{Pull, Runtime};

    #[test]
    fn a_named_file_is_served_from_the_install_basert_records_it_in() {
        let l = r#"[
            {"id":"org/a","variant":"default-medium","installed":true,"path":"/m/medium.base","file":"a-Medium.base"},
            {"id":"org/a","variant":"cuda-q4mix","installed":true,"path":"/m/cuda.base","file":"sub/a-cuda-q4mix.base"},
            {"id":"org/a","variant":"default-q4","installed":true,"path":"/m/q4.base"}]"#;
        assert_eq!(installed_file(l, "org/a", "a-Medium.base").unwrap().to_str(), Some("/m/medium.base"));
        assert_eq!(installed_file(l, "org/a", "a-Medium").unwrap().to_str(), Some("/m/medium.base"));
        assert_eq!(installed_file(l, "org/a", "a-cuda-q4mix.base").unwrap().to_str(), Some("/m/cuda.base"));
        assert_eq!(installed_file(l, "org/a", "sub/a-cuda-q4mix").unwrap().to_str(), Some("/m/cuda.base"));
        assert!(installed_file(l, "org/a", "other/a-cuda-q4mix.base").is_err());
        assert!(installed_file(l, "org/a", "a-Small.base").unwrap_err().contains("no install of org/a pulled from a-Small.base"));
    }

    fn list(entries: &[(&str, &str, bool)]) -> String {
        let items: Vec<String> = entries
            .iter()
            .map(|(id, variant, installed)| {
                format!(
                    r#"{{"id":"{id}","variant":"{variant}","installed":{installed},"path":"/m/{id}/{variant}/model.base"}}"#
                )
            })
            .collect();
        format!("[{}]", items.join(","))
    }

    #[test]
    fn the_one_installed_variant_is_the_model() {
        let l = list(&[("org/a", "default-q4", true), ("org/b", "default-q8", true)]);
        assert_eq!(installed_path(&l, "org/b", None).unwrap().to_str().unwrap(), "/m/org/b/default-q8/model.base");
    }

    #[test]
    fn a_named_variant_is_taken_and_a_missing_one_refused() {
        let l = list(&[("org/a", "default-q4", true), ("org/a", "default-q8", true)]);
        assert_eq!(installed_path(&l, "org/a", Some("default-q8")).unwrap().to_str().unwrap(), "/m/org/a/default-q8/model.base");
        let e = installed_path(&l, "org/a", Some("default-f16")).unwrap_err();
        assert!(e.contains("no installed variant default-f16") && e.contains("default-q4, default-q8"), "{e}");
    }

    #[test]
    fn several_variants_fall_back_to_default_q4_then_the_first() {
        let l = list(&[("org/a", "default-q8", true), ("org/a", "default-q4", true)]);
        assert_eq!(installed_path(&l, "org/a", None).unwrap().to_str().unwrap(), "/m/org/a/default-q4/model.base");
        let l = list(&[("org/a", "default-q8", true), ("org/a", "default-f16", true)]);
        assert_eq!(installed_path(&l, "org/a", None).unwrap().to_str().unwrap(), "/m/org/a/default-q8/model.base");
    }

    /// A release in sizes installs each file under a `file-…` variant that records it: a size
    /// names that install, the bare id is its Medium among several, and an installed size is
    /// not pulled again.
    #[test]
    fn a_size_is_the_install_of_the_file_of_that_size() {
        let l = r#"[
            {"id":"org/a","variant":"file-a-small-11111111","installed":true,"path":"/m/small.base","file":"a-Small.base"},
            {"id":"org/a","variant":"file-a-medium-22222222","installed":true,"path":"/m/medium.base","file":"a-Medium.base"},
            {"id":"org/a","variant":"file-a-xl-33333333","installed":false,"file":"a-XL.base"},
            {"id":"org/b","variant":"file-b-small-44444444","installed":true,"path":"/m/b-small.base","file":"b-Small.base"},
            {"id":"org/b","variant":"default-q4","installed":true,"path":"/m/b-q4.base"}]"#;
        assert_eq!(installed_path(l, "org/a", Some("small")).unwrap().to_str(), Some("/m/small.base"));
        assert_eq!(installed_path(l, "org/a", Some("Medium")).unwrap().to_str(), Some("/m/medium.base"));
        assert_eq!(installed_path(l, "org/a", None).unwrap().to_str(), Some("/m/medium.base"));
        let e = installed_path(l, "org/a", Some("xl")).unwrap_err();
        assert!(e.contains("no installed variant xl of org/a"), "{e}");
        assert!(installed_path(l, "org/a", Some("large")).is_err());
        // a quant install still comes first for the bare id
        assert_eq!(installed_path(l, "org/b", None).unwrap().to_str(), Some("/m/b-q4.base"));
        assert!(!needs_pull(l, "org/a", Some("small"), false));
        assert!(needs_pull(l, "org/a", Some("xl"), false));
        assert!(needs_pull(l, "org/a", None, false), "a bare id pulls (the release's Medium may be newer)");
    }

    #[test]
    fn a_size_is_pulled_as_a_variant_from_0_4_5_and_as_its_file_before() {
        for v in ["basert 0.4.5\n", "basert 0.5.0", "basert 1.0.0"] {
            assert!(takes_size(v), "{v:?}");
        }
        for v in ["basert 0.4.4\n", "basert 0.4.5-rc.1", "", "garbage"] {
            assert!(!takes_size(v), "{v:?}");
        }
        assert_eq!(argv("org/Foo:small --revision v1 --force", "basert 0.4.5\n"), "org/Foo:small --revision v1 --force");
        assert_eq!(argv("org/Foo:XL --revision v1", "basert 0.4.4\n"), "org/Foo --file Foo-XL.base --revision v1");
        assert_eq!(argv("org/Foo:medium --target base-q8", "basert 0.4.2\n"), "org/Foo --file Foo-Medium.base", "--target would name it twice");
        assert_eq!(argv("org/Foo:small --target base-q8", "basert 0.4.1\n"), "org/Foo --target base-q8", "an older basert takes the id alone");
        assert_eq!(argv("org/Foo:default-q8", "basert 0.4.4\n"), "org/Foo:default-q8", "a variant that is no size is as before");
    }

    #[test]
    fn a_catalog_models_size_is_read_as_its_variant_is_picked() {
        let remote = r#"[
            {"id": "org/a", "variant": "default-q4", "size_bytes": 400, "installed": false, "file": "a-Q4.base"},
            {"id": "org/a", "variant": "default-q8", "size_bytes": 800, "installed": false, "file": "a-Q8.base"},
            {"id": "org/s", "variant": "file-s-small-1", "size_bytes": 10, "installed": false, "file": "s-Small.base"},
            {"id": "org/s", "variant": "file-s-medium-2", "size_bytes": 20, "installed": false, "file": "s-Medium.base"},
            {"id": "org/one", "variant": "cuda-q4", "size_bytes": 7, "installed": false},
            {"id": "org/x", "variant": "default-q4", "installed": false}
        ]"#;
        assert_eq!(catalog_size(remote, "org/a", None, None), Some(400), "a bare id is its default-q4");
        assert_eq!(catalog_size(remote, "org/a", Some("default-q8"), None), Some(800));
        assert_eq!(catalog_size(remote, "org/a", None, Some("a-Q8")), Some(800), "a file, its extension aside");
        assert_eq!(catalog_size(remote, "org/s", None, None), Some(20), "a release in sizes gives its Medium");
        assert_eq!(catalog_size(remote, "org/s", Some("small"), None), Some(10));
        assert_eq!(catalog_size(remote, "org/one", None, None), Some(7), "the sole entry whatever its variant");
        assert_eq!(catalog_size(remote, "org/a", Some("nope"), None), None);
        assert_eq!(catalog_size(remote, "org/x", None, None), None, "an entry without a size gives none");
        assert_eq!(catalog_size(remote, "org/raw", None, None), None, "a raw Hub repository is not in the catalog");
        assert_eq!(catalog_size("not json", "org/a", None, None), None);
    }

    /// The lines are basert's, 0.4.2 to 0.6.0 (`print_plan` and `say_installed` in its `hub.rs`).
    #[test]
    fn the_variant_a_pull_takes_is_the_one_basert_plans() {
        let fetch = "plan: pull pre-converted org/a [cuda-q4mix] from org/a/a-cuda-q4mix.base@main (no conversion)\n";
        assert_eq!(planned_variant(fetch, "org/a").as_deref(), Some("cuda-q4mix"));
        let has = "plan: org/a [default-q4] already installed at /m/org/a/default-q4/model.base\n";
        assert_eq!(planned_variant(has, "org/a").as_deref(), Some("default-q4"));
        let a_file = "plan: pull a-Medium.base from org/a@main → org/a [file-a-medium-6583221f] (no conversion)\n";
        assert_eq!(planned_variant(a_file, "org/a").as_deref(), Some("file-a-medium-6583221f"));
        // a note before the plan is not it, and a plan that names no variant gives none
        let noted = format!("note: org/a is cached\n{fetch}");
        assert_eq!(planned_variant(&noted, "org/a").as_deref(), Some("cuda-q4mix"));
        let by_width = "plan: pull pre-converted org/a from org/a@main selecting the q8 .base (catalog default is default-q4; no conversion)\n";
        assert_eq!(planned_variant(by_width, "org/a"), None);
        let from_source = "plan: fetch org/a@main → org/a (download pre-converted .base if the repo has one, else convert source locally)\n";
        assert_eq!(planned_variant(from_source, "org/a"), None);
        assert_eq!(planned_variant(fetch, "org/ab"), None, "another id's plan");
        assert_eq!(planned_variant("org/a [cuda-q4mix]\n", "org/a"), None, "not a plan line");
        assert_eq!(planned_variant("", "org/a"), None);

        // the variant planned is sized by its catalog row, where the bare id's default-q4 was
        let remote = r#"[
            {"id": "org/a", "variant": "default-q4", "size_bytes": 400, "installed": false},
            {"id": "org/a", "variant": "cuda-q4mix", "size_bytes": 500, "installed": false}
        ]"#;
        assert_eq!(catalog_size(remote, "org/a", None, None), Some(400));
        assert_eq!(expected_bytes(Some(remote), planned_variant(fetch, "org/a").as_deref(), "org/a", None, None, None), Some(500));
        // no plan: the size as it was read before
        assert_eq!(expected_bytes(Some(remote), None, "org/a", None, None, None), Some(400));
        assert!(catalog_holds(remote, "org/a") && !catalog_holds(remote, "org/raw") && !catalog_holds("not json", "org/a"));
    }

    #[test]
    fn a_planned_variant_with_no_row_leaves_the_bar_without_a_total() {
        // The list holds the installs too. A repository the catalog does not hold, its q4 installed: a pull with
        // `--target base-q8` fetches its q8, which has no row, and the installed q4's size is not that pull's.
        let local_q4 = r#"[{"id": "org/raw", "variant": "default-q4", "size_bytes": 8388608, "installed": true, "source_kind": "local", "path": "/m/q4.base"}]"#;
        assert!(catalog_holds(local_q4, "org/raw"));
        assert_eq!(catalog_size(local_q4, "org/raw", None, None), Some(8388608), "the sole row, which a bare id with no plan is sized by");
        assert_eq!(expected_bytes(Some(local_q4), Some("default-q8"), "org/raw", None, None, None), None);
        assert_eq!(expected_bytes(Some(local_q4), Some("default-q4"), "org/raw", None, None, None), Some(8388608), "the variant planned, when it has a row");
        // nor is the catalog's default-q4, beside a variant planned that has no row
        let remote = r#"[
            {"id": "org/a", "variant": "default-q4", "size_bytes": 400, "installed": false},
            {"id": "org/a", "variant": "cuda-q4mix", "size_bytes": 500, "installed": false},
            {"id": "org/a", "variant": "file-a-small-1", "size_bytes": 10, "installed": false, "file": "a-Small.base"}
        ]"#;
        assert_eq!(expected_bytes(Some(remote), Some("file-a-medium-6583221f"), "org/a", None, None, None), None);
        // what the pull itself names is no guess: a variant, or a size, is sized by its own row though the plan's
        // name for it has none
        assert_eq!(expected_bytes(Some(remote), Some("default-q8"), "org/a", Some("cuda-q4mix"), None, None), Some(500));
        assert_eq!(expected_bytes(Some(remote), Some("file-a-small-9"), "org/a", Some("small"), None, None), Some(10));
    }

    #[test]
    fn a_pull_that_names_no_quant_takes_the_catalogs_default() {
        let rows = |variants: &[&str]| {
            let rows: Vec<String> = variants.iter().map(|v| format!(r#"{{"id":"org/a","variant":"{v}","installed":false,"source_kind":"catalog"}}"#)).collect();
            format!("[{}]", rows.join(","))
        };
        // q4 where the catalog has one, whatever comes first and whatever the q4 is called
        assert_eq!(catalog_default(&rows(&["default-q4", "default-q8", "cuda-q4mix", "cuda-q8"]), "org/a").as_deref(), Some("q4"));
        assert_eq!(catalog_default(&rows(&["default-bf16", "default-q8", "default-q4"]), "org/a").as_deref(), Some("q4"));
        assert_eq!(catalog_default(&rows(&["default-q4k-dynamic", "q4k-17gb"]), "org/a").as_deref(), Some("q4"));
        // else the first row's quant: a model published in BF16 alone, or in a quant with no width
        assert_eq!(catalog_default(&rows(&["default-bf16"]), "org/a").as_deref(), Some("bf16"));
        assert_eq!(catalog_default(&rows(&["default-f16", "default-q8"]), "org/a").as_deref(), Some("f16"));
        assert_eq!(catalog_default(&rows(&["default-mxfp4", "default-q8"]), "org/a").as_deref(), Some("mxfp4"));
        // no row of the id (a repository the catalog does not hold), or no list: no default to say
        assert_eq!(catalog_default(&rows(&["default-bf16"]), "org/raw"), None);
        assert_eq!(catalog_default("[]", "org/a"), None);
        assert_eq!(catalog_default("not json", "org/a"), None);
    }

    #[test]
    fn what_is_served_is_a_file_that_is_there() {
        let dir = std::env::temp_dir().join(format!("superfluid-basert-present-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (here, gone) = (dir.join("f16.base"), dir.join("q4.base"));
        std::fs::write(&here, b"BASE").unwrap();
        let json = |path: &std::path::Path| serde_json::to_string(path.to_str().unwrap()).unwrap();
        let listed = format!(
            r#"[{{"id":"org/a","variant":"default-q4","installed":true,"path":{}}},
                {{"id":"org/a","variant":"default-f16","installed":true,"path":{}}},
                {{"id":"org/a","variant":"default-q8","installed":false}}]"#,
            json(&gone),
            json(&here)
        );
        // listed, then taken away by a cache cleaner before it was chosen: the variant chosen is one that is there
        let there = present(&listed);
        assert_eq!(installed_count(&listed, "org/a"), 2);
        assert_eq!(installed_count(&there, "org/a"), 1);
        assert_eq!(served_path(&there, "org/a", None, Some("q4"), "cuda").unwrap(), here);
        assert!(there.contains("default-q8"), "what is not installed is listed as it was");
        // nothing there: no model, said as such, not a path to a file that is not there
        std::fs::remove_file(&here).unwrap();
        assert!(served_path(&present(&listed), "org/a", None, Some("q4"), "cuda").unwrap_err().contains("no installed model org/a"));
        assert_eq!(present("not json"), "not json", "basert's own words are kept, for the error that names them");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bare_id_is_served_from_the_variant_basert_takes() {
        let at = |variant: &str| format!("/m/org/a/{variant}/model.base");
        let served =
            |list: &str, planned: Option<&str>, wanted: Option<&str>, own: &str| served_path(list, "org/a", planned, wanted, own).unwrap().to_str().unwrap().to_string();
        // the backend's own bundle beside the universal one: basert's pull takes the first
        let both = list(&[("org/a", "cuda-q4mix", true), ("org/a", "default-q4", true)]);
        assert_eq!(installed_path(&both, "org/a", None).unwrap().to_str().unwrap(), at("default-q4"));
        assert_eq!(served(&both, Some("cuda-q4mix"), None, "cuda"), at("cuda-q4mix"));
        assert_eq!(served(&both, Some("default-q4"), None, "cuda"), at("default-q4"), "the plan first");
        // no plan: chosen among the installed, the machine's own slot first
        assert_eq!(served(&both, None, None, "cuda"), at("cuda-q4mix"));
        assert_eq!(served(&both, None, None, "metal"), at("default-q4"), "a bundle under another backend's slot is not this engine's");
        assert_eq!(served(&both, None, Some("q4"), "cuda"), at("cuda-q4mix"));
        // a variant planned but not here (it was never pulled): among the installed
        assert_eq!(served(&both, Some("cuda-q8"), Some("q8"), "cuda"), at("default-q4"), "no q8 here: as a bare id was picked before");
        let listed = list(&[("org/a", "cuda-q4mix", false), ("org/a", "default-q4", true)]);
        assert_eq!(served(&listed, Some("cuda-q4mix"), None, "cuda"), at("default-q4"));
        assert!(served_path(&both, "org/none", Some("cuda-q4mix"), None, "cuda").unwrap_err().contains("no installed model org/none"));

        // a model whose catalog publishes no q4, an older default-q4 beside its bf16: the default is what basert
        // plans for the bare id, and naming q4 is not naming nothing
        let no_q4_release = list(&[("org/a", "default-bf16", true), ("org/a", "default-q4", true)]);
        assert_eq!(served(&no_q4_release, Some("default-bf16"), None, "metal"), at("default-bf16"));
        assert_eq!(served(&no_q4_release, None, Some("q4"), "metal"), at("default-q4"));
        assert_eq!(served(&no_q4_release, None, Some("bf16"), "metal"), at("default-bf16"));
        // a mixed cache on macOS (another machine's cuda-q4mix beside it): the default, not the CUDA bundle
        let mixed = list(&[("org/a", "cuda-q4mix", true), ("org/a", "default-bf16", true)]);
        assert_eq!(served(&mixed, None, Some("bf16"), "metal"), at("default-bf16"));
        // what to fall back on when no install is of the quant asked for leaves out another backend's bundles too
        let foreign_first = list(&[("org/a", "cuda-q4mix", true), ("org/a", "default-f16", true)]);
        assert_eq!(installed_path(&foreign_first, "org/a", None).unwrap().to_str().unwrap(), at("cuda-q4mix"), "the first, as listed");
        assert_eq!(served(&foreign_first, None, Some("q4"), "metal"), at("default-f16"));
        assert_eq!(served(&foreign_first, None, Some("q8"), "metal"), at("default-f16"));
        assert_eq!(served(&foreign_first, None, Some("q4"), "cuda"), at("cuda-q4mix"), "its own backend's where it is that backend");
        // only another backend's installed: as listed, and the engine says what it cannot load
        let only_foreign = list(&[("org/a", "cuda-q4mix", true), ("org/a", "cuda-q8", true)]);
        assert_eq!(served(&only_foreign, None, Some("q4"), "metal"), at("cuda-q4mix"));
        assert_eq!(loadable(&only_foreign, "org/a", "metal"), only_foreign);
        assert_eq!(installed_count(&loadable(&foreign_first, "org/a", "metal"), "org/a"), 1);
        assert_eq!(installed_count(&loadable(&foreign_first, "org/b", "metal"), "org/a"), 2, "another id's installs are as listed");
        assert_eq!(installed_count(&both, "org/a"), 2);
        assert_eq!(installed_count(&listed, "org/a"), 1, "a variant listed but not installed is none");
        assert_eq!(installed_count("not json", "org/a"), 0);

        // a width named is the variant of that width, whether or not default-q4 is installed beside it
        for other in ["default-f16", "default-q4", "cuda-q4mix", "default-bf16"] {
            let with_q8 = list(&[("org/a", other, true), ("org/a", "default-q8", true)]);
            assert_eq!(served(&with_q8, None, Some("q8"), "cuda"), at("default-q8"), "beside {other}");
            assert_eq!(served(&with_q8, None, Some("q8"), "metal"), at("default-q8"), "beside {other}");
        }
        let widths = list(&[("org/a", "cuda-q8", true), ("org/a", "default-bf16", true), ("org/a", "default-f16", true), ("org/a", "default-q8", true)]);
        assert_eq!(served(&widths, None, Some("q8"), "cuda"), at("cuda-q8"));
        assert_eq!(served(&widths, None, Some("q8"), "metal"), at("default-q8"));
        assert_eq!(served(&widths, None, Some("f16"), "cuda"), at("default-f16"));
        assert_eq!(served(&widths, None, Some("bf16"), "cuda"), at("default-bf16"), "bf16 is not f16");
        // no variant of the width: as a bare id was picked before (default-q4, else the Medium, else the first)
        assert_eq!(served(&widths, None, Some("q4"), "cuda"), at("cuda-q8"));
        assert_eq!(served(&widths, None, None, "cuda"), at("cuda-q8"));

        // a quant with no width in its name is the install named for it, under a slot: each beside q4, and apart
        let fp4 = list(&[("org/a", "cuda-nvfp4", true), ("org/a", "default-mxfp4", true), ("org/a", "default-nvfp4", true), ("org/a", "default-q4", true)]);
        assert_eq!(served(&fp4, None, Some("mxfp4"), "cuda"), at("default-mxfp4"));
        assert_eq!(served(&fp4, None, Some("mxfp4"), "metal"), at("default-mxfp4"));
        assert_eq!(served(&fp4, None, Some("nvfp4"), "cuda"), at("cuda-nvfp4"), "this machine's slot first");
        assert_eq!(served(&fp4, None, Some("nvfp4"), "metal"), at("default-nvfp4"));
        assert_eq!(served(&fp4, None, Some("q4"), "cuda"), at("default-q4"), "neither is a q4");
        assert_eq!(served(&fp4, None, None, "cuda"), at("default-q4"));
        let beside_q4 = |variant: &str| list(&[("org/a", "default-q4", true), ("org/a", variant, true)]);
        assert_eq!(served(&beside_q4("default-mxfp4"), None, Some("mxfp4"), "cuda"), at("default-mxfp4"));
        assert_eq!(served(&beside_q4("default-nvfp4"), None, Some("nvfp4"), "cuda"), at("default-nvfp4"));
        assert_eq!(served(&beside_q4("default-nvfp4"), None, Some("mxfp4"), "cuda"), at("default-q4"), "nvfp4 is not mxfp4: as a bare id was picked before");
        assert_eq!(served(&beside_q4("mxfp4"), None, Some("mxfp4"), "cuda"), at("mxfp4"), "under no slot");

        // a file taken by name answers to its own variant and its size, not to a quant its name happens to spell
        let files = r#"[
            {"id":"org/a","variant":"file-a-q8-small-11111111","installed":true,"path":"/m/small.base","file":"a-q8-Small.base"},
            {"id":"org/a","variant":"file-a-medium-22222222","installed":true,"path":"/m/medium.base","file":"a-Medium.base"}]"#;
        assert_eq!(installed_of_quant(files, "org/a", "q8", "cuda"), None);
        assert_eq!(served_path(files, "org/a", None, Some("q8"), "cuda").unwrap().to_str(), Some("/m/medium.base"));
        assert_eq!(installed_of_quant("not json", "org/a", "q4", "cuda"), None);
    }

    #[test]
    fn a_quant_is_read_off_a_name_and_off_a_pulls_options_as_basert_reads_them() {
        for (name, width) in [
            ("default-q4", Some("q4")),
            ("cuda-q4mix", Some("q4")),
            ("base-q8", Some("q8")),
            ("base_q8", Some("q8")),
            ("q8", Some("q8")),
            ("default-q4k-dynamic", Some("q4")),
            ("default-q40", Some("q40")),
            ("default-f16", Some("f16")),
            ("default-bf16", Some("bf16")),
            ("bf16", Some("bf16")),
            ("mxfp4", None),
            ("default-nvfp4", None),
            ("default", None),
            ("q", None),
            ("", None),
        ] {
            assert_eq!(width_of(name), width, "{name:?}");
        }
        let wanted = |args: &str| {
            let args: Vec<String> = args.split(' ').map(str::to_string).collect();
            wanted_quant(&Pull::parse(&args, Basert.pull_options().unwrap()).unwrap())
        };
        assert_eq!(wanted("org/a"), None, "a pull that names no quant takes the catalog's default for the id");
        assert_eq!(wanted("org/a --force --revision v1"), None);
        for (args, quant) in [
            ("org/a --target base-q4", "q4"),
            ("org/a --target base-q8", "q8"),
            ("org/a --target base_q6", "q6"),
            ("org/a --target BF16", "bf16"),
            ("org/a --target mxfp4", "mxfp4"),
            ("org/a --target nvfp4", "nvfp4"),
            ("org/a --target base-nvfp4", "nvfp4"),
            ("org/a --target base_nvfp4", "nvfp4"),
            ("org/a --target default-q8", "q8"),
            ("org/a --profile profiles/default-q6.json", "q6"),
            ("org/a --profile /p/qwen4-moe-q4mix.json --target base-q8", "q4mix"),
        ] {
            assert_eq!(wanted(args).as_deref(), Some(quant), "{args}");
        }
    }

    #[test]
    fn an_installed_named_variant_is_not_pulled_again() {
        let l = list(&[("org/a", "file-a-medium-6583221f", true), ("org/b", "default-q4", false)]);
        assert!(!needs_pull(&l, "org/a", Some("file-a-medium-6583221f"), false));
        assert!(needs_pull(&l, "org/a", Some("file-a-medium-6583221f"), true), "--force pulls");
        assert!(needs_pull(&l, "org/a", None, false), "a bare id pulls (its default quant may be newer)");
        assert!(needs_pull(&l, "org/a", Some("default-q8"), false), "a variant not here pulls");
        assert!(needs_pull(&l, "org/b", Some("default-q4"), false), "a variant listed but not installed pulls");
        assert!(needs_pull("", "org/a", Some("file-a-medium-6583221f"), false), "no list: pull as before");
    }

    #[test]
    fn basert_takes_a_variant_with_the_id_from_0_4_2() {
        for v in ["basert 0.4.2\n", "basert 0.4.3", "basert 0.10.0\n", "basert 1.0.0", "basert 0.4.3-rc.1", "0.4.2"] {
            assert!(takes_variant(v), "{v:?}");
        }
        for v in ["basert 0.4.1\n", "basert 0.3.10", "basert 0.4.2-rc.779", "", "basert", "basert unknown", "basert 0.4", "basert 0.4.x", "garbage"] {
            assert!(!takes_variant(v), "{v:?}");
        }
    }

    /// What follows `basert pull` for the pull `args`, given the basert that printed `version`.
    fn argv(args: &str, version: &str) -> String {
        let args: Vec<String> = args.split(' ').map(str::to_string).collect();
        let pull = Pull::parse(&args, Basert.pull_options().unwrap()).unwrap();
        let (id, variant) = pull.split().unwrap();
        pull_args(&pull, id, variant, version).join(" ")
    }

    #[test]
    fn a_named_variant_is_pulled_as_named_where_basert_takes_one() {
        let every = "--target base-q8 --profile p.json --revision v1 --file a-Medium.base --force";
        let named = format!("org/a:file-a-medium-6583221f {every}");
        let as_named = "org/a:file-a-medium-6583221f --revision v1 --force";
        assert_eq!(argv(&named, "basert 0.4.2\n"), as_named, "--file, --profile and --target would name the variant twice");
        assert_eq!(argv(&named, "basert 0.10.0\n"), as_named);
        assert_eq!(argv(&named, "basert 0.4.1\n"), format!("org/a {every}"), "an older basert takes the id alone");
        assert_eq!(argv(&named, "garbage"), format!("org/a {every}"), "so does one that names no version");
        assert_eq!(argv(&format!("org/a {every}"), "basert 0.4.2\n"), format!("org/a {every}"), "a bare id is pulled as before");
    }

    #[test]
    fn the_basert_tool_is_found_by_the_name_its_file_has() {
        use super::find_tool;
        let root = std::env::temp_dir().join(format!("superfluid-basert-tool-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // Each system's layout: the tool beside the library, and one in a directory of PATH.
        for (suffix, file) in [("", "basert"), (".exe", "basert.exe")] {
            let (lib, on_path, empty) = (root.join(file).join("lib"), root.join(file).join("bin"), root.join(file).join("empty"));
            for dir in [&lib, &on_path, &empty] {
                std::fs::create_dir_all(dir).unwrap();
            }
            std::fs::write(lib.join(file), "").unwrap();
            std::fs::write(on_path.join(file), "").unwrap();
            let path = std::env::join_paths([&empty, &on_path]).unwrap();
            assert_eq!(find_tool(None, || Some(lib.clone()), Some(path.clone()), suffix).unwrap(), lib.join(file), "beside libbaseRT");
            assert_eq!(find_tool(None, || None, Some(path.clone()), suffix).unwrap(), on_path.join(file), "on PATH");
            assert_eq!(find_tool(None, || Some(empty.clone()), Some(path.clone()), suffix).unwrap(), on_path.join(file), "PATH after the library's directory");
            // BASERT_CLI is taken as named, and an empty one is no name.
            assert_eq!(find_tool(Some("C:/tools/b.exe".into()), || panic!("not looked for"), None, suffix).unwrap(), std::path::PathBuf::from("C:/tools/b.exe"));
            assert_eq!(find_tool(Some("".into()), || None, Some(path), suffix).unwrap(), on_path.join(file));
            let e = find_tool(None, || Some(empty.clone()), Some(empty.clone().into_os_string()), suffix).unwrap_err();
            assert!(e.contains(&format!("no {file} beside libbaseRT or on PATH")) && e.contains("BASERT_CLI"), "{e}");
        }
        // The other system's name is not this one's tool.
        let lib = root.join("basert").join("lib");
        assert!(find_tool(None, || Some(lib.clone()), None, ".exe").is_err(), "a file named basert is not Windows' basert.exe");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_model_not_installed_is_refused() {
        let l = list(&[("org/a", "default-q4", false)]);
        assert!(installed_path(&l, "org/a", None).unwrap_err().contains("no installed model org/a"));
        assert!(installed_path("not json", "org/a", None).unwrap_err().contains("basert list --json"));
    }
}

