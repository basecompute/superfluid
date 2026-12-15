//! A model named by its id is found through the `basert` tool, which the worker looks for by the name the tool's
//! file has on this system: `basert`, and `basert.exe` on Windows. The worker's `pull` is run as `superfluid serve
//! <id>` runs it, with the tool in a directory of PATH.
//!
//! With several variants of the id installed, the one served is the one basert takes for the pull. After a pull
//! that is the variant basert planned. Offline the tool is kept to the catalog it has, and is started for its list
//! and, for an id with no quant named and `default-q4` among its installs, for the plan of the bare id, which says
//! what the catalog's default for the id is. A quant named with `--target` is chosen among the installs listed, and
//! is the same variant offline and after a pull.
//!
//! This binary plays both parts: the test, and the `basert` tool, which lists the installs the test names and writes
//! down each way it is started.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TEST: &str = "a_model_id_is_found_through_the_basert_tool_on_path";
const ID: &str = "basecompute/Qwen3-0.6B-BaseQuant";
/// The installs the tool lists, as the test names them: `variant=path`, one to a line.
const INSTALLED: &str = "PULL_BY_ID_INSTALLED";
/// The variant the tool's catalog gives a pull that names no quant.
const DEFAULT: &str = "PULL_BY_ID_DEFAULT";
/// The file the tool writes each of its command lines to.
const STARTED: &str = "PULL_BY_ID_STARTED";
/// What the tool writes after a command line it was given with `BASERT_CATALOG_OFFLINE` set.
const CACHED: &str = " (the catalog it has)";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "list" || a == "pull") {
        return basert(&args);
    }
    if args.iter().any(|a| a == "--list") {
        println!("{TEST}: test");
        return;
    }
    a_model_id_is_found_through_the_basert_tool_on_path();
    println!("test {TEST} ... ok");
}

/// The `basert` tool: `list --json` (and `--remote`, its catalog holding nothing more), `pull <id> .. --dry-run`
/// and `pull <id> ..`. A pull takes the install of the quant `--target` names (`base-q8` is `default-q8`), and with
/// none named the catalog's default; one it does not hold it would have to fetch, which this tool cannot.
fn basert(args: &[String]) {
    use std::io::Write;
    let started = std::env::var_os(STARTED).expect("where the tool writes how it was started");
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(started).unwrap();
    let cached = if std::env::var_os("BASERT_CATALOG_OFFLINE").is_some() { CACHED } else { "" };
    writeln!(log, "{}{cached}", args.join(" ")).unwrap();
    let installed = std::env::var(INSTALLED).expect("the installs the tool lists");
    let installed: Vec<(&str, &str)> = installed.lines().filter_map(|line| line.split_once('=')).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["list", "--json"] | ["list", "--remote", "--json"] => {
            let rows: Vec<serde_json::Value> = installed
                .iter()
                .map(|(variant, path)| serde_json::json!({"id": ID, "variant": variant, "size_bytes": 4, "installed": true, "source_kind": "local", "path": path}))
                .collect();
            println!("{}", serde_json::Value::Array(rows));
        }
        ["pull", ID, ..] => {
            let named = args.iter().position(|a| *a == "--target").and_then(|at| args.get(at + 1));
            let taken = match named {
                Some(target) => Some(format!("default-{}", target.trim_start_matches("base-"))),
                None => std::env::var(DEFAULT).ok(),
            };
            let Some((taken, path)) = taken.as_deref().and_then(|taken| installed.iter().find(|(variant, _)| *variant == taken)) else {
                std::process::exit(1);
            };
            // What basert says of a variant it has: its plan on stdout, and for the pull itself a line on stderr.
            match args.last() {
                Some(&"--dry-run") => println!("plan: {ID} [{taken}] already installed at {path}"),
                _ => eprintln!("{ID} [{taken}] already installed: {path}"),
            }
        }
        _ => std::process::exit(2),
    }
}

/// One run of the worker's `pull`, and how the tool was started for it.
struct Pulled {
    out: Output,
    started: Vec<String>,
}

impl Pulled {
    /// The model file the worker answered with.
    fn path(&self) -> PathBuf {
        assert!(self.out.status.success(), "{}", String::from_utf8_lossy(&self.out.stderr));
        let reply: serde_json::Value = serde_json::from_slice(&self.out.stdout).expect("the worker's reply");
        PathBuf::from(reply["path"].as_str().unwrap_or_else(|| panic!("a path: {reply}")))
    }
}

/// The tool in a directory of PATH, with what it holds.
struct Tool<'a> {
    path: &'a Path,
    root: &'a Path,
    installed: &'a [(&'a str, &'a Path)],
    /// The variant its catalog gives a pull that names no quant, if it has one for the id.
    default: Option<&'a str>,
}

impl Tool<'_> {
    /// The worker's `pull <id> <args>`.
    fn pull(&self, args: &[&str]) -> Pulled {
        let started = self.root.join("started.log");
        let _ = std::fs::remove_file(&started);
        let installed: Vec<String> = self.installed.iter().map(|(variant, file)| format!("{variant}={}", file.display())).collect();
        let mut worker = Command::new(env!("CARGO_BIN_EXE_superfluid-worker-basert"));
        match self.default {
            Some(default) => worker.env(DEFAULT, default),
            None => worker.env_remove(DEFAULT),
        };
        let out = worker
            .arg("pull")
            .arg(ID)
            .args(args)
            .env("PATH", self.path)
            .env(INSTALLED, installed.join("\n"))
            .env(STARTED, &started)
            .env_remove("BASERT_CLI")
            .env_remove("BASERT_CATALOG_OFFLINE")
            // No libbaseRT is loaded, so there is none to find the tool beside: PATH is what finds it.
            .env("BASERT_LIB", self.root.join("no-libbaseRT"))
            .env("SUPERFLUID_HOME", self.root.join("home"))
            // A pull is watched in the tool's models directory: one of this test's own.
            .env("BASERT_MODELS_DIR", self.root.join("cache"))
            .env_remove("HF_HUB_OFFLINE")
            .env_remove("TRANSFORMERS_OFFLINE")
            .env_remove("SUPERFLUID_LOG_FORMAT")
            .output()
            .expect("the worker runs");
        let started = std::fs::read_to_string(&started).unwrap_or_default().lines().map(str::to_string).collect();
        Pulled { out, started }
    }
}

fn a_model_id_is_found_through_the_basert_tool_on_path() {
    fn tool<'a>(dirs: (&'a Path, &'a Path), installed: &'a [(&'a str, &'a Path)], default: Option<&'a str>) -> Tool<'a> {
        Tool { path: dirs.0, root: dirs.1, installed, default }
    }
    let root = std::env::temp_dir().join(format!("superfluid-basert-pull-by-id-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (bin, empty) = (root.join("bin"), root.join("empty"));
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(&empty).unwrap();
    let exe = bin.join(format!("basert{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(std::env::current_exe().expect("own path"), &exe).unwrap();
    let models = root.join("models");
    let file = |name: &str| models.join(format!("{name}.base"));
    let (q4, q8, f16, bf16, cuda_q4, mxfp4, nvfp4) = (file("Q4"), file("Q8"), file("F16"), file("BF16"), file("cuda-q4mix"), file("MXFP4"), file("NVFP4"));
    let here = (bin.as_path(), root.as_path());
    // Offline the tool is started for its list, and where the test says so for the plan of the bare id: each time
    // kept to the catalog it has.
    let its_list = vec![format!("list --json{CACHED}")];
    let and_its_default = vec![format!("list --json{CACHED}"), format!("pull {ID} --dry-run{CACHED}")];

    let one = [("default-q4", q4.as_path())];
    let found = tool(here, &one, None).pull(&["--offline"]);
    assert!(found.out.status.success(), "the tool is on PATH as {}: {}", exe.display(), String::from_utf8_lossy(&found.out.stderr));
    assert_eq!((found.path(), &found.started), (q4.clone(), &its_list));

    // With no tool there, the worker names the file it looked for.
    let none = Tool { path: &empty, root: &root, installed: &one, default: None }.pull(&["--offline"]);
    let why = String::from_utf8_lossy(&none.out.stderr);
    assert!(!none.out.status.success() && why.contains(&format!("no basert{} beside libbaseRT or on PATH", std::env::consts::EXE_SUFFIX)), "{why}");

    // No quant named, and `default-q4` is one of several installed: which of them the id is by default is the
    // catalog's to say, and basert says it of the catalog it has, asked for the bare id alone.
    let both = [("cuda-q4mix", cuda_q4.as_path()), ("default-q4", q4.as_path())];
    let no_q4_release = [("default-bf16", bf16.as_path()), ("default-q4", q4.as_path())];
    for (installed, default, file) in [(&both[..], "cuda-q4mix", &cuda_q4), (&both[..], "default-q4", &q4), (&no_q4_release[..], "default-bf16", &bf16)] {
        for args in [&["--offline"][..], &["--offline", "--force"], &["--offline", "--revision", "v1"]] {
            let offline = tool(here, installed, Some(default)).pull(args);
            assert_eq!((&offline.path(), &offline.started), (file, &and_its_default), "{default} is the default, {args:?}");
        }
        let online = tool(here, installed, Some(default)).pull(&[]);
        assert_eq!(&online.path(), file, "after a pull, {default} is the default");
    }
    // basert has no answer (the id is none of its catalog's): among the installed, this machine's q4 (basert's
    // client is CUDA's everywhere but on macOS).
    let unsaid = tool(here, &both, None).pull(&["--offline"]);
    assert_eq!((&unsaid.path(), &unsaid.started), (if cfg!(target_os = "macos") { &q4 } else { &cuda_q4 }, &and_its_default));

    // A quant named with `--target` is the install of that quant, whichever others are installed: the same one
    // offline, where it is chosen among the installed and basert is asked for its list alone, and after a pull,
    // where basert planned it. Naming q4 is not the same as naming none.
    let q8_beside_f16 = [("default-f16", f16.as_path()), ("default-q8", q8.as_path())];
    let q8_beside_q4 = [("default-q4", q4.as_path()), ("default-q8", q8.as_path())];
    let q8_beside_cuda = [("cuda-q4mix", cuda_q4.as_path()), ("default-q8", q8.as_path())];
    let fp4 = [("default-mxfp4", mxfp4.as_path()), ("default-nvfp4", nvfp4.as_path()), ("default-q4", q4.as_path())];
    for (installed, target, file) in [
        (&q8_beside_f16[..], "base-q8", &q8),
        (&q8_beside_q4[..], "base-q8", &q8),
        (&q8_beside_cuda[..], "base-q8", &q8),
        (&no_q4_release[..], "base-q4", &q4),
        (&fp4[..], "mxfp4", &mxfp4),
        (&fp4[..], "nvfp4", &nvfp4),
        (&fp4[..], "base-nvfp4", &nvfp4),
        (&fp4[..], "base-q4", &q4),
    ] {
        let named: Vec<&str> = installed.iter().map(|(variant, _)| *variant).collect();
        let offline = tool(here, installed, Some("default-bf16")).pull(&["--offline", "--target", target]);
        assert_eq!((&offline.path(), &offline.started), (file, &its_list), "--target {target} offline, among {named:?}");
        let online = tool(here, installed, Some("default-bf16")).pull(&["--target", target]);
        assert_eq!(&online.path(), file, "--target {target} after a pull, among {named:?}");
        assert!(online.started.iter().any(|line| line.ends_with(&format!("--target {target} --dry-run"))), "a pull asks basert its plan: {:?}", online.started);
    }
    // No install of the quant named, offline: as a bare id was picked before, and still nothing but the list.
    let offline = tool(here, &[("default-f16", &f16), ("default-q4", &q4)], None).pull(&["--offline", "--target", "base-q8"]);
    assert_eq!((offline.path(), &offline.started), (q4.clone(), &its_list));
    let _ = std::fs::remove_dir_all(&root);
}
