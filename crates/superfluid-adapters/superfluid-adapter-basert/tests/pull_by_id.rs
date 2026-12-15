//! A model named by its id is found through the `basert` tool, which the worker looks for by the name the tool's
//! file has on this system: `basert`, and `basert.exe` on Windows. The worker's `pull` is run as `superfluid serve
//! <id>` runs it, with the tool in a directory of PATH.
//!
//! With several variants of the id installed, the one served is the one basert takes for the pull. After a pull
//! that is the variant basert planned. Offline it is chosen among the installs basert lists: the quant `--target`
//! names, or with none named the catalog's default for the id, which basert lists in a models directory of its own
//! with a copy of its catalog. Offline nothing that could plan a pull is started, each list is kept to the catalog
//! basert has, and what is served is a file that is there, whatever a cache cleaner takes away meanwhile.
//!
//! This binary plays both parts: the test, and the `basert` tool, which lists the installs the test names in the
//! models directory the test gives it, and the catalog of whichever models directory it is given, and writes down
//! each way it is started.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TEST: &str = "a_model_id_is_found_through_the_basert_tool_on_path";
const ID: &str = "basecompute/Qwen3-0.6B-BaseQuant";
/// The installs the tool lists, as the test names them: `variant=path`, one to a line. Each is listed while its file
/// is there, and in the models directory the test gives the worker, `HOME`, alone.
const INSTALLED: &str = "PULL_BY_ID_INSTALLED";
/// The models directory the test gives the worker.
const HOME: &str = "PULL_BY_ID_HOME";
/// The catalog the tool has in a models directory, as the test writes it there: the variants of the id it lists,
/// in its order. Basert's own copy has another form; this tool reads only its own.
const CATALOG: &str = ".catalog-cache.json";
/// The variant the tool takes for a pull that names no quant.
const DEFAULT: &str = "PULL_BY_ID_DEFAULT";
/// A file the tool takes away right after it has listed what is installed: a cache cleaner between two looks.
const VANISH: &str = "PULL_BY_ID_VANISH";
/// The file the tool writes each of its command lines to.
const STARTED: &str = "PULL_BY_ID_STARTED";
/// What the tool writes after a command line it was given with `BASERT_CATALOG_OFFLINE` set.
const CACHED: &str = " (the catalog it has)";
/// What the tool writes after a command line it was given in another models directory than `HOME`, holding a copy
/// of the catalog, and holding none.
const OWN_WITH_CATALOG: &str = " (a models directory of its own, with the catalog)";
const OWN: &str = " (a models directory of its own)";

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

/// The `basert` tool: `list --json`, `list --remote --json` (the installs, then the catalog's rows not installed),
/// `pull <id> .. --dry-run` and `pull <id> ..`. A pull takes the install of the quant `--target` names (`base-q8` is
/// `default-q8`), and with none named the variant `DEFAULT` names; one it does not hold it would have to fetch, which
/// this tool cannot.
fn basert(args: &[String]) {
    use std::io::Write;
    let dir = PathBuf::from(std::env::var_os("BASERT_MODELS_DIR").expect("a models directory"));
    let home = dir == Path::new(&std::env::var_os(HOME).expect("the test's models directory"));
    let catalog: Vec<String> = std::fs::read(dir.join(CATALOG)).ok().and_then(|json| serde_json::from_slice(&json).ok()).unwrap_or_default();
    let started = std::env::var_os(STARTED).expect("where the tool writes how it was started");
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(started).unwrap();
    let cached = if std::env::var_os("BASERT_CATALOG_OFFLINE").is_some() { CACHED } else { "" };
    let own = match (home, dir.join(CATALOG).is_file()) {
        (true, _) => "",
        (false, true) => OWN_WITH_CATALOG,
        (false, false) => OWN,
    };
    writeln!(log, "{}{cached}{own}", args.join(" ")).unwrap();
    let installed = std::env::var(INSTALLED).expect("the installs the tool lists");
    let installed: Vec<(&str, &str)> =
        installed.lines().filter_map(|line| line.split_once('=')).filter(|(_, path)| home && Path::new(path).is_file()).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["list", "--json"] | ["list", "--remote", "--json"] => {
            let mut rows: Vec<serde_json::Value> = installed
                .iter()
                .map(|(variant, path)| serde_json::json!({"id": ID, "variant": variant, "size_bytes": 4, "installed": true, "source_kind": "local", "path": path}))
                .collect();
            if args[1] == "--remote" {
                let not_installed = catalog.iter().filter(|variant| !installed.iter().any(|(v, _)| v == variant));
                rows.extend(not_installed.map(|variant| serde_json::json!({"id": ID, "variant": variant, "size_bytes": 4, "installed": false, "source_kind": "catalog"})));
            }
            println!("{}", serde_json::Value::Array(rows));
            if args[1] == "--json" {
                if let Some(vanish) = std::env::var_os(VANISH) {
                    std::fs::remove_file(vanish).unwrap();
                }
            }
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
    /// The variants of the id its catalog lists, None for no copy of a catalog in its models directory.
    catalog: Option<&'a [&'a str]>,
    /// The variant it takes for a pull that names no quant, if it has one for the id.
    default: Option<&'a str>,
    /// The install it takes away right after listing what is installed.
    vanish: Option<&'a Path>,
}

impl Tool<'_> {
    /// The worker's `pull <id> <args>`.
    fn pull(&self, args: &[&str]) -> Pulled {
        let home = self.root.join("cache");
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        if let Some(catalog) = self.catalog {
            std::fs::write(home.join(CATALOG), serde_json::to_vec(catalog).unwrap()).unwrap();
        }
        for (_, file) in self.installed {
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, b"BASE").unwrap();
        }
        let started = self.root.join("started.log");
        let _ = std::fs::remove_file(&started);
        let installed: Vec<String> = self.installed.iter().map(|(variant, file)| format!("{variant}={}", file.display())).collect();
        let mut worker = Command::new(env!("CARGO_BIN_EXE_superfluid-worker-basert"));
        match self.default {
            Some(default) => worker.env(DEFAULT, default),
            None => worker.env_remove(DEFAULT),
        };
        match self.vanish {
            Some(vanish) => worker.env(VANISH, vanish),
            None => worker.env_remove(VANISH),
        };
        let out = worker
            .arg("pull")
            .arg(ID)
            .args(args)
            .env("PATH", self.path)
            .env(INSTALLED, installed.join("\n"))
            .env(HOME, &home)
            .env("BASERT_MODELS_DIR", &home)
            .env(STARTED, &started)
            .env_remove("BASERT_CLI")
            .env_remove("BASERT_CATALOG_OFFLINE")
            // No libbaseRT is loaded, so there is none to find the tool beside: PATH is what finds it.
            .env("BASERT_LIB", self.root.join("no-libbaseRT"))
            .env("SUPERFLUID_HOME", self.root.join("home"))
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
    let tool = |installed, catalog, default| Tool { path: &bin, root: &root, installed, catalog, default, vanish: None };
    // basert's client is Metal's on macOS and CUDA's everywhere else: its own q4 of the id
    let (own_q4, own_q4_file) = if cfg!(target_os = "macos") { ("default-q4", &q4) } else { ("cuda-q4mix", &cuda_q4) };
    // Offline the tool is started for its list, and for a bare id among several installs for its catalog's rows in
    // a models directory of its own: each time kept to the catalog it has, and never for a plan.
    let its_list = vec![format!("list --json{CACHED}")];
    let and_its_catalog = vec![format!("list --json{CACHED}"), format!("list --remote --json{CACHED}{OWN_WITH_CATALOG}")];
    let and_no_catalog = vec![format!("list --json{CACHED}"), format!("list --remote --json{CACHED}{OWN}")];

    let one = [("default-q4", q4.as_path())];
    let found = tool(&one, None, None).pull(&["--offline"]);
    assert!(found.out.status.success(), "the tool is on PATH as {}: {}", exe.display(), String::from_utf8_lossy(&found.out.stderr));
    assert_eq!((found.path(), &found.started), (q4.clone(), &its_list));

    // With no tool there, the worker names the file it looked for.
    let none = Tool { path: &empty, ..tool(&one, None, None) }.pull(&["--offline"]);
    let why = String::from_utf8_lossy(&none.out.stderr);
    assert!(!none.out.status.success() && why.contains(&format!("no basert{} beside libbaseRT or on PATH", std::env::consts::EXE_SUFFIX)), "{why}");

    // No quant named, several installed: the catalog's default for the id, among the installs, this machine's own
    // first. The same after a pull, where basert planned it.
    let both = [("cuda-q4mix", cuda_q4.as_path()), ("default-q4", q4.as_path())];
    let no_q4_release = [("default-bf16", bf16.as_path()), ("default-q4", q4.as_path())];
    let mixed = [("cuda-q4mix", cuda_q4.as_path()), ("default-bf16", bf16.as_path())];
    let qwen: &[&str] = &["default-q4", "default-q8", "cuda-q4mix", "cuda-q8"];
    let bf16_alone: &[&str] = &["default-bf16"];
    for (installed, catalog, default, file) in
        [(&both[..], qwen, own_q4, own_q4_file), (&no_q4_release[..], bf16_alone, "default-bf16", &bf16), (&mixed[..], bf16_alone, "default-bf16", &bf16)]
    {
        for args in [&["--offline"][..], &["--offline", "--force"], &["--offline", "--revision", "v1"]] {
            let offline = tool(installed, Some(catalog), Some(default)).pull(args);
            assert_eq!((&offline.path(), &offline.started), (file, &and_its_catalog), "{default} is the default, {args:?}");
        }
        let online = tool(installed, Some(catalog), Some(default)).pull(&[]);
        assert_eq!(&online.path(), file, "after a pull, {default} is the default");
    }
    // A repository the catalog does not hold: q4 among the installed. With no q4 that this machine loads, not
    // another backend's bundle while there is one it does.
    let raw = [("default-f16", f16.as_path()), ("default-q4", q4.as_path())];
    let unheld = tool(&raw, None, None).pull(&["--offline"]);
    assert_eq!((unheld.path(), &unheld.started), (q4.clone(), &and_no_catalog));
    let foreign_first = [("cuda-q4mix", cuda_q4.as_path()), ("default-f16", f16.as_path())];
    let fallback = tool(&foreign_first, None, None).pull(&["--offline"]);
    assert_eq!(&fallback.path(), if cfg!(target_os = "macos") { &f16 } else { &cuda_q4 });

    // A cache cleaner takes the listed q4 away before the worker chooses: no plan is started, so nothing can reach the
    // Hub, and what is served is a file that is there (the one left, which needs nothing more asked).
    let raced = Tool { vanish: Some(&q4), ..tool(&raw, None, None) }.pull(&["--offline"]);
    assert_eq!((raced.path(), &raced.started), (f16.clone(), &its_list));
    assert!(!q4.exists() && f16.is_file());
    let raced = Tool { vanish: Some(&q4), ..tool(&one, None, None) }.pull(&["--offline"]);
    let why = String::from_utf8_lossy(&raced.out.stderr);
    assert!(!raced.out.status.success() && why.contains("no installed model") && why.contains("offline: nothing was pulled"), "{why}");
    assert_eq!(raced.started, its_list);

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
        let offline = tool(installed, Some(bf16_alone), Some("default-bf16")).pull(&["--offline", "--target", target]);
        assert_eq!((&offline.path(), &offline.started), (file, &its_list), "--target {target} offline, among {named:?}");
        let online = tool(installed, Some(bf16_alone), Some("default-bf16")).pull(&["--target", target]);
        assert_eq!(&online.path(), file, "--target {target} after a pull, among {named:?}");
        assert!(online.started.iter().any(|line| line.ends_with(&format!("--target {target} --dry-run"))), "a pull asks basert its plan: {:?}", online.started);
    }
    // No install of the quant named, offline: as a bare id was picked before, and still nothing but the list.
    let offline = tool(&raw, None, None).pull(&["--offline", "--target", "base-q8"]);
    assert_eq!((offline.path(), &offline.started), (q4.clone(), &its_list));
    let _ = std::fs::remove_dir_all(&root);
}
