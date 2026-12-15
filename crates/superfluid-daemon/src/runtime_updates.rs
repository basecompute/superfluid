//! Runtime updates on their own: a runtime (baseRT, say) can publish a release this superfluid runs between two
//! releases of superfluid, and without this a user stays on the runtime they had until superfluid itself moves.
//!
//! The daily read (`superfluid self check --record`) also asks each installed runtime's adapter for the newest
//! install it would make here and keeps the answers in `$SUPERFLUID_HOME/runtime-check.json`. A command that serves
//! (the commands `autoupdate::updates_first` names) then, from that record alone, runs `superfluid runtime update <id>`
//! for each runtime whose newest install is not here yet: in the foreground in a terminal, as the update of superfluid
//! itself is made, else as one line per release. A runtime pinned to an install, or one a running server uses, stays
//! as it is (one line says so) and is tried again at the next launch; a failed update is not tried again for a day.
//!
//! The wait (`superfluid self auto-update wait <days>`) governs these as it does superfluid's own updates: the read
//! asks each adapter for the newest install whose release was out that long, the record says which wait it was read
//! under, and the update a launch runs asks for the same. `superfluid runtime update <id>` run by hand takes the
//! newest at once. Only an adapter that reads a release listing (basert) has releases to hold back: a version in an
//! adapter's own recipe came with the superfluid that carries it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{json, Value};
use superfluid_adapter_kit::install::Request;

use crate::installs;
use crate::runtime_pick::RuntimeId;
use crate::runtimes::Catalog;
use crate::selfupdate;

const FILE: &str = "runtime-check.json";
const DAY: u64 = 24 * 60 * 60;

/// The newest install a runtime's adapter would make here, as the last read found it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Newest {
    pub install: String,
    pub version: String,
}

/// `$SUPERFLUID_HOME/runtime-check.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Record {
    pub checked_at: u64,
    /// The wait, in days, the newest installs were read under: each was out that long when it was read.
    pub wait: u32,
    /// By runtime id (`basert`).
    pub newest: BTreeMap<String, Newest>,
    /// The install an automatic update last tried, and when, by runtime id.
    pub attempted: BTreeMap<String, (String, u64)>,
    /// The install the last line was printed for, by runtime id: one line per release.
    pub notified: BTreeMap<String, String>,
}

impl Record {
    fn path(home: &Path) -> PathBuf {
        home.join(FILE)
    }

    pub fn read(home: &Path) -> Record {
        let Some(v) = std::fs::read_to_string(Self::path(home)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else {
            return Record::default();
        };
        let map = |k: &str| v[k].as_object().cloned().unwrap_or_default();
        Record {
            checked_at: v["checked_at"].as_u64().unwrap_or(0),
            wait: v["wait_days"].as_u64().and_then(|d| u32::try_from(d).ok()).unwrap_or(0),
            newest: map("newest")
                .into_iter()
                .filter_map(|(id, n)| Some((id, Newest { install: n["install"].as_str()?.to_string(), version: n["version"].as_str()?.to_string() })))
                .collect(),
            attempted: map("attempted").into_iter().filter_map(|(id, a)| Some((id, (a["install"].as_str()?.to_string(), a["at"].as_u64()?)))).collect(),
            notified: map("notified").into_iter().filter_map(|(id, n)| Some((id, n.as_str()?.to_string()))).collect(),
        }
    }

    pub fn write(&self, home: &Path) -> Result<(), String> {
        std::fs::create_dir_all(home).map_err(|e| format!("{}: {e}", home.display()))?;
        let v = json!({
            "checked_at": self.checked_at,
            "wait_days": self.wait,
            "newest": self.newest.iter().map(|(id, n)| (id.clone(), json!({"install": n.install, "version": n.version}))).collect::<serde_json::Map<_, _>>(),
            "attempted": self.attempted.iter().map(|(id, (i, at))| (id.clone(), json!({"install": i, "at": at}))).collect::<serde_json::Map<_, _>>(),
            "notified": self.notified.iter().map(|(id, i)| (id.clone(), json!(i))).collect::<serde_json::Map<_, _>>(),
        });
        crate::autoupdate::write_atomically(&Self::path(home), format!("{v:#}\n").as_bytes())
    }

    /// Whether the daily read is due for the runtimes (kept apart from superfluid's own: a server that stays up reads
    /// superfluid's listing hourly, which would otherwise keep this from ever being read again).
    pub fn due(&self) -> bool {
        selfupdate::now_secs().saturating_sub(self.checked_at) >= DAY
    }

    /// Whether what the record names may be installed, or said to be out, under `wait`: it was read under that wait
    /// or a longer one, and a release out that long then is out that long now.
    pub fn answers(&self, wait: u32) -> bool {
        self.wait >= wait
    }

    /// The record for a read under `wait`: one read under a shorter wait names releases this wait may still hold
    /// back, so it names nothing until the read is made.
    fn under(self, wait: u32) -> Record {
        match self.answers(wait) {
            true => self,
            false => Record { wait, newest: BTreeMap::new(), ..self },
        }
    }

    fn tried(&self, id: &str, install: &str) -> bool {
        self.attempted.get(id).is_some_and(|(i, at)| i == install && selfupdate::now_secs().saturating_sub(*at) < DAY)
    }
}

/// Marks the read under `wait` made now, so the launches after the one that starts it do not start it again.
pub fn claim(home: &Path, wait: u32) {
    let record = Record::read(home).under(wait);
    let _ = Record { checked_at: selfupdate::now_secs(), ..record }.write(home);
}

/// The runtimes installed here, by id.
pub(crate) fn installed(catalog: &Catalog) -> Vec<RuntimeId> {
    let mut ids: Vec<RuntimeId> = std::fs::read_dir(catalog.home().join("runtimes"))
        .map(|rd| rd.flatten().filter_map(|e| e.file_name().to_str().and_then(RuntimeId::parse)).collect())
        .unwrap_or_default();
    ids.retain(|id| id.install().is_none() && !installs::list(catalog, *id).is_empty());
    ids.sort();
    ids.dedup();
    ids
}

/// The backend family an install was made for (`metal`, `cuda`, ...), as `runtime update` plans with it.
fn family(backend: &str) -> String {
    backend.split(['-', '_']).next().unwrap_or(backend).to_string()
}

/// The read: each installed runtime's adapter asked for the newest install it makes here for the backend of the
/// default install, of the releases out `wait` days. An adapter that could not reach its listing (an offline plan)
/// leaves what the record held, where that was read under this wait or a longer one.
pub fn record(home: &Path, catalog: &Catalog, wait: u32) -> Record {
    let mut record = Record::read(home).under(wait);
    for id in installed(catalog) {
        let Some(current) = installs::default(catalog, id) else {
            continue;
        };
        let Ok(installer) = installs::installer(catalog, id) else {
            continue;
        };
        let req = Request { backend: Some(family(&current.manifest.backend)), published_by: selfupdate::published_by(wait), ..Request::default() };
        let Ok(plans) = installs::plan(&installer, &req) else {
            continue;
        };
        let newest = &plans.plans[0];
        if newest.offline.is_some() {
            continue;
        }
        record.newest.insert(id.name().to_string(), Newest { install: newest.install.clone(), version: newest.version.clone() });
    }
    record.checked_at = selfupdate::now_secs();
    record.wait = wait;
    let _ = record.write(home);
    record
}

/// What a launch runs to update runtime `id` under `wait`: `runtime update <id>`, for the newest install out that long.
fn update_args(id: RuntimeId, wait: u32) -> Vec<String> {
    let mut args = vec!["runtime".to_string(), "update".to_string(), id.name().to_string()];
    if let Some(day) = selfupdate::published_by(wait) {
        args.extend(["--published-by".to_string(), day]);
    }
    args
}

/// What a launch does about one runtime the record says is behind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Step {
    /// `runtime update <id>` now.
    Update,
    /// A line, once per release: `why` says why it is not updated now.
    Say(String),
    /// Nothing (a line was printed for this release already, or the update was tried within the day).
    Nothing,
}

/// The runtimes the record names a newer install for than the one here, each with its newest: not one installed
/// already, not older than the default install, and not a build of the user's own.
pub(crate) fn behind(record: &Record, catalog: &Catalog) -> Vec<(RuntimeId, installs::Install, Newest)> {
    installed(catalog)
        .into_iter()
        .filter_map(|id| {
            let newest = record.newest.get(id.name())?.clone();
            let current = installs::default(catalog, id)?;
            if installs::list(catalog, id).iter().any(|i| i.name == newest.install) {
                return None;
            }
            if installs::not_an_update(&current.manifest.version, &newest.version).is_some() || current.manifest.version == newest.version {
                return None;
            }
            Some((id, current, newest))
        })
        .collect()
}

/// What to do about runtime `id`, behind at `current` with `newest` out: `update` whether this launch updates (a
/// terminal, updates on), `pinned` the install it is pinned to, `in_use` whether a running process uses `current`.
pub(crate) fn step(record: &Record, id: RuntimeId, current: &str, newest: &Newest, update: bool, pinned: Option<&str>, in_use: bool) -> Step {
    let name = id.name();
    let command = format!("superfluid runtime update {name}");
    let once = |why: String| match record.notified.get(name) == Some(&newest.install) {
        true => Step::Nothing,
        false => Step::Say(why),
    };
    let out = format!("{name} {} is available (this is {current})", newest.version);
    if let Some(pin) = pinned {
        return once(format!("{out}; {name} is pinned to {pin}: `{command}` updates it"));
    }
    if !update {
        return once(format!("{out}: `{command}` installs it"));
    }
    if in_use {
        // Not marked notified: the next launch, with the server gone, updates it.
        return Step::Say(format!("{out}; a running server uses {current}, so it updates at the next launch once none does (`{command}` updates it now)"));
    }
    if record.tried(name, &newest.install) {
        return once(format!("{out}; its update failed within the day: `{command}` tries again"));
    }
    Step::Update
}

/// What a launch in `mode` runs before its command: each runtime the record says is behind is updated (or named,
/// once). `wait` is the wait here: a record read under a shorter one names nothing for this launch, and is read
/// again. `skip` is the runtime the command itself installs, updates, repairs or removes, which it is left to.
pub(crate) fn at_launch(home: &Path, exe: &Path, update: bool, wait: u32, skip: Option<RuntimeId>) {
    let catalog = Catalog::from_env();
    let mut record = Record::read(home);
    if !record.answers(wait) {
        return;
    }
    let behind = behind(&record, &catalog);
    if behind.is_empty() {
        return;
    }
    for (id, current, newest) in behind {
        if Some(id) == skip {
            continue;
        }
        let pinned = installs::pinned(&catalog, id);
        let in_use = update && !selfupdate::pids_using(&current.dir).is_empty();
        match step(&record, id, &current.name, &newest, update, pinned.as_deref(), in_use) {
            Step::Nothing => {}
            Step::Say(line) => {
                eprintln!("superfluid: {line}");
                if !in_use {
                    record.notified.insert(id.name().to_string(), newest.install.clone());
                }
            }
            Step::Update => {
                record.attempted.insert(id.name().to_string(), (newest.install.clone(), selfupdate::now_secs()));
                let _ = record.write(home);
                eprintln!("superfluid: updating {id} {} to {}", current.name, newest.version);
                let mut cmd = Command::new(exe);
                cmd.args(update_args(id, wait))
                    .env("SUPERFLUID_HOME", catalog.home())
                    .env(crate::autoupdate::NO_UPDATE_ENV, "1")
                    .env(selfupdate::NO_CHECK_ENV, "1")
                    .stdin(Stdio::null())
                    .stdout(crate::autoupdate::stderr_for_child());
                match crate::exec::when_not_busy(|| cmd.status()) {
                    Ok(s) if s.success() => {}
                    Ok(s) => eprintln!("superfluid: {id} was not updated ({s}); `superfluid runtime update {id}` tries again"),
                    Err(e) => eprintln!("superfluid: {id} was not updated ({e}); `superfluid runtime update {id}` tries again"),
                }
            }
        }
    }
    // Re-read before writing: the update just run may have written nothing here, but another launch might have.
    let mut now = Record::read(home);
    now.notified.extend(record.notified);
    now.attempted.extend(record.attempted);
    let _ = now.write(home);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn newest(v: &str) -> Newest {
        Newest { install: format!("{v}-metal"), version: v.to_string() }
    }

    fn b() -> RuntimeId {
        RuntimeId::new("basert")
    }

    #[test]
    fn a_runtime_behind_updates_in_a_terminal() {
        let r = Record::default();
        assert_eq!(step(&r, b(), "0.5.5-metal", &newest("0.5.9"), true, None, false), Step::Update);
    }

    #[test]
    fn without_a_terminal_one_line_per_release() {
        let mut r = Record::default();
        assert!(matches!(step(&r, b(), "0.5.5-metal", &newest("0.5.9"), false, None, false), Step::Say(l) if l.contains("basert 0.5.9 is available")));
        r.notified.insert("basert".into(), "0.5.9-metal".into());
        assert_eq!(step(&r, b(), "0.5.5-metal", &newest("0.5.9"), false, None, false), Step::Nothing);
        assert!(matches!(step(&r, b(), "0.5.5-metal", &newest("0.5.10"), false, None, false), Step::Say(_)), "a later release is named again");
    }

    #[test]
    fn a_pinned_runtime_is_only_named() {
        let r = Record::default();
        assert!(matches!(step(&r, b(), "0.5.5-metal", &newest("0.5.9"), true, Some("0.5.5-metal"), false), Step::Say(l) if l.contains("pinned")));
    }

    #[test]
    fn one_a_server_uses_waits_for_the_next_launch_and_says_so_each_time() {
        let mut r = Record::default();
        r.notified.insert("basert".into(), "0.5.9-metal".into());
        assert!(matches!(step(&r, b(), "0.5.5-metal", &newest("0.5.9"), true, None, true), Step::Say(l) if l.contains("next launch")));
    }

    #[test]
    fn a_failed_update_waits_a_day() {
        let mut r = Record::default();
        r.attempted.insert("basert".into(), ("0.5.9-metal".into(), selfupdate::now_secs()));
        assert!(matches!(step(&r, b(), "0.5.5-metal", &newest("0.5.9"), true, None, false), Step::Say(_)));
        r.attempted.insert("basert".into(), ("0.5.9-metal".into(), selfupdate::now_secs() - DAY - 1));
        assert_eq!(step(&r, b(), "0.5.5-metal", &newest("0.5.9"), true, None, false), Step::Update);
    }

    #[test]
    fn the_record_reads_back_what_it_wrote() {
        let home = std::env::temp_dir().join(format!("sf-rtcheck-{}", std::process::id()));
        let mut r = Record { checked_at: 42, wait: 3, ..Record::default() };
        r.newest.insert("basert".into(), newest("0.5.9"));
        r.attempted.insert("basert".into(), ("0.5.9-metal".into(), 7));
        r.notified.insert("llamacpp".into(), "b1-cpu".into());
        r.write(&home).unwrap();
        assert_eq!(Record::read(&home), r);
        assert!(Record { checked_at: 0, ..Record::default() }.due());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn a_record_read_under_a_shorter_wait_names_nothing_for_a_longer_one() {
        let mut r = Record { checked_at: 42, wait: 3, ..Record::default() };
        r.newest.insert("basert".into(), newest("0.5.9"));
        r.notified.insert("basert".into(), "0.5.8-metal".into());
        assert!(r.answers(3) && r.answers(0), "out 3 days is out for any shorter wait");
        assert!(!r.answers(7));
        assert_eq!(r.clone().under(3), r);
        assert_eq!(r.clone().under(0), r, "a read under a longer wait is kept: it names nothing a shorter one holds back");
        let held = r.clone().under(7);
        assert_eq!((held.wait, held.newest.len(), held.checked_at, &held.notified), (7, 0, 42, &r.notified));
        assert!(!Record::default().answers(1), "a record that states no wait was read under none");
    }

    #[test]
    fn a_claim_for_a_longer_wait_drops_what_the_record_named() {
        let home = std::env::temp_dir().join(format!("sf-rtclaim-{}", std::process::id()));
        let mut r = Record { checked_at: 1, wait: 0, ..Record::default() };
        r.newest.insert("basert".into(), newest("0.5.9"));
        r.write(&home).unwrap();
        claim(&home, 0);
        assert_eq!(Record::read(&home).newest, r.newest, "the same wait: what it named stands while the read is made");
        claim(&home, 7);
        let claimed = Record::read(&home);
        assert_eq!((claimed.wait, claimed.newest.len(), claimed.due()), (7, 0, false), "nothing to update from until the read lands");
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn an_update_under_a_wait_asks_for_what_was_out_that_long() {
        assert_eq!(update_args(b(), 0), ["runtime", "update", "basert"]);
        let waited = update_args(b(), 7);
        assert_eq!(waited[..4], ["runtime", "update", "basert", "--published-by"]);
        assert_eq!(Some(waited[4].clone()), selfupdate::published_by(7));
        let day = |s: &str| s.split('-').map(|p| p.parse::<i64>().unwrap()).collect::<Vec<_>>();
        assert_eq!(day(&waited[4]).len(), 3, "{}", waited[4]);
        assert!(selfupdate::out_for(&waited[4], 7, (selfupdate::now_secs() / 86_400) as i64), "a release of that day has been out the wait");
        assert!(selfupdate::published_by(8).unwrap() < waited[4], "a longer wait, an earlier day");
    }
}
