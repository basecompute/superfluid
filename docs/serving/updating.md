# Updating Superfluid

Superfluid updates itself: a command run in a terminal installs a newer release before it goes on, and `superfluid self update` installs one by hand. Releases are kept side by side, so an update never overwrites the copy that is running and the version it replaced stays for going back.

```sh
superfluid self check            # is a newer release out?
superfluid self update           # install the newest release that fits this machine
superfluid self update --dry-run # say what it would do
superfluid self list             # the versions here, which is current, which was replaced
superfluid self use 0.1.3        # go back to a version that is still here
superfluid self auto-update off  # no automatic updates (on turns them back on; neither says which)
superfluid self auto-update wait 3  # automatic updates wait 3 days after a release (0: as soon as it is out)
```

## Automatic updates

`serve`, `launch`, `node`, `top` and `runtime install|update|repair|remove|use`, run in a terminal, look at what the last read of the release listing found. The read is made at most once a day, by a `superfluid self check --record` started in the background in a session of its own, so the command never waits on the network; the first command after the day is up starts it and goes on.

When that read found a release newer than the one running, out as long as the wait asks (no wait by default: see [The wait](#the-wait)) and fitting the engine here (the same ABI rule as `self update`), the command updates first:

```text
Updating superfluid 0.2.1 → 0.2.2 · release notes: https://github.com/basecompute/superfluid/releases/tag/v0.2.2
  superfluid-aarch64-apple-darwin.tar.gz [####################....................]  50%  13.5/27.0 MB
superfluid: updating llamacpp (b12722-metal) with superfluid 0.2.2
superfluid 0.2.2 is in use · `superfluid self use 0.2.1` goes back · `superfluid self auto-update off` turns automatic updates off
```

1. The release is placed and made current as `self update --version 0.2.2` would place it: the download checked against its SHA-256, the new copy proved before `current` moves (see [What an update does](#what-an-update-does)).
2. Each runtime installed under `$SUPERFLUID_HOME/runtimes` is updated by the new version (`runtime update <id>`), which installs the newest build it is tested with, and with it the new version's worker. When that build is the one installed already, the install keeps the worker the old version copied in; if the new version cannot run it (`superfluid runtimes` reports it broken, say a worker that speaks an older protocol), it installs it again (`runtime repair <id>`). A runtime pinned with `superfluid runtime use` stays on its pin, and one whose default install a running process uses (runs its worker, or has loaded a library from it, as `superfluid-workerd` loads the baseRT engine) stays until none does; each says so. The runtime `runtime install`, `repair` or `remove` names is left to that command. What these say goes to stderr, so the command's stdout (`launch --print`, a log) holds only its own output.
3. The command is run again by the new version, with `SUPERFLUID_UPDATED_FROM` set to the old version, for that run alone (it updates nothing; what it starts updates as any command does). On Unix the new version takes the process's place; on Windows, which has no such call, the old version starts the new one with the same console and waits for it to end.

An update that fails (offline, a download that does not check out, a copy that does not start, another update already running, Ctrl+C) prints one line and the command goes on with the version it was started as; it is not tried again until the next day's read. One that made the new version current and then failed to place a link beside it (a prefix that may no longer be written to) says what failed and goes on as an update, since every later run is the new version:

```text
couldn't update superfluid to 0.2.2: fetching https://github.com/... failed: curl: (6) Could not resolve host: github.com; staying on 0.2.1
```

Going back: `superfluid self use 0.2.1` makes the version it replaced current again (`superfluid self list` shows which versions are here), and `superfluid runtime use <id> <install>` pins a runtime to the install it had, which `runtime update` installs beside, never over; `superfluid runtimes` lists them. An install the update repaired (`runtime repair`, for a worker the new version could not run) was installed again in place with the new version's worker: after going back, `superfluid runtime repair <id>` installs it again with the old version's worker. Going back with `self use` is kept: no automatic update goes to the version it left, or to an older one, again (the line saying it is out is printed once). A later release is updated to as usual, and `superfluid self update`, or `self use` of that version, ends it. The version left is `declined` in `$SUPERFLUID_HOME/update-check.json`.

### The wait

By default an automatic update installs a release as soon as the daily read sees it. To let a release be out a while first, so early reports land before it reaches this machine:

```sh
superfluid self auto-update wait 3   # automatic updates wait 3 days after a release
superfluid self auto-update wait 0   # automatic updates install a release as soon as it is out
superfluid self auto-update          # automatic updates: on · a release installs once it has been out 3 days
```

The wait is `updateWaitDays` in `$SUPERFLUID_HOME/settings.json`, a whole number of days from 0 to 365, counted from the release's publication date on the listing; a missing key means 0, and so does a value that is not such a number, which `self auto-update` names. `SUPERFLUID_UPDATE_WAIT_DAYS=<days>` sets the wait for the shell or service it is set in, over the setting (`self auto-update` says so: `· a release installs once it has been out 7 days (SUPERFLUID_UPDATE_WAIT_DAYS is set)`); a value that is not such a number is ignored, and the setting is used. Superfluid Desktop sets the wait with `superfluid self auto-update wait <days>` to follow its own setting.

The wait governs everything automatic: the update a launch makes, a package manager's update in the background (pinned to the release the wait let through), `self update --auto` and the `auto` of `self check --json`, and the line that says a newer release is out, which names the release an automatic update would take. The daily read keeps the few newest releases that fit here (`releases` in `update-check.json`), and each wait picks from them the newest that has been out that long, so a changed setting, or a shell or service with the variable, goes by its own wait with no read of its own and the listing is still read once a day. Under a wait, the line names the release the wait let through and says that `superfluid self update` (or the package manager's command) installs the newest, which may be a younger one. `superfluid self update` installs the newest release at once, whatever the wait. A runtime that publishes releases of its own between Superfluid's (baseRT) is held to the same wait: the daily read asks its adapter for the newest release out that long, a launch updates to that one and names no younger one, and `superfluid runtime update <id>` installs the newest at once. A build a runtime's adapter lists itself (llama.cpp, MLX) arrives with the Superfluid release that lists it. `superfluid self check` names it and, when an automatic update would take another (or none yet), which one, or why none:

```text
superfluid: newest release: 0.2.4 (published 2026-11-26): `superfluid self update` installs it
superfluid: an automatic update takes 0.2.3 (published 2026-11-20): automatic updates wait 3 days after a release
```

### When nothing is updated

Automatic updates are off with any of these, and the command makes no update:

| switch | for | what is left |
|---|---|---|
| `superfluid self auto-update off` | every run, until `on` | one line per release, saying a newer one is out |
| `--no-update` on any command (before a `--`) | that run, and what it starts | nothing: no read, no line |
| `SUPERFLUID_NO_UPDATE=1` | the environment it is set in | nothing |
| `SUPERFLUID_NO_UPDATE_CHECK=1` | the environment it is set in | nothing |
| `--offline` | that run | nothing |

The setting is `{"autoUpdate": false}` in `$SUPERFLUID_HOME/settings.json` (missing means on); Superfluid Desktop sets it with `superfluid self auto-update on|off` to follow its own switch. A command whose stderr is not a terminal (a service, an app, a pipe), one run with `CI` set, and one that only reads or reports (help, `--version`, `self`, `compat`, `stop`, `runtimes`, `models`, `runtime versions|options`, `session`, `media`, `fleet`, anything with `--json`) update nothing either; the first two print the line, once per release:

```text
superfluid: superfluid 0.2.2 is available (this is 0.2.1): `superfluid self update` installs it · release notes: https://github.com/basecompute/superfluid/releases/tag/v0.2.2 · turn off: superfluid self auto-update off
```

### A copy a package manager installed

A copy from Homebrew, a global npm, pipx, uv or `cargo install` that this user owns is updated by its manager in the background, once per release, with the command `self update` runs for it pinned to the release the daily read chose (`npm install … @basecompute/superfluid@<v>`, `cargo install superfluid --version <v>`, `pipx install --force superfluid-cli==<v>`, `uv tool install --force superfluid-cli==<v>`), so a release published since, or one that does not fit the engine, is not installed in its place. Homebrew takes no version: `brew upgrade` is run, with `HOMEBREW_NO_AUTO_UPDATE=1`, only when `brew info` offers that release; otherwise it is tried again after the next day's read:

```text
Updating superfluid 0.2.1 → 0.2.2 with Homebrew in the background (log: ~/.superfluid/logs/auto-update.log) · release notes: https://github.com/basecompute/superfluid/releases/tag/v0.2.2 · turn off: superfluid self auto-update off
```

The manager replaces the copy the command is running from, so a detached `superfluid self background-update` waits until no Superfluid runs from the copy (this command included: a server keeps its version until it stops), for up to seven days, then runs the manager; what it prints goes to `$SUPERFLUID_HOME/logs/auto-update.log`. The release handed over is `delegated` in `update-check.json`, apart from the line that says a release is out, so a server's hourly line or a run without a terminal does not use it up. Right before it runs the manager it looks again: with automatic updates turned off meanwhile (`superfluid self auto-update off`, also while it waits), or the copy uninstalled or no longer that manager's, it runs nothing. When it runs nothing, gives up after the seven days, or the manager fails, the release is no longer marked handed over: after a failure the next launch prints the line again and the update is handed over again a day later. A pinned formula, another user's Homebrew, an npm folder that needs root, a project's npm dependency, pip in an environment, and every manager on Windows get the line with their command instead. The Superfluid basert installed is basert's to update. Superfluid's automatic updates leave it alone, and the line they print names `basert superfluid install`. basert's own automatic updates, made when a `basert` command runs in a terminal, bring it to the newest release that serves basert's engine. `basert superfluid install <older version>` goes back.

### Apps and scripts

An app that keeps Superfluid up to date (Superfluid Desktop) runs the automatic update itself, with no terminal:

```sh
superfluid self update --auto   # what an automatic update would install, installed now (--json: what it did, as one object)
superfluid self check --json    # what is out, and what --auto would install
```

`self update --auto` reads the release listing now and applies the same rules as an update at a launch: the newest release out as long as the wait asks that fits the engine here, not one `self use` went back from, and nothing at all with automatic updates off (the setting, `SUPERFLUID_NO_UPDATE`, `SUPERFLUID_NO_UPDATE_CHECK`, `CI`). It installs that release the same way, then updates and repairs the runtimes as above, and prints the lines above on stderr; the download is a line per tenth (`downloading superfluid-aarch64-apple-darwin.tar.gz: 45%`) when stderr is not a terminal. When there is nothing to do it prints why on stdout (`automatic updates are off (superfluid self auto-update off)`, `superfluid 0.2.2 is up to date for automatic updates`, ``superfluid 0.2.3 (published 2026-11-26) is held off: automatic updates wait 3 days after a release; `superfluid self update` installs it now``, `you went back from 0.2.3 with self use; it stays until a newer release is out`) and exits 0. It exits 1 when the update fails (the version in use stays), and 3 for a copy a package manager or basert updates, naming that copy's command. `--yes` is accepted; nothing is asked.

With `--json` it also prints one object on stdout at the end (the line saying why nothing was done then goes to stderr), with the same exit codes; `result` is `updated`, `none`, `off`, `failed` or `not-ours`, `installed` the version it made current, and each runtime's `outcome` is `updated`, `repaired`, `unchanged`, `pinned`, `in-use` or `failed` (its install stays, `reason` says why):

```json
{"from":"0.2.2","installed":"0.2.3","result":"updated","reason":null,"notes":"https://github.com/basecompute/superfluid/releases/tag/v0.2.3","runtimes":[{"id":"llamacpp","outcome":"failed","from":"b8100-metal","to":null,"reason":"llamacpp was not updated (exit status: 23); `superfluid runtime update llamacpp` tries again"}]}
```

`self check --json` prints one object, from a read of the listing made now:

```json
{"current":"0.2.2","newest":"0.2.4","auto":"0.2.3","autoReason":null,"notes":"https://github.com/basecompute/superfluid/releases/tag/v0.2.4","autoUpdate":true,"waitDays":3}
```

`newest` is the newest release that fits here and is newer than `current` (what `self update` installs), with `notes` its release notes; `auto` is what `self update --auto` would install, and when it is `null`, `autoReason` is the line `--auto` would print; `autoUpdate` is whether automatic updates are on here, and `waitDays` the wait, in days ([The wait](#the-wait)).

## Where releases live

The install script unpacks a release under `$SUPERFLUID_HOME/versions/<version>/` (`~/.superfluid/versions`) and links `superfluid`, `superfluid-workerd` and `superfluid-noded` in `$SUPERFLUID_PREFIX/bin` (`~/.local/bin`) to it through a `current` link:

```text
~/.local/bin/superfluid            -> ~/.superfluid/versions/current/bin/superfluid
~/.local/bin/superfluid-0.1.3      -> ~/.superfluid/versions/0.1.3/bin/superfluid
~/.superfluid/versions/current     -> 0.1.4
~/.superfluid/versions/0.1.4/      bin/ libexec/superfluid/ compat.json
~/.superfluid/versions/0.1.3/
```

The install script places the release it downloaded with that release's own `superfluid self install`, which proves it the way an update does; a release that is refused stops the script, and nothing is copied in its place. Only a release from before `self install` existed is copied into `~/.local/bin` the old way.

Each version finds its workers beside its own real executable, so a server started from 0.1.3 keeps spawning 0.1.3's workers after 0.1.4 became current. The `superfluid-<version>` names run a specific copy.

### On Windows

Versions are kept the same way, under `%USERPROFILE%\.superfluid\versions`. An ordinary Windows user may make no symbolic link, so the two links are something else there:

```text
%LOCALAPPDATA%\Programs\superfluid\bin\superfluid.exe        a launcher
%LOCALAPPDATA%\Programs\superfluid\bin\superfluid-versions   the path of the versions folder
%USERPROFILE%\.superfluid\versions\current                   a file that holds "0.2.1"
%USERPROFILE%\.superfluid\versions\0.2.1\                    bin\ libexec\superfluid\ compat.json
%USERPROFILE%\.superfluid\versions\0.2.0\
```

The launcher is a small program the release carries (`libexec\superfluid\superfluid-shim.exe`), copied under each command's name. It reads which version is current and runs that version's program of its own name with the same arguments, console and exit status; `Ctrl+C` and `Ctrl+Break` go to the program, and ending the launcher ends it. `self update` and `self use` change the `current` file, so they place nothing on `PATH` unless a release brings a different launcher. There is no `superfluid-<version>` name: `versions\<version>\bin\superfluid.exe` runs a specific copy.

## What an update does

1. Reads the release listing and picks the newest release for this platform. With a baseRT engine here (an installed `basert` runtime, or `BASERT_LIB`), the release must declare the engine's ABI number, which releases carry in an asset name; with llama.cpp or MLX only, the newest release fits. `--version <v>` names one instead.
2. Downloads the tarball and its `.sha256` into a staging directory and checks the digest, then unpacks with the same rules as a runtime install (no member may land outside the tree).
3. Runs the new copy's `--version` and `runtimes --json`: it must start, find its workers, and, when an engine is in use, report the `basert` runtime ready. A copy that fails is removed and the current version is untouched.
4. Makes it current by replacing the `current` link in one step, and remembers the version it replaced.
5. Removes older versions. Kept: current, the one it replaced, any version with a `keep` file inside its directory, and any version a running Superfluid process started from. A version that cannot be removed is said and left for the next update; the update itself has succeeded.

A running server keeps the version it started with; its next start uses the new one. A server started by `superfluid launch` is stopped with `superfluid stop`. One update, install or switch runs at a time: a second waits for the first and then decides on what it left. An installed version is never written to: a release placed again over a working copy is kept as it is, and only a copy that is proved first replaces one that no longer works.

After `self update`, the runtime installs under `$SUPERFLUID_HOME/runtimes` still carry the worker copied in when they were installed (an automatic update updates them, above). A newer daemon that does not speak that worker's protocol says so in `superfluid runtimes`, and `superfluid runtime repair <id>` installs the runtime again with the new worker (`runtime update <id>` does when a newer build is tested, which it installs beside the old one). An install a running process uses, running its worker or with a library of it loaded, is neither replaced nor removed: `runtime repair`, `install` and `remove` refuse it, saying it stays until no server uses it. An install is renamed aside before it is removed, so one that cannot be (on Windows, a file in it is open) is left whole.

A foreground `self update` shows the download as a progress bar on a terminal, after a line naming the release's notes.

## The daily check

Besides the read a launch starts, `superfluid serve` reads the release listing after the server is up, at most once a day, with a five-second limit, and prints one line when a release newer than the running one fits here. A server that stays up looks again every hour, so it learns of a release published later, or one that has been out as long as the wait asks, when the day is up:

```text
superfluid: superfluid 0.2.2 is available (this is 0.2.1): `superfluid self update` installs it · release notes: https://github.com/basecompute/superfluid/releases/tag/v0.2.2 · turn off: superfluid self auto-update off
```

A release is announced, and installed automatically, once it has been out as long as the wait asks: as soon as the daily read sees it, by default ([The wait](#the-wait)). `self update` installs it at once, whatever the wait. The check is skipped with `--offline`, `--no-update`, `SUPERFLUID_NO_UPDATE=1` or `SUPERFLUID_NO_UPDATE_CHECK=1`, and it never delays serving. What it learned is in `$SUPERFLUID_HOME/update-check.json` (written whole and renamed into place) and in `superfluid self list`.

## Other ways Superfluid was installed

`self update` only touches a Superfluid under `versions/`. A copy the install script placed before versions existed (real files in `~/.local/bin`) is kept under `versions/` as the version it is by its first `self update`, so `self use` can go back to it, and the files in `~/.local/bin` become links; its workers in `~/.local/libexec/superfluid` stay while a server still runs from that copy. A Superfluid from Homebrew or npm carries an `installed-by` file naming its package manager, and `self update` leaves the copy to that manager: for Homebrew, a global npm, pipx, uv and `cargo install` it runs the manager's own update (`brew upgrade superfluid`, `npm install --global @basecompute/superfluid@latest`, `pipx upgrade superfluid-cli`, `uv tool upgrade superfluid-cli`, `cargo install superfluid`), asking first; `--yes` runs it without asking and is needed without a terminal. The command is built from the manager's name, with the manager's binary found from the copy's own path (the `brew` of its Cellar, the `npm` of its global folder, told that folder's prefix); the file's own text is only shown. A pinned formula, another user's Homebrew, an npm folder that needs root, a project's npm dependency and pip in an environment (a lock file or the system may own it) are named, not run, and nothing runs while a server runs from the copy, checked again once the question is answered. On Windows every manager is named and none run: Windows lets nothing replace a program that is running, and `self update` would be running from the copy. The command named is the one for that copy: npm's says the folder the copy is in (`--prefix`), since npm may be set to another, and pip's starts with the Python of the copy's environment. A path with a space in it is quoted as PowerShell reads it. `--version` is the manager's to choose. The daily check's line names the same command. A source build is updated the way it was built.

The Superfluid basert installs for `basert serve` is basert's (an `installed-by` file says `basert`, or basert's `.release` stamp for a copy it placed before writing one): `self update` hands over to `basert superfluid install` (the process becomes basert, which refuses while anything runs from the copy), which installs the newest release that serves basert's engine, rather than moving the copy under `~/.superfluid` and checking it against an engine that is not basert's; `--version` is refused, as basert picks the release.

`SUPERFLUID_RELEASES` names another release listing, a URL or a file in GitHub's releases JSON shape, for a mirror (and for tests, which never read the network).
