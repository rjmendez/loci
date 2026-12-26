#!/usr/bin/env python3
"""Qdrant backup: snapshot each collection, copy the snapshot off the Qdrant volume, verify the copy.

Why not just scripts/qdrant_snapshot.py: that keeps snapshots server-side, on the same volume as the
data (inside a WSL disk), so it does not survive losing that disk. This job also downloads
each snapshot to DEST, checks size and sha256, and keeps a few generations there.

Scope: collections up to --max-points (default 150000). The multi-million-point collections (tens of GB
each) are skipped and named in the log and health file; they are not covered by this backup. Collections in
REQUIRED are backed up whatever their size, and a run fails if one of them is not in Qdrant.

DEST is on C: (QDRANT_BACKUP_DEST overrides it). The Qdrant data lives in a WSL disk on D:, and D: has had
less than MIN_FREE_GB free; earlier copies stay in D:\\backups\\Loci-Shared\\qdrant-snapshots, which this job
no longer writes to or prunes.

    python qdrant_backup.py                      # back up
    python qdrant_backup.py --dry-run
    python qdrant_backup.py --keep-existing      # back up and prune nothing that existed before the run
    python qdrant_backup.py --restore-test NAME  # restore NAME's newest copy into a throwaway collection, compare, delete it

Config: ~/.loci/backends.toml [qdrant] url / api_key (never printed). State: qdrant_backup_health.json,
qdrant_backup.log in ~/.loci. Exit 1 if any collection failed, the disk guard tripped, or the run crashed.
Scheduled Task: run pythonw.exe on this file directly. `conhost.exe --headless cmd.exe /c ...` exits 0
whatever the script returns, so the task showed success on failed nights.
"""
import argparse, datetime as dt, hashlib, json, os, shutil, sys, tomllib

HOME = os.path.expanduser("~")
LOCI = os.path.join(HOME, ".loci")
DEST = os.environ.get("QDRANT_BACKUP_DEST", r"C:\backups\Loci-Shared\qdrant-snapshots")
HEALTH = os.path.join(LOCI, "qdrant_backup_health.json")
LOG = os.path.join(LOCI, "qdrant_backup.log")
KEEP_LOCAL, KEEP_SERVER, MIN_FREE_GB = 3, 1, 25
REQUIRED = ("hermes_memory",)


def say(msg):
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def cfg():
    with open(os.path.join(LOCI, "backends.toml"), "rb") as fh:
        q = tomllib.load(fh)["qdrant"]
    return q["url"].rstrip("/"), ({"api-key": q["api_key"]} if q.get("api_key") else {})


def api(method, path, **kw):
    import requests
    url, hdr = cfg()
    kw.setdefault("timeout", 60)
    r = requests.request(method, url + path, headers=hdr, **kw)
    r.raise_for_status()
    return r


def collections():
    out = []
    for c in api("GET", "/collections").json()["result"]["collections"]:
        n = api("GET", f"/collections/{c['name']}").json()["result"].get("points_count") or 0
        out.append((c["name"], n))
    return sorted(out)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def drop_server_snapshot(name, sname):
    """Best-effort delete of a snapshot THIS run created on the Qdrant host; never masks the error that got us here."""
    try:
        api("DELETE", f"/collections/{name}/snapshots/{sname}", timeout=120)
        say(f"  {name}: removed the unused server snapshot {sname}")
    except Exception as exc:
        say(f"  {name}: could not remove server snapshot {sname}: {type(exc).__name__}")


def prune(name, folder, keep_local):
    """The verified local copy is the backup. Retain the newest KEEP_SERVER on the server, keep_local here."""
    server = sorted(api("GET", f"/collections/{name}/snapshots").json()["result"], key=lambda s: s.get("creation_time", ""))
    for old in server[: max(0, len(server) - KEEP_SERVER)]:
        api("DELETE", f"/collections/{name}/snapshots/{old['name']}", timeout=120)
    local = sorted(f for f in os.listdir(folder) if f.endswith(".snapshot"))
    for old in local[: max(0, len(local) - keep_local)]:
        os.remove(os.path.join(folder, old))
        for ext in (".sha256", ".meta.json"):
            try:
                os.remove(os.path.join(folder, old + ext))
            except OSError:
                pass


def backup_one(name, keep_local, dry, keep_existing=False):
    snaps = sorted(api("GET", f"/collections/{name}/snapshots").json()["result"], key=lambda s: s.get("creation_time", ""))
    if dry:
        say(f"  [dry-run] would snapshot {name} ({len(snaps)} on server), download and prune")
        return 0
    def count():
        return api("GET", f"/collections/{name}").json()["result"].get("points_count") or 0
    before = count()
    snap = api("POST", f"/collections/{name}/snapshots", timeout=900).json()["result"]
    after = count()
    sname, size = snap["name"], snap.get("size") or 0
    want = (snap.get("checksum") or "").lower()
    try:
        folder = os.path.join(DEST, name)
        os.makedirs(folder, exist_ok=True)
        free = shutil.disk_usage(DEST).free
        if free < size * 1.2 + MIN_FREE_GB * 2**30:
            raise RuntimeError(f"disk guard: {free / 2**30:.1f} GB free at {DEST}, snapshot is {size / 2**20:.0f} MB")
        final = os.path.join(folder, sname)
        part = final + ".part"
        with api("GET", f"/collections/{name}/snapshots/{sname}", stream=True, timeout=900) as r, open(part, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        got = os.path.getsize(part)
        if size and got != size:
            os.remove(part)
            raise RuntimeError(f"size mismatch: server {size}, downloaded {got}")
        digest = sha256(part)
        if want and digest != want:
            os.remove(part)
            raise RuntimeError(f"sha256 mismatch: server {want[:12]}, downloaded {digest[:12]}")
        os.replace(part, final)
        with open(final + ".sha256", "w") as fh:
            fh.write(f"{digest}  {sname}\n")
        with open(final + ".meta.json.part", "w", encoding="utf-8") as fh:
            json.dump({"points_before": before, "points_after": after,
                       "server_size": size, "server_checksum": want}, fh)
        os.replace(final + ".meta.json.part", final + ".meta.json")
    except BaseException:
        # the snapshot was created on the Qdrant host before the guard/download/verify; a failure here used to leave it there
        # (one per collection per failed night: 65 snapshots, 7.3 GiB inside the WSL disk by 2026-10-19)
        drop_server_snapshot(name, sname)
        raise
    if keep_existing:
        drop_server_snapshot(name, sname)  # only the one this run made; older ones stay, here and on the server
    else:
        prune(name, folder, keep_local)
    say(f"  {name}: {sname} {got / 2**20:.1f} MB sha256 {digest[:12]}")
    return got


def restore_test(name):
    folder = os.path.join(DEST, name)
    files = sorted(f for f in os.listdir(folder) if f.endswith(".snapshot"))
    if not files:
        say(f"restore-test: no local snapshot for {name}")
        return 1
    path = os.path.join(folder, files[-1])
    want = open(path + ".sha256").read().split()[0]
    if sha256(path) != want:
        say("restore-test: sha256 mismatch on the stored copy")
        return 1
    tmp = f"zz_restore_test_{name}"[:60]
    try:
        meta = json.load(open(path + ".meta.json"))
        lo, hi = sorted((meta["points_before"], meta["points_after"]))
    except (OSError, ValueError, KeyError):
        lo = hi = dict(collections()).get(name)
    try:
        with open(path, "rb") as fh:
            api("POST", f"/collections/{tmp}/snapshots/upload", params={"priority": "snapshot", "wait": "true"},
                files={"snapshot": (os.path.basename(path), fh)}, timeout=1800)
        n = api("GET", f"/collections/{tmp}").json()["result"].get("points_count")
        ok = lo <= n <= hi
        say(f"restore-test {name}: restored {n} points, {lo}..{hi} when the snapshot was taken: {'OK' if ok else 'MISMATCH'}")
        return 0 if ok else 1
    finally:
        try:
            api("DELETE", f"/collections/{tmp}", timeout=120)
            say(f"restore-test: throwaway collection {tmp} deleted")
        except Exception as exc:
            say(f"restore-test: could not delete {tmp}: {exc}")


def write_health(ok, backed_up, total, skipped, errors):
    try:
        free = round(shutil.disk_usage(DEST).free / 2**30, 1)
    except OSError:
        free = None
    health = {"ok": ok, "ts": dt.datetime.now().isoformat(timespec="seconds"), "backed_up": backed_up,
              "bytes": total, "skipped_large": skipped, "errors": errors, "dest": DEST, "free_gb": free}
    with open(HEALTH, "w") as fh:
        json.dump(health, fh, indent=1)
    return health


def run(a):
    os.makedirs(DEST, exist_ok=True)
    cols = collections()
    only = {x.strip() for x in a.only.split(",")} if a.only else None
    chosen = [(n, p) for n, p in cols
              if (p <= a.max_points or n in REQUIRED) and (only is None or n in only)]
    skipped = [{"name": n, "points": p} for n, p in cols if p > a.max_points and n not in REQUIRED]
    say(f"qdrant_backup: {len(chosen)} collections to back up, {len(skipped)} skipped as too large "
        f"(> {a.max_points} points): {[s['name'] for s in skipped]}")
    total, done, errors = 0, 0, []
    wanted = set(REQUIRED) if only is None else only
    for name in sorted(wanted - {n for n, _ in chosen}):
        errors.append({"name": name, "error": "not backed up: missing from Qdrant or over --max-points"})
        say(f"  ERROR {name}: {errors[-1]['error']}")
    for name, pts in chosen:
        try:
            total += backup_one(name, a.keep, a.dry_run, a.keep_existing)
            done += 1
        except Exception as exc:
            errors.append({"name": name, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
            say(f"  ERROR {name}: {errors[-1]['error']}")
    if not a.dry_run:
        write_health(not errors, done, total, skipped, errors)
    say(f"qdrant_backup: {'OK' if not errors else 'FAILED'} {done}/{done + len(errors)} backed up, "
        f"{total / 2**20:.0f} MB, {shutil.disk_usage(DEST).free / 2**30:.1f} GB free")
    return 1 if errors else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-points", type=int, default=150000)
    ap.add_argument("--keep", type=int, default=KEEP_LOCAL)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-existing", action="store_true",
                    help="delete no snapshot that existed before this run, local or server")
    ap.add_argument("--restore-test")
    ap.add_argument("--only", help="comma-separated collection names (default: all in scope)")
    a = ap.parse_args()
    try:
        return restore_test(a.restore_test) if a.restore_test else run(a)
    except Exception as exc:
        # under pythonw there is no stderr: without this a crash leaves no trace and a stale "ok": true health file
        error = f"{type(exc).__name__}: {str(exc)[:160]}"
        say(f"qdrant_backup: FAILED {error}")
        if not (a.dry_run or a.restore_test):
            write_health(False, 0, 0, [], [{"name": "*", "error": error}])
        return 1


if __name__ == "__main__":
    sys.exit(main())
