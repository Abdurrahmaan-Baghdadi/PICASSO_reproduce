"""Stage 0 (docs/brats_path_plan.md): download the BraTS-Path release from Synapse and unpack it.

Run it on a TACC login node or a gg job, not on a laptop. Before the first run:
  1. Get access on synapse.org. Current release: BraTS 2026 Task 5 (Synapse:syn74274097; the data
     page says access is for registered participants). The 2025 release (Synapse:syn64153130, data
     folder syn64377310) is to move to TCIA after the challenge.
  2. Create a personal access token (synapse.org > Account Settings > Personal Access Tokens,
     scope "view" and "download") and store it on TACC only:
        nano ~/.synapseConfig      # two lines: [authentication] / authtoken = <token>
        chmod 600 ~/.synapseConfig
     (an editor keeps the token out of shell history), or export SYNAPSE_AUTH_TOKEN in the shell.
     Never put it in the repository or tacc.env.
  3. pip install synapseclient (in the picasso env).

    python scripts/brats_download.py --entity syn74274097 --list            # what is there, sizes
    python scripts/brats_download.py --entity <Task 5 folder id> --out $WORK/brats_path/raw [--unzip]
The 2026 training data are WebDataset .tar shards: keep them as plain .tar (stages 1-2 read patches
by byte offset inside them, nothing is unpacked). --unzip only touches .zip files.

--list prints every file below the entity (folders are walked) with its Synapse id and size, and
writes listing.csv. A download keeps the Synapse folder layout under --out, skips files already
present with the right MD5, and records each file's MD5 in download_manifest.csv. --unzip unpacks
every downloaded .zip next to it (into a folder of the same name), once.
"""
import argparse, csv, fnmatch, hashlib, os, pathlib, sys, time, zipfile

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--entity", required=True, help="Synapse id of a folder, project or file (e.g. syn74274097)")
p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("brats_raw"))
p.add_argument("--list", action="store_true", help="only list the files and their sizes")
p.add_argument("--include", action="append", default=[], help="glob on the file path, e.g. '*Path*' (repeat)")
p.add_argument("--exclude", action="append", default=[], help="glob on the file path to skip (repeat)")
p.add_argument("--unzip", action="store_true")
a = p.parse_args()

try:
    import synapseclient, synapseutils
except ImportError:
    sys.exit("synapseclient is not installed: pip install synapseclient")


def md5(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def keep(rel: str) -> bool:
    if a.include and not any(fnmatch.fnmatch(rel, g) for g in a.include):
        return False
    return not any(fnmatch.fnmatch(rel, g) for g in a.exclude)


syn = synapseclient.Synapse(skip_checks=True)
token = os.environ.get("SYNAPSE_AUTH_TOKEN")
syn.login(authToken=token, silent=True) if token else syn.login(silent=True)   # else ~/.synapseConfig

root = syn.get(a.entity, downloadFile=False)
files = []   # (relative path, synapse id)
if isinstance(root, synapseclient.File):
    files.append((root.name, root.id))
else:
    for (dirpath, _), _, filenames in synapseutils.walk(syn, a.entity):
        rel_dir = os.path.relpath(dirpath, root.name) if dirpath != root.name else ""
        for name, sid in filenames:
            files.append((os.path.join(rel_dir, name) if rel_dir else name, sid))
files = [(rel, sid) for rel, sid in files if keep(rel)]

rows = []
for rel, sid in files:
    ent = syn.get(sid, downloadFile=False)
    fh = getattr(ent, "_file_handle", None) or {}
    rows.append({"path": rel, "synapse_id": sid, "bytes": fh.get("contentSize"), "md5": fh.get("contentMd5")})
total = sum(r["bytes"] or 0 for r in rows)
for r in rows:
    print(f"{r['synapse_id']:>12}  {(r['bytes'] or 0) / 1e9:8.2f} GB  {r['path']}")
print(f"{len(rows)} files, {total / 1e9:.1f} GB")

a.out.mkdir(parents=True, exist_ok=True)
with open(a.out / "listing.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["path", "synapse_id", "bytes", "md5"])
    w.writeheader()
    w.writerows(rows)
if a.list:
    sys.exit(0)

log = []
for k, r in enumerate(rows, 1):
    dest = a.out / r["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and r["md5"] and md5(dest) == r["md5"]:
        print(f"[{k}/{len(rows)}] have {r['path']}")
    else:
        t0 = time.time()
        ent = syn.get(r["synapse_id"], downloadLocation=str(dest.parent), ifcollision="overwrite.local")
        got = pathlib.Path(ent.path)
        if got != dest:
            got.rename(dest)
        print(f"[{k}/{len(rows)}] got {r['path']} ({(r['bytes'] or 0) / 1e9:.2f} GB, {time.time() - t0:.0f} s)", flush=True)
    digest = md5(dest)
    if r["md5"] and digest != r["md5"]:
        sys.exit(f"MD5 mismatch for {dest}: {digest} != {r['md5']}")
    log.append({**r, "local_md5": digest})
    if a.unzip and dest.suffix == ".zip":
        target = dest.with_suffix("")
        if (target / ".unzipped").exists():
            continue
        with zipfile.ZipFile(dest) as z:
            for m in z.namelist():                       # refuse paths that leave the target folder
                if m.startswith("/") or ".." in pathlib.PurePosixPath(m).parts:
                    sys.exit(f"unsafe path {m!r} in {dest}")
            z.extractall(target)
        (target / ".unzipped").write_text("ok\n")
        print(f"    unzipped -> {target}")

with open(a.out / "download_manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["path", "synapse_id", "bytes", "md5", "local_md5"])
    w.writeheader()
    w.writerows(log)
print(f"done: {len(log)} files in {a.out}")
