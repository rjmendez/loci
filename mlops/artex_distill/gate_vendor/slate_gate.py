#!/usr/bin/env python3
"""
slate_gate.py -- Phase-2 zero-LLM slate-gate for the ARTEX->Loci rework pipeline.
Owner: artex coordinator [5b396a]. Spec: ARTEX_LOCI_REWORK_SPEC_v1.md (sections 4b/4c).

PURPOSE: before Cairn submits a goal slate to ARTEX, pre-close every goal whose exact
question about an unchanged, quote-verified span was already answered -- so ARTEX never
re-derives it. Everything else passes through as a live goal.

SAFETY INVARIANT (spec 4c): a goal is pre-closed ONLY when ALL hold:
  (1) a coverage finding has pre_close_eligible == true,
  (2) the finding's anchor == the goal's anchor (file:symbol),
  (3) normalize(goal.question) == normalize(finding.claim)  -- the SAME question re-asked,
  (4) the recorded acceptance ID matches the current explicit criterion,
  (5) EVERY stored span still hashes identically against the live staged tree.
Any doubt -> live goal (re-derive). A false skip corrupts coverage; rework only costs tokens.

ZERO-LLM: pure stdlib. No embeddings, no model calls. Exact hashing + string match only.

INPUTS:
  --slate     path to a slate file in SLATE_TEMPLATE_v1 format
              (G<n> | question | Path: file:symbol | Acceptance: ...)
  --coverage  path to a JSONL export of investigation bma360-firmware-coverage
              (Cairn produces this from the live store; one finding per line, shape below)
  --repo      path to the staged repo root (git-archive of the pinned commit)
OUTPUT (stdout JSON): {covered:[{gid,question,finding_id}], live:[{gid,question,anchor}], stats:{...}}

COVERAGE RECORD CONTRACT (each JSONL line; Cairn's ingest MUST emit these keys):
  {"finding_id": "...", "anchor": "file:symbol", "claim": "<goal question>",
   "acceptance_id": "v1:<sha256 of the trimmed UTF-8 criterion>",
   "pre_close_eligible": true, "span_shas": [["path","Lstart-Lend","sha256hex"], ...],
   "commit": "65e11051...", "repo": "bma360dx-firmware"}
  span_shas MUST be computed with normalize_span() below; ingest and gate share it to avoid drift.
  A binary-image span uses the sentinel range "image": ["path","image",sha256(raw bytes)],
  verified with normalize_image() (for immutable artifacts answered by disassembly, not source lines).
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

# --- the ONE normalization, shared by ingest and gate (spec 4b: LF, trailing-ws stripped) ---
def normalize_span(repo_root: Path, rel_path: str, line_range: str) -> str | None:
    """Return sha256 of the cited lines, or None if unreadable / range invalid.
    line_range is '<start>-<end>' or a single '<n>' (1-based, inclusive)."""
    f = repo_root / rel_path
    try:
        raw = f.read_bytes()
    except OSError:
        return None
    text = raw.decode("utf-8", "replace")
    lines = text.split("\n")  # LF split; a trailing '\n' yields a final '' we never index
    m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", str(line_range))
    if not m:
        return None
    start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else start
    if start < 1 or end < start or end > len(lines):
        return None
    chunk = [lines[i].rstrip() for i in range(start - 1, end)]  # strip trailing ws per line
    return hashlib.sha256("\n".join(chunk).encode("utf-8")).hexdigest()


def normalize_image(repo_root: Path, rel_path: str) -> str | None:
    """Return sha256 of a binary image's RAW bytes (no LF split, no rstrip), or None.
    For an immutable binary artifact (e.g. a SHARC .ldr/.bin image) whose answer is
    disassembly-at-address, not source lines: if the image bytes are byte-identical the
    disassembly facts still hold. A span of the form [path, "image", sha256] is verified
    with this instead of normalize_span (text). Spec 4b: fw-e keyed on immutable image sha."""
    f = repo_root / rel_path
    try:
        return hashlib.sha256(f.read_bytes()).hexdigest()
    except OSError:
        return None


def verify_span(repo_root: Path, s) -> bool:
    """Dispatch: a span whose range is the sentinel 'image' hashes raw bytes; any other
    range is text lines. s is [path, range, expected_sha256]."""
    if len(s) < 3:
        return False
    got = normalize_image(repo_root, s[0]) if s[1] == "image" else normalize_span(repo_root, s[0], s[1])
    return got == s[2]


def normalize_claim(s: str) -> str:
    """Claim-equivalence key: lowercase, collapse whitespace, drop surrounding punctuation.
    Conservative on purpose -- a reworded question must NOT match (it re-derives)."""
    return re.sub(r"\s+", " ", s.strip().lower()).strip(" .?!:;")


CK_RE = re.compile(r"^\s*\[ck:([0-9a-fA-F]{6,})\]\s*(.*)$")

def acceptance_id(text):
    """Versioned identity. Preserve case, punctuation and internal whitespace."""
    if not isinstance(text, str) or len(text.splitlines()) != 1 or "\n" in text or "\r" in text:
        return None
    text = text.strip()
    if text.casefold() in {"", "-", "n/a", "none", "unknown", "tbd"} or " | Acceptance:" in text:
        return None
    return "v1:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_slate(path: Path):
    """Yield {gid, question, anchor, claim_key} per goal line.

    Format: 'G<n> | <question> | Path: <file:symbol> | Acceptance: <...>'
    Parsing splits on the ' | Path:' and ' | Acceptance:' MARKERS, not a naive '|'
    split, so a literal pipe inside the question (e.g. a firmware '| 1' bitwise OR) is
    preserved -- that was the G700 bug. An optional leading '[ck:<hex>]' on the question
    carries a stable claim_key that survives the planner rewording the prose."""
    goals = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\s*[A-Za-z]{1,4}\d+\s*\|", line):
            continue
        gid = line.split("|", 1)[0].strip()
        # next_slate reserves N<n> for held rewrite requests, never submitted goals.
        if re.fullmatch(r"[Nn]\d+", gid):
            continue
        if " | Path:" not in line:
            goals.append({"gid": gid, "question": line.split("|", 1)[-1].strip(),
                          "anchor": "", "claim_key": None, "malformed": True})
            continue
        before_path, after_path = line.split(" | Path:", 1)
        question = before_path.split("|", 1)[1].strip()  # everything after the gid pipe
        anchor, _, criterion = after_path.partition(" | Acceptance:")
        anchor = anchor.strip().rstrip(" .")
        ck = None
        m = CK_RE.match(question)
        if m:
            ck, question = m.group(1).lower(), m.group(2).strip()
        goals.append({"gid": gid, "question": question, "anchor": anchor,
                      "claim_key": ck, "acceptance_id": acceptance_id(criterion), "malformed": not bool(anchor)})
    return goals


def load_coverage(path: Path):
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return recs


def gate(slate_path, coverage_path, repo_root):
    goals = parse_slate(Path(slate_path))
    coverage = load_coverage(Path(coverage_path))
    repo_root = Path(repo_root)

    # Index eligible findings under two keys so a goal can match either a stable
    # claim_key (survives planner rewording) or the normalized prose (legacy).
    idx = {}
    for r in coverage:
        if not isinstance(r.get("finding_id"), str) or not r["finding_id"].strip():
            continue
        if r.get("pre_close_eligible") is not True:
            continue
        anchor = r.get("anchor", "")
        if not anchor:
            continue
        ck = (r.get("claim_key") or "").lower()
        if ck:
            idx.setdefault((anchor, "ck:" + ck), []).append(r)
        claim = normalize_claim(r.get("claim", ""))
        if claim:
            idx.setdefault((anchor, "q:" + claim), []).append(r)

    covered, live = [], []
    for g in goals:
        if g.get("malformed") or not g["anchor"]:
            live.append({"gid": g["gid"], "question": g["question"],
                         "anchor": g["anchor"], "reason": "no_anchor"})
            continue
        # Prefer the stable claim_key match; fall back to normalized prose.
        if g.get("claim_key"):
            key = (g["anchor"], "ck:" + g["claim_key"])
        else:
            key = (g["anchor"], "q:" + normalize_claim(g["question"]))
        cands = idx.get(key, [])
        compatible = [r for r in cands if g["acceptance_id"] and
                      r.get("acceptance_id") == g["acceptance_id"]]
        hit = None
        for r in compatible:
            spans = r.get("span_shas") or []
            if not spans:
                continue  # eligible record must carry spans; empty -> cannot verify -> skip
            if all(verify_span(repo_root, s) for s in spans):
                hit = r
                break  # every span unchanged -> the finding is current
        if hit:
            covered.append({"gid": g["gid"], "question": g["question"],
                            "finding_id": hit.get("finding_id"), "anchor": g["anchor"]})
        else:
            reason = ("no_eligible_match" if not cands else
                      "acceptance_missing_or_changed" if not compatible else "span_changed_or_unverifiable")
            live.append({"gid": g["gid"], "question": g["question"],
                         "anchor": g["anchor"], "reason": reason})

    return {"covered": covered, "live": live,
            "stats": {"goals": len(goals), "pre_closed": len(covered), "live": len(live),
                      "eligible_findings": sum(len(v) for v in idx.values())}}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--slate", required=True)
    ap.add_argument("--coverage", required=True)
    ap.add_argument("--repo", required=True)
    a = ap.parse_args(argv)
    print(json.dumps(gate(a.slate, a.coverage, a.repo), indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
