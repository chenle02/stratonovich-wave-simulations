"""Write docs/COMMITS.md: the commits of the development history that files of this repository cite.

The published repository carries a new, short history, so the commit ids written into results,
manifests and the method note (for example "commit": "<commit-id>") do not resolve in it: they
belong to the private development record. This script runs in a clone of that record. It finds
every cited commit (in text files, inside the compressed streams of the PDFs and in the pictures),
and for each one lists where it is cited and in what role, the entry-point script that ran at that
commit with any rendering dependency, the sha256 of each at that commit and in the released tree,
and whether they and the strwave/ package have changed since. An explicit commit citation that
does not resolve in the history is listed and makes the script exit with status 1.

Usage, in the development repository: python3 scripts/commit_map.py [--release REF]
"""
import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# provenance records (JSON): (file, key prefix) -> (role, entry-point script, dependencies);
# the first matching prefix wins. Citations in prose (Markdown, LaTeX, PDF, HTML, scripts) are
# references to these records and are listed with their context.
JSON_PRODUCERS = {
    "results/m1_checks.json": [("", "simulation run", "scripts/m1_checks.py", [])],
    "results/delta_convergence_1d.json": [("", "simulation run",
                                           "scripts/delta_convergence_1d.py", [])],
    "results/delta_scaling_1d_T2.json": [("", "simulation run",
                                          "scripts/delta_convergence_1d.py", [])],
    "results/delta_scaling_1d_T4.json": [("", "simulation run",
                                          "scripts/delta_convergence_1d.py", [])],
    "results/m3_small_time_1d_sigma0.05.json": [("", "simulation run",
                                                 "scripts/m3_small_time_1d.py", [])],
    "results/m3_small_time_1d_sigma0.025.json": [("", "simulation run",
                                                  "scripts/m3_small_time_1d.py", [])],
    "results/m3_d2_checks.json": [("", "simulation run", "scripts/m3_d2.py", [])],
    "results/covariance_sample_size.json": [("", "simulation run",
                                             "scripts/covariance_sample_size.py", [])],
    "results/cutoff_grid_check_1d.json": [("", "simulation run",
                                           "scripts/cutoff_grid_check_1d.py", [])],
    "results/m4_skorohod_1d_batch_A.json": [("", "Monte Carlo batch run",
                                             "scripts/m4_skorohod_1d.py", [])],
    "results/m4_skorohod_1d_batch_B.json": [("", "Monte Carlo batch run",
                                             "scripts/m4_skorohod_1d.py", [])],
    "results/m4_skorohod_1d_gridcheck.json": [("", "grid-check run",
                                               "scripts/m4_skorohod_1d.py", [])],
    "results/m4_sample_assess_1d.json": [("", "simulation run",
                                          "scripts/m4_sample_assess_1d.py", [])],
    "figures/time_kernels.manifest.json": [("", "formulas evaluated and pictures drawn",
                                            "scripts/time_kernels.py", [])],
    "figures/u1d_book_cutoff.manifest.json": [
        ("movie", "movie rendered from the stored field", "scripts/m2_movie_1d.py", []),
        ("", "simulation and pictures", "scripts/m2_figure_1d.py", [])],
    "figures/u1d_gaussian.manifest.json": [
        ("movie", "movie and still rendered from the stored field", "scripts/m2_movie_1d.py",
         ["scripts/deck_fonts.py"]),
        ("", "simulation and pictures", "scripts/m2_figure_1d.py", ["scripts/deck_fonts.py"])],
    "figures/u1d_gaussian_eps_series.manifest.json": [
        ("", "simulation and pictures", "scripts/m2_eps_series_1d.py",
         ["scripts/deck_fonts.py", "scripts/m2_figure_1d.py"])],
    "figures/u1d_book_eps_series.manifest.json": [
        ("", "simulation and pictures", "scripts/m2_book_series_1d.py",
         ["scripts/deck_fonts.py", "scripts/m2_figure_1d.py", "scripts/m2_eps_series_1d.py"])],
    "figures/u1d_gaussian_eps_series_profile.manifest.json": [
        ("run", "simulation and pictures of the series the movie draws",
         "scripts/m2_eps_series_1d.py", ["scripts/deck_fonts.py", "scripts/m2_figure_1d.py"]),
        ("", "movie and still drawn from the series' stored arrays",
         "scripts/m2_eps_series_movie_1d.py", ["scripts/deck_fonts.py"])],
    "figures/u1d_book_eps_series_profile.manifest.json": [
        ("run", "simulation and pictures of the series the movie draws",
         "scripts/m2_book_series_1d.py",
         ["scripts/deck_fonts.py", "scripts/m2_figure_1d.py", "scripts/m2_eps_series_1d.py"]),
        ("", "movie and still drawn from the series' stored arrays",
         "scripts/m2_eps_series_movie_1d.py", ["scripts/deck_fonts.py"])],
    "figures/u2d_book_cutoff.manifest.json": [
        ("", "simulation and picture", "scripts/m3_d2.py", [])],
    "figures/u2d_gaussian.manifest.json": [
        ("redrawn", "picture redrawn from the stored snapshots", "scripts/m3_d2.py",
         ["scripts/deck_fonts.py"]),
        ("", "simulation and picture", "scripts/m3_d2.py", [])],
    "figures/skorohod_vs_stratonovich_1d.manifest.json": [
        ("batches", "Monte Carlo batch run", "scripts/m4_skorohod_1d.py", []),
        ("gridcheck", "grid-check run", "scripts/m4_skorohod_1d.py", []),
        ("analysis", "design committed here (the plan file; regenerated by "
                     "`scripts/m4_skorohod_1d.py plan`, which runs no simulation)", None, []),
        ("commit_of_this_figure", "report and picture drawn from the stored arrays",
         "scripts/m4_report_1d.py", [])],
}
HEX = re.compile(rb"(?<![0-9a-fA-F])[0-9a-fA-F]{7,40}(?![0-9a-fA-F])")
# explicit citations, found in the raw text by offset (before any id is resolved):
# "commit(s) ... <id>" within one clause, or an id set as code (`<id>`, \texttt{<id>}, <code>)
TEXT_CITE = re.compile(r"(?:(\bcommits?\b)[^.;\n]{0,60}?|`|<code>|\\texttt\{)"
                       r"(?<![0-9a-zA-Z])([0-9a-f]{7,40})(?![0-9a-zA-Z])", re.I)


# an id-shaped token in a list after the word commit: bare or in code, any case, not part of a
# number; a token of digits only counts when it is in code or ends a list item (an integer
# followed by more words, as in "10000000 samples", is a count, not an id)
LIST_ID = re.compile(r"(?<![0-9A-Za-z.])(`?)([0-9a-fA-F]{7,40})(?![0-9A-Za-z.])(`?)")


def explicit_ids(text):
    """(offset, id) of each explicit citation in raw text: every id-shaped token from the word
    commit(s) to the end of its sentence (a list of commits, separated by commas or
    semicolons), and every other code span that is not digits only (a number)."""
    found = {}
    for m in re.finditer(r"\bcommits?\b", text, re.I):
        end = re.search(r"\.(\s|$)|\n\s*\n", text[m.end():])
        stop = m.end() + (end.start() if end else len(text) - m.end())
        for t in LIST_ID.finditer(text, m.end(), stop):
            tok = t.group(2)
            ends_item = re.match(r"['\"]?\s*([,;.)]|$)", text[t.end():t.end() + 3])
            if tok.isdigit() and not (t.group(1) or ends_item):
                continue
            found[t.start(2)] = tok
    for m in TEXT_CITE.finditer(text):
        tok = m.group(2)
        ends_item = re.match(r"['\"`}<]?\s*([,;.)]|$)", text[m.end():m.end() + 3])
        if not tok.isdigit() or (m.group(1) and ends_item):
            found.setdefault(m.start(2), tok)
    yield from sorted(found.items())


def unresolved_reason(h, commits):
    n = sum(c.startswith(h.lower()) for c in commits)
    return None if n == 1 else ("ambiguous" if n else "not in the history")

# the role of a mention in prose, from the words before it in its paragraph (the first match wins):
# (file pattern, pattern of the preceding words, role, entry-point script or None)
MENTION_ROLES = [
    (r"method\.tex|methodology\.html", r"corrections[^.]{0,40}$", "wording corrections after "
     "the review of the method note", None),
    (r"method\.tex|methodology\.html", r"(reviewed at|reviewer of)[^.]{0,30}$",
     "review baseline of the method note", None),
    (r"", r"data design|plan\.json", "design committed here (the plan file; regenerated by "
     "`scripts/m4_skorohod_1d.py plan`, which runs no simulation)", None),
    (r"cutoff_dependence\.md", r"### T = [^\n]*$", "commit of a cutoff-scaling run",
     "scripts/delta_convergence_1d.py"),
    (r"cutoff_dependence\.md", r"Fine grid[^\n]*$", "commit of the matched grid check",
     "scripts/cutoff_grid_check_1d.py"),
    (r"cutoff_dependence\.md", r"Commits recorded in the released manifests:[^\n]*$",
     "commit recorded in a one-dimensional figure manifest", "scripts/m2_figure_1d.py"),
    (r"M4_skorohod_1d\.md", r"- [AB]: commit[^\n]*$", "commit of a Monte Carlo batch run",
     "scripts/m4_skorohod_1d.py"),
    (r"M4_skorohod_1d\.md", r"grid check: commit[^\n]*$", "commit of the grid-check run",
     "scripts/m4_skorohod_1d.py"),
    (r"M3_small_time_1d\.md", r"draws \(seeds[^\n]*$", "commit of a small-time Monte Carlo run",
     "scripts/m3_small_time_1d.py"),
    # "Generated by `scripts/<name>.py ...` at commit": the entry point is the script named
    (r"\.md$", r"Generated by `(scripts/[\w.]+\.py)", "commit of the run this summary reports",
     "named"),
]


def mention_role(path, before):
    if path.endswith(".pdf"):
        return "same citation in the PDF built from `docs/method.tex`", None
    for fpat, cpat, role, entry in MENTION_ROLES:
        m = re.search(cpat, before) if re.search(fpat, path) else None
        if m:
            return role, (m.group(1) if entry == "named" else entry)
    sys.exit(f"no role recorded for a citation in {path}: ...{before[-80:]}")


def git(*args, binary=False):
    out = subprocess.run(["git", "-C", REPO, *args], check=True, capture_output=True).stdout
    return out if binary else out.decode().strip()


def blobs(path, data):
    yield data
    if path.endswith(".pdf"):
        for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
            try:
                yield zlib.decompress(m.group(1))
            except zlib.error:
                pass


def json_items(obj, prefix=""):
    """(dotted key, string value) of every string in a JSON value."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from json_items(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from json_items(v, f"{prefix}[{i}]")
    elif isinstance(obj, str):
        yield prefix, obj


def producer(path, key):
    for prefix, role, entry, deps in JSON_PRODUCERS.get(path, []):
        if key.startswith(prefix):
            return role, entry, deps
    sys.exit(f"no producer recorded for {path}, key {key}")


def context(path, data, start, end):
    """Where one citation in prose stands: its line, and the words of that line around it."""
    if path.endswith(".pdf"):
        return ""
    ls = data.rfind(b"\n", 0, start) + 1
    le = data.find(b"\n", end)
    pre = data[ls:start].decode("utf-8", "replace")             # offsets after decoding
    cid = data[start:end].decode()
    line = data[ls:le if le >= 0 else len(data)].decode("utf-8", "replace")
    a = len(pre)
    head = pre if a <= 110 else pre[:40] + " \u2026 " + pre[a - 65:]
    snippet = head + line[a:a + len(cid) + 1]                   # ends at the id it quotes
    if path.endswith(".html"):
        snippet = re.sub(r"<[^>]*>|<[^>]*$|^[^<]*?>", "", snippet)
    snippet = re.sub(r"\s+", " ", snippet).strip().replace("`", "'")
    n = data.count(b"\n", 0, start) + 1
    return f"line {n}: \u201c{snippet}\u2026\u201d"


def sha256_at(ref, path):
    try:
        return hashlib.sha256(git("show", f"{ref}:{path}", binary=True)).hexdigest()
    except subprocess.CalledProcessError:
        return None


def resolve(h, commits):
    match = [c for c in commits if c.startswith(h.lower())]
    return match[0] if len(match) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="HEAD", help="the commit whose tree is published")
    args = ap.parse_args()
    rel = git("rev-parse", args.release)
    commits = set(git("rev-list", "--all").split())
    records = collections.defaultdict(list)   # commit -> [(file, key, role, entry, deps)]
    mentions = collections.defaultdict(list)  # commit -> [(file, context)]
    unresolved = []
    for path in git("ls-tree", "-r", "--name-only", rel).split("\n"):
        if path == "docs/COMMITS.md":
            continue
        data = git("show", f"{rel}:{path}", binary=True)
        if path.endswith(".json"):
            for key, val in json_items(json.loads(data)):
                for h in HEX.findall(val.encode()):
                    c = resolve(h.decode(), commits)
                    if c:
                        records[c].append((path, key, *producer(path, key)))
                cited_here = {h for _, h in explicit_ids(val)}
                if "commit" in key.lower():
                    cited_here |= {h.decode() for h in HEX.findall(val.encode())}
                for h in sorted(cited_here):
                    why = unresolved_reason(h, commits)
                    if why:
                        unresolved.append((path, f"key {key}, {why}", h))
            continue
        if not path.endswith((".pdf", ".png", ".mp4")):
            text = data.decode("utf-8", "replace")
            for off, h in explicit_ids(text):
                why = unresolved_reason(h, commits)
                if why:
                    line = text.count("\n", 0, off) + 1
                    unresolved.append((path, f"line {line}, {why}", h))
        seen = set()
        for b in blobs(path, data):
            for m in HEX.finditer(b):
                c = resolve(m.group().decode(), commits)
                if not c:
                    continue
                if path.endswith(".pdf") and (c, path) in seen:
                    continue                        # one line for the PDF of the note
                seen.add((c, path))
                before = b[max(0, m.start() - 160):m.start()].decode("utf-8", "replace")
                before = re.split(r"\n\s*\n", before)[-1]      # within its paragraph
                role, entry = mention_role(path, before)
                mentions[c].append((path, role, entry, context(path, b, m.start(), m.end())))

    cited = set(records) | set(mentions)
    rows = sorted(cited, key=lambda c: int(git("log", "-1", "--format=%ct", c)))
    strwave_rel = git("rev-parse", f"{rel}:strwave")
    out = ["# Commits cited in this repository", "",
           "Results, manifests and the method note name commits of the project's **private "
           "development history**: the commits of simulation runs, of pictures and movies drawn "
           "from stored arrays, of a run design, and of reviews of the method note. The published "
           "repository carries a new, short history, so these ids do not resolve here. This page "
           "maps each one to what was done at it and says whether the code that did it is the "
           "same in this release. The ids inside the result files and manifests are left as they "
           "were written.", "",
           f"Generated by `scripts/commit_map.py` from the development history, against the "
           f"released tree (`strwave/` tree {strwave_rel[:12]}). {len(rows)} commits are cited; "
           f"{len(unresolved)} explicit citations do not resolve.", "",
           "For each provenance record (a JSON field), the entry-point script that ran at the "
           "commit is named, with any rendering dependency (the font settings of the pictures, "
           "and the drawing helpers the width-series scripts import). "
           "Hashes are sha256 of the file's bytes at the cited commit and in this release; "
           "\"same\" means byte-identical, otherwise the size of the change and the number of "
           "later commits that touched the file are given. Mentions in prose are references to "
           "these records and are quoted.", ""]
    for c in rows:
        date = git("log", "-1", "--format=%cs", c)
        out += [f"## `{c[:8]}` ({date})", ""]
        scripts = {}
        if records[c]:
            out.append("Provenance records:")
            for f, key, role, entry, deps in sorted(records[c]):
                ran = f"; entry point `{entry}`" if entry else ""
                if entry and deps:
                    ran += ", rendering dependency " + ", ".join(f"`{d}`" for d in deps)
                out.append(f"- `{f}`, key `{key}`: {role}{ran}")
                if entry:
                    scripts[entry] = "entry point"
                for d in deps:
                    scripts.setdefault(d, "rendering dependency")
            out.append("")
        if mentions[c]:
            out.append("Mentioned in:")
            for f, role, entry, ctx in mentions[c]:
                ran = f"; entry point `{entry}`" if entry else ""
                if entry:
                    scripts.setdefault(entry, "entry point")
                out.append(f"- `{f}`: {role}{ran}" + (f": {ctx}" if ctx else ""))
            out.append("")
        if scripts:
            out += ["| script | kind | sha256 at this commit | sha256 in this release | status |",
                    "|---|---|---|---|---|"]
            for sc in sorted(scripts):
                old, new = sha256_at(c, sc), sha256_at(rel, sc)
                if old is None:
                    state = "not present at this commit"
                elif old == new:
                    state = "same"
                else:
                    stat = git("diff", "--shortstat", c, rel, "--", sc) or "changed"
                    n = len(git("rev-list", f"{c}..{rel}", "--", sc).split())
                    state = f"changed: {stat.strip()}, in {n} later commit(s)"
                out.append(f"| `{sc}` | {scripts[sc]} | `{old or '-'}` | `{new or '-'}` | "
                           f"{state} |")
            sw = git("rev-parse", f"{c}:strwave")
            out += ["", "`strwave/` package: " + ("same as in this release." if sw == strwave_rel
                    else "changed since (tree "
                    f"{sw[:12]} then, {strwave_rel[:12]} now; "
                    f"{git('diff', '--shortstat', c, rel, '--', 'strwave').strip()})."), ""]
        else:
            roles = sorted({r for f, r, _, _ in mentions[c] if not f.endswith(".pdf")})
            out += ["This commit is cited for: "
                    + "; ".join(roles) + ".", ""]
    if unresolved:
        out += ["## Citations that do not resolve", ""]
        out += [f"- `{f}` ({k}): `{h}`" for f, k, h in unresolved]
    path = os.path.join(REPO, "docs", "COMMITS.md")
    open(path, "w").write("\n".join(out).rstrip() + "\n")
    print(f"docs/COMMITS.md: {len(rows)} cited commits, {len(unresolved)} unresolved")
    if unresolved:
        sys.exit(1)


if __name__ == "__main__":
    main()
