"""Build the static web pages in docs/. Publish only the committed docs/ folder (for example as
the GitHub Pages source) or a staging copy of its public files: the LaTeX build files that sit
beside them in a working checkout are git-ignored and may record local paths.

- docs/methodology.html is generated from docs/method.tex with pandoc, so the web page and the
  PDF are one text. Equation numbers are taken from docs/method.aux (run latexmk first), so the
  web page numbers its equations as the PDF does.
- docs/index.html is written by hand.
- Every picture or movie either page uses is copied from figures/ into docs/assets/ unchanged,
  and the script stops if a page names a PNG or MP4 asset that has no source in figures/
  (docs/assets/style.css is written by hand and not checked).

Usage: (cd docs && latexmk -pdf method.tex) && python3 scripts/build_site.py
"""
import filecmp
from html import escape as html_escape
import os
import re
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs")
ASSETS = os.path.join(DOCS, "assets")
TEMPLATE = os.path.join(REPO, "scripts", "site", "method_template.html")


FIGURE_ALT = {
    "Fig:time-kernels": "Two curves of the smoothed time covariance divided by the unsmoothed one, "
                        "against time lag over width: the book's cutoff stays below one; the "
                        "Gaussian rises above one, peaks, and declines toward one.",
    "Fig:with-noise": "Two heat maps in x and t: the smoothed noise, and the solution it drives, "
                      "with cone-shaped features.",
    "Fig:eps-series": "Five heat maps of one solution at decreasing Gaussian smoothing widths.",
    "Fig:book-series": "Five heat maps of one solution under the book's regularisation at "
                       "decreasing time cutoffs.",
    "Fig:u2d": "Three square heat maps of one solution in the plane at times 1, 2 and 3.",
    "Fig:skorohod": "Log-scale curves of the second-moment excess against time for the ordinary "
                    "and the Wick product, with dashed order-two approximations.",
}


def bib_entries():
    """{key: {field: value}} of docs/references.bib (flat fields, one per line)."""
    text = open(os.path.join(DOCS, "references.bib")).read()
    out = {}
    for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", text, re.S):
        fields = dict(re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", m.group(2), re.M))
        out[m.group(1)] = fields
    if not out:
        sys.exit("no entries in docs/references.bib")
    return out


def label_numbers(prefix):
    """{label: number} for the labels of one kind (E: equations, Fig: figures) in method.aux."""
    aux = open(os.path.join(DOCS, "method.aux")).read()
    nums = dict(re.findall(r"\\newlabel\{(" + prefix + r"[^}]*)\}\{\{(\d+)\}", aux))
    if not nums:
        sys.exit(f"no {prefix} labels in docs/method.aux: compile docs/method.tex first")
    return nums


def build_methodology():
    html = subprocess.run(
        ["pandoc", "method.tex", "--from", "latex", "--to", "html5", "--mathjax", "--citeproc",
         "--bibliography", "references.bib", "--number-sections", "--toc", "--toc-depth", "1",
         "--wrap", "none", "--metadata", "link-citations=true",
         "--metadata", "reference-section-title=References", "--template", TEMPLATE],
        cwd=DOCS, check=True, capture_output=True, text=True).stdout
    nums = label_numbers("E:")

    # each labelled display: anchor it and tag it with the PDF's number
    def tag(m):
        lab = m.group(1)
        if lab not in nums:
            sys.exit(f"equation {lab} has no number in docs/method.aux")
        return f'<span id="{lab}" class="eq-anchor"></span>{m.group(0)}'.replace(
            f"\\label{{{lab}}}", f"\\tag{{{nums[lab]}}}")
    html, n_disp = re.subn(r'<span class="math display">\\\[\\label\{(E:[^}]*)\}', tag, html)
    if n_disp != len(nums):
        sys.exit(f"{n_disp} labelled displays on the page, {len(nums)} equation labels in the aux")

    # references to equations: the PDF's number in parentheses
    def eqref(m):
        lab = m.group(1)
        return f'<a href="#{lab}" class="eqref">({nums[lab]})</a>'
    html = re.sub(r'<a href="#(E:[^"]*)"\s+data-reference-type="eqref"\s+'
                  r'data-reference="[^"]*">\[[^\]]*\]</a>', eqref, html)
    if "[E:" in html:
        sys.exit("an equation reference was not resolved")

    # the note's run-in \paragraph headings carry no number in the PDF; drop pandoc's "1.0.0.1"
    html = re.sub(r'<span class="header-section-number">\d+(?:\.\d+){3}</span>\s*', "", html)
    # figure captions carry the PDF's figure numbers
    fig = label_numbers("Fig:")
    for lab, n in fig.items():
        pat = re.compile(r'(<figure id="' + re.escape(lab) + r'">.*?<figcaption>)', re.S)
        html, k = pat.subn(lambda m: m.group(1) + f"<strong>Figure {n}.</strong> ", html)
        if k != 1:
            sys.exit(f"figure {lab} not found once on the page")

    # the default citation style drops the month, the note and the eprint of each book entry:
    # add them back from docs/references.bib, so that the page follows the bibliography
    for key, fields in bib_entries().items():
        entry = re.search(r'<div id="ref-' + re.escape(key) + r'"[^>]*>\n(.*?)\n</div>', html, re.S)
        if not entry or ". <a href=" not in entry.group(1):
            sys.exit(f"the bibliography entry {key} has an unexpected form")
        extra = " ".join(x for x in (
            f"{fields['month']} {fields['year']}." if "month" in fields else "",
            f"{fields['note']}." if "note" in fields else "",
            f"arXiv:{fields['eprint']}." if "eprint" in fields else "") if x)
        if extra:
            html = html.replace(entry.group(1),
                                entry.group(1).replace(". <a href=", f". {extra} <a href=", 1))

    # alternative text for each figure: a short plain description, kept beside the labels
    for lab, text in FIGURE_ALT.items():
        pat = re.compile(r'(<figure id="' + re.escape(lab) + r'">\s*<img )')
        html, k = pat.subn(lambda m: m.group(1) + f'alt="{html_escape(text)}" ', html)
        if k != 1:
            sys.exit(f"no image for {lab}")
    if set(FIGURE_ALT) != set(fig):
        sys.exit("FIGURE_ALT does not cover exactly the figures of the note")

    html = html.replace('src="../figures/', 'src="assets/')
    open(os.path.join(DOCS, "methodology.html"), "w").write(html)


def copy_assets():
    os.makedirs(ASSETS, exist_ok=True)
    used = set()
    for page in ("index.html", "methodology.html"):
        text = open(os.path.join(DOCS, page)).read()
        used |= set(re.findall(r'assets/([A-Za-z0-9_.-]+\.(?:png|mp4))', text))
    for name in sorted(used):
        src = os.path.join(REPO, "figures", name)
        if not os.path.isfile(src):
            sys.exit(f"docs/assets/{name} is used but figures/{name} does not exist")
        dst = os.path.join(ASSETS, name)
        shutil.copyfile(src, dst)
        if not filecmp.cmp(src, dst, shallow=False):
            sys.exit(f"copy of {name} differs from its source")
    stale = [f for f in os.listdir(ASSETS)
             if f.endswith((".png", ".mp4")) and f not in used]
    for f in stale:
        os.remove(os.path.join(ASSETS, f))
    print(f"{len(used)} assets copied unchanged from figures/; {len(stale)} unused removed")


if __name__ == "__main__":
    build_methodology()
    copy_assets()
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    print("docs/methodology.html and docs/assets/ written")
