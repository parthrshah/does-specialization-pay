"""
scripts/make_paper_sources.py
=============================
Write self-contained LaTeX source folders (for Overleaf or a journal submission system), one per paper:

    python scripts/make_paper_sources.py OUT_DIR
        OUT_DIR/course_report/   the 12-page course report (NeurIPS style); main file: main.tex
        OUT_DIR/journal/         the extended manuscript (TMLR style); main file: main.tex

Each folder compiles on its own with `latexmk -pdf main.tex`: files that the repository shares between the
two papers (figures, tables, the bibliography, the generated number macros) are copied in and the relative
paths in the .tex files are rewritten. Run `make paper journal` first so that the generated files exist.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
JOURNAL = PAPER / "journal"


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def used_graphics(tex: str) -> set[str]:
    return set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex))


def course(out: Path):
    out.mkdir(parents=True)
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    copy(PAPER / "main.tex", out / "main.tex")
    copy(PAPER / "neurips_2025.sty", out / "neurips_2025.sty")
    copy(PAPER / "references_short.bib", out / "references_short.bib")
    for name in re.findall(r"\\input\{((?:tables|journal)/[^}]+)\}", tex):     # tables, number macros, shared TikZ diagrams
        name = name if name.endswith(".tex") else f"{name}.tex"
        copy(PAPER / name, out / name)
    for g in used_graphics(tex):
        copy(PAPER / g, out / g)


def journal(out: Path):
    out.mkdir(parents=True)
    for name in ("tmlr.sty", "tmlr.bst", "numbers.tex"):
        copy(JOURNAL / name, out / name)
    copy(PAPER / "references.bib", out / "references.bib")
    main = (JOURNAL / "main.tex").read_text(encoding="utf-8").replace("{figures/}{../figures/}", "{figures/}")
    (out / "main.tex").write_text(main, encoding="utf-8")
    texts = [main]
    for sub in ("sec", "figs", "tables"):
        for f in sorted((JOURNAL / sub).glob("*.tex")):
            t = f.read_text(encoding="utf-8")
            for name in re.findall(r"\\input\{\.\./(tables/[^}]+)\}", t):      # tables shared with the course report
                copy(PAPER / f"{name}.tex", out / f"{name}.tex")
            t = t.replace("\\input{../tables/", "\\input{tables/")
            (out / sub).mkdir(exist_ok=True)
            (out / sub / f.name).write_text(t, encoding="utf-8")
            texts.append(t)
    for g in set().union(*[used_graphics(t) for t in texts]):
        src = JOURNAL / "figures" / g
        if not src.exists():
            src = PAPER / "figures" / g
        copy(src, out / "figures" / g)


def main():
    out = Path(sys.argv[1]).resolve()
    for name, fn in (("course_report", course), ("journal", journal)):
        if (out / name).exists():
            shutil.rmtree(out / name)
        fn(out / name)
        n = sum(1 for p in (out / name).rglob("*") if p.is_file())
        print(f"{name}: {n} files in {out / name}")


if __name__ == "__main__":
    main()
