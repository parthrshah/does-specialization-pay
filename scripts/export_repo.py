"""Assemble the publishable repository from the working directories, then scan it for secrets.

Usage: python scripts/export_repo.py <output_dir>
Standard library only. Follows the part1/part2 symlinks used during development and copies real files.
"""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
COMMON = ["__pycache__", ".pytest_cache", ".ruff_cache", ".env", ".secrets", "*.pyc"]
LATEX_JUNK = ["*.aux", "*.log", "*.fdb_latexmk", "*.fls", "*.out", "*.blg", "*.synctex.gz", "build"]
PART1_SKIP = ["plans_mock", "analysis_mock", "results_mock*.csv", "results_rq5_mock.csv", "results_pilot.csv",
              "results_mock_pilot.csv"]
PART2_SKIP = ["data", "logs", "*.scripted*", "*.checks", "dryrun_*", "smoke_claude*", "greedy_validation*"]
KEY_PATTERNS = re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}|sk-or-v1-[a-f0-9]{20,}|tvly-[A-Za-z0-9]{20,}|"
                          r"AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}")


def ignore(patterns):
    def _ignore(_dir, names):
        return {n for n in names if any(fnmatch.fnmatch(n, p) for p in patterns)}
    return _ignore


def main():
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for item in SRC.iterdir():
        if item.name in ("part1_tripmate", "part2_travelplanner") or item.name.startswith(".git"):
            continue
        if any(fnmatch.fnmatch(item.name, p) for p in COMMON):
            continue
        dest = out / item.name
        if item.is_dir():
            shutil.copytree(item, dest, ignore=ignore(COMMON + LATEX_JUNK))
        else:
            shutil.copy2(item, dest)
    for gi in (".gitignore",):
        if (SRC / gi).exists():
            shutil.copy2(SRC / gi, out / gi)
    shutil.copytree((SRC / "part1_tripmate").resolve(), out / "part1_tripmate", ignore=ignore(COMMON + PART1_SKIP))
    # symlinks=True keeps third_party/travelplanner/database -> ../../data/database as a relative link
    shutil.copytree((SRC / "part2_travelplanner").resolve(), out / "part2_travelplanner", symlinks=True,
                    ignore=ignore(COMMON + PART2_SKIP))
    (out / "part2_travelplanner" / "data").mkdir(exist_ok=True)
    (out / "part2_travelplanner" / "data" / ".gitkeep").touch()
    # keep the raw Claude runs (the paper's data) by dropping the line that ignores them
    gi = out / "part2_travelplanner" / ".gitignore"
    if gi.exists():
        gi.write_text("\n".join(x for x in gi.read_text().splitlines() if x.strip() != "runs/*.jsonl") + "\n")

    # ---- Part 1 results: publish completed runs only (failed API attempts produced no plan)
    import csv
    res = out / "part1_tripmate" / "experiments" / "results"
    ok_ids = set()
    for f in sorted(res.glob("results*.csv")):      # every experiment file, including RQ6b-RQ11
        if "status" not in f.open(encoding="utf-8").readline():
            continue
        with f.open(newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            fields, keep = rd.fieldnames, [r for r in rd if r["status"] == "ok"]
        with f.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(keep)
        ok_ids |= {re.sub(r"[^A-Za-z0-9_.-]+", "_", r["run_id"]) for r in keep}
    for plan in (res / "plans").glob("*.md"):
        if plan.stem not in ok_ids:
            plan.unlink()

    # ---- secret scan: key shapes, the real keys used in this project, and stray .env files
    real = []
    import os
    for sec in {Path.home() / ".secrets", Path("/home/claude/.secrets"), Path(os.environ.get("SECRETS_DIR", "/nonexistent"))}:
        if sec.is_dir():
            for f in sec.glob("*.env"):
                for line in f.read_text().splitlines():
                    val = line.split("=", 1)[1].strip().strip('"').strip("'") if "=" in line else ""
                    if len(val) >= 12:
                        real.append(val)
    bad = []
    for path in out.rglob("*"):
        if path.is_file() and not path.is_symlink():
            if path.name == ".env":
                bad.append(f"{path} (.env file)")
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if KEY_PATTERNS.search(text) or any(k in text for k in real):
                bad.append(str(path))
    if bad:
        print("SECRET OR .env FOUND - not exporting:\n  " + "\n  ".join(bad))
        shutil.rmtree(out)
        sys.exit(1)
    files = [p for p in out.rglob("*") if p.is_file() and not p.is_symlink()]
    size = sum(p.stat().st_size for p in files)
    big = [str(p.relative_to(out)) for p in files if p.stat().st_size > 50e6]
    print(f"exported to {out}: {size / 1e6:.1f} MB, {sum(1 for _ in out.rglob('*'))} entries; "
          f"secret scan clean; files over 50 MB: {big or 'none'}")


if __name__ == "__main__":
    main()
