"""
analysis/part1_judge.py
=======================
Second, independent grader for TripMate plans (grader validation; Agentic Benchmark Checklist
"outcome validity"). Claude Sonnet 5.5 reads the trip request and the plan and judges each requirement
semantically (e.g. "does EVERY day include vegetarian food?") instead of by keyword presence. We then
report agreement with the keyword grader used for all results (lenient) and with its strict variant.

The judge is NOT treated as ground truth (Thakur et al. 2025): we report agreement (raw, Cohen's kappa,
PABAK) and whether the conclusions hold under the judge's verdicts.

Sample: stratified random sample (seed 0) of plans without injected errors from RQ1, RQ1L, RQ4, RQ5 and
RQ6: strata = model x design family x keyword-grader verdict; invalid plans are oversampled.

  python analysis/part1_judge.py sample      # writes results/part1/judge_sample.csv (no API calls)
  python analysis/part1_judge.py judge       # calls the judge for unjudged rows (needs ANTHROPIC_API_KEY)
  python analysis/part1_judge.py analyze     # agreement tables -> results/part1/judge_agreement.csv
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "part1_tripmate"
sys.path.insert(0, str(P1))
from core.plan_checker import DAILY_WORDS, constraint_results  # noqa: E402
from experiments import config  # noqa: E402
from experiments.regrade import load_tool_data  # noqa: E402

OUT = ROOT / "results" / "part1"
RES = P1 / "experiments" / "results"
TASK_FILES = ["tasks.json", "tasks_replication.json", "tasks_long.json"]
CSVS = ["results_regraded.csv", "results_rq5_regraded.csv", "results_rq6_regraded.csv"]
SAMPLE = OUT / "judge_sample.csv"
JUDGED = OUT / "judge_verdicts.jsonl"
JUDGE_MODEL = "claude-sonnet-5-5"
PRICE_IN, PRICE_OUT = 2.00e-6, 10.00e-6          # $ per token (Sonnet 5.5)
N_TOTAL = 200
SEED = 0


def family(cond: str) -> str:
    if cond in ("single_dbd", "pipeline_dbd"):
        return "day_by_day"
    if cond in ("pipeline", "hub"):
        return "team_one_call"
    return "single_one_call"


def load():
    tasks = {}
    for f in TASK_FILES:
        p = P1 / "experiments" / f
        if p.exists():
            tasks.update({t["id"]: t for t in json.loads(p.read_text(encoding="utf-8"))})
    rows = []
    for f in CSVS:
        p = RES / f
        if p.exists():
            rows += [r for r in csv.DictReader(p.open(encoding="utf-8"))
                     if r["status"] == "ok" and r["inject"] in ("0", "")
                     and r["experiment"] in ("rq1", "rq1L", "rq4", "rq5", "rq6")]
    return tasks, rows


def safe(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id)


def make_sample():
    tasks, rows = load()
    strata = defaultdict(list)
    for r in rows:
        strata[(r["model_key"], family(r["condition"]), r["valid_plan"])].append(r)
    rng = random.Random(SEED)
    keys = sorted(strata)
    # invalid plans get twice the weight of valid ones (they are rarer and carry the disagreements)
    weight = {k: (2.0 if k[2] == "0" else 1.0) for k in keys}
    total_w = sum(weight[k] * min(len(strata[k]), 40) for k in keys)
    picked = []
    for k in keys:
        n = max(2, round(N_TOTAL * weight[k] * min(len(strata[k]), 40) / total_w))
        pool = strata[k][:]
        rng.shuffle(pool)
        picked += pool[:min(n, len(pool))]
    rng.shuffle(picked)
    picked = picked[:N_TOTAL]
    OUT.mkdir(parents=True, exist_ok=True)
    with SAMPLE.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "experiment", "model_key", "condition", "family", "task_id", "valid_plan"])
        for r in picked:
            w.writerow([r["run_id"], r["experiment"], r["model_key"], r["condition"], family(r["condition"]),
                        r["task_id"], r["valid_plan"]])
    print(f"sample: {len(picked)} plans -> {SAMPLE}")


SYSTEM = ("You are a strict, careful evaluator of travel plans. You decide whether a written plan satisfies "
          "each requirement of a trip request. Judge only from the plan text; do not assume anything that is "
          "not written. Answer with JSON only.")


def checks_for(task: dict) -> dict:
    """The requirements the judge rates, keyed like the keyword grader's checks (grounding excluded:
    the judge does not see the hotel search data)."""
    c = {
        "days": f"The day-by-day itinerary covers exactly {task['days']} days (Day 1 to Day {task['days']}), "
                f"no more and no fewer.",
        "cities": "Every one of these cities is part of the plan: " + ", ".join(task["cities"]) + ".",
        "budget": f"The plan states a total trip cost and that total is at most ${task['budget_usd']:,.0f}.",
        "hotel": "The plan names at least one specific hotel.",
    }
    for w in task.get("must_mention", []):
        c[f"mention:{w}"] = f"The plan satisfies the part of the request about '{w}'."
        if w in DAILY_WORDS:
            c[f"daily:{w}"] = (f"EVERY day of the itinerary (each of Day 1 to Day {task['days']}) explicitly "
                               f"includes {w} food: a {w} meal, restaurant or food option for that day.")
    return c


def judge_one(client, task: dict, plan: str):
    checks = checks_for(task)
    user = ("Trip request:\n" + task["request"] + "\n\nPlan:\n<<<\n" + plan[:60000] + "\n>>>\n\n"
            "For each requirement below, answer true if the plan satisfies it and false otherwise.\n" +
            "\n".join(f'- "{k}": {v}' for k, v in checks.items()) +
            '\n\nReturn one JSON object with exactly these keys and boolean values, plus a key "notes" '
            "with one short sentence on any requirement you marked false.")
    for attempt in range(6):
        try:
            resp = client.messages.create(model=JUDGE_MODEL, max_tokens=700, system=SYSTEM,
                                          messages=[{"role": "user", "content": user}],
                                          thinking={"type": "between_tools"})
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            m = re.search(r"\{.*\}", text, flags=re.S)
            verdict = json.loads(m.group(0)) if m else {}
            cost = resp.usage.input_tokens * PRICE_IN + resp.usage.output_tokens * PRICE_OUT
            return {k: verdict.get(k) for k in list(checks) + ["notes"]}, cost
        except Exception as e:  # rate limits / overload: back off and retry
            time.sleep(min(60, 4 * 2 ** attempt))
            last = e
    raise RuntimeError(f"judge failed: {last}")


def run_judge(workers: int = 6, max_spend: float = 4.0):
    import anthropic
    client = anthropic.Anthropic()
    tasks, _ = load()
    done = set()
    if JUDGED.exists():
        done = {json.loads(l)["run_id"] for l in JUDGED.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in csv.DictReader(SAMPLE.open(encoding="utf-8")) if r["run_id"] not in done]
    spent = 0.0

    def work(r):
        plan = (RES / "plans" / f"{safe(r['run_id'])}.md").read_text(encoding="utf-8")
        verdict, cost = judge_one(client, tasks[r["task_id"]], plan)
        return r, verdict, cost

    with ThreadPoolExecutor(max_workers=workers) as pool, JUDGED.open("a", encoding="utf-8") as out:
        for r, verdict, cost in pool.map(work, todo):
            spent += cost
            out.write(json.dumps({"run_id": r["run_id"], "verdict": verdict, "cost": round(cost, 6)}) + "\n")
            out.flush()
            if spent > max_spend:
                print(f"spend cap ${max_spend} reached")
                break
    print(f"judged {len(todo)} plans, ${spent:.3f}")


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return po, k, 2 * po - 1


def analyze():
    tasks, rows = load()
    meta = {r["run_id"]: r for r in rows}
    tool = load_tool_data(list(tasks.values()), config.CACHE_FILE)
    judged = [json.loads(l) for l in JUDGED.read_text(encoding="utf-8").splitlines() if l.strip()]
    per_check = defaultdict(lambda: {"judge": [], "lenient": [], "strict": []})
    plans = []
    for j in judged:
        r = meta[j["run_id"]]
        t = tasks[r["task_id"]]
        plan = (RES / "plans" / f"{safe(r['run_id'])}.md").read_text(encoding="utf-8")
        len_res = constraint_results(plan, t, tool[t["id"]])
        str_res = constraint_results(plan, t, tool[t["id"]], strict=True)
        v = j["verdict"]
        keys = [k for k in checks_for(t) if isinstance(v.get(k), bool)]
        if len(keys) < len(checks_for(t)):
            continue                                  # unparseable verdict: excluded and counted below
        for k in keys:
            kind = k.split(":")[0]
            per_check[kind]["judge"].append(int(v[k]))
            per_check[kind]["lenient"].append(int(len_res[k]))
            per_check[kind]["strict"].append(int(str_res[k]))
        plans.append({"run_id": j["run_id"], "model": r["model_key"], "family": family(r["condition"]),
                      "condition": r["condition"], "experiment": r["experiment"],
                      "judge": int(all(v[k] for k in keys)),
                      "lenient": int(all(len_res[k] for k in keys)),
                      "strict": int(all(str_res[k] for k in keys) and str_res.get("days_have_content", True))})
    rows_out = []
    for kind, d in sorted(per_check.items()):
        for g in ("lenient", "strict"):
            po, k, pabak = kappa(d["judge"], d[g])
            rows_out.append({"check": kind, "grader": g, "n": len(d["judge"]), "agreement": round(po, 3),
                             "kappa": round(k, 3), "pabak": round(pabak, 3),
                             "judge_pass": round(sum(d["judge"]) / len(d["judge"]), 3),
                             "grader_pass": round(sum(d[g]) / len(d[g]), 3)})
    for g in ("lenient", "strict"):
        po, k, pabak = kappa([p["judge"] for p in plans], [p[g] for p in plans])
        rows_out.append({"check": "PLAN (all checks)", "grader": g, "n": len(plans), "agreement": round(po, 3),
                         "kappa": round(k, 3), "pabak": round(pabak, 3),
                         "judge_pass": round(sum(p["judge"] for p in plans) / len(plans), 3),
                         "grader_pass": round(sum(p[g] for p in plans) / len(plans), 3)})
    with (OUT / "judge_agreement.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    # stratum weights: the sample oversamples grader-invalid plans, so design-level rates are re-weighted
    # by N_stratum / n_stratum (strata = model x family x reported-grader verdict)
    pop = defaultdict(int)
    for r in rows:
        pop[(r["model_key"], family(r["condition"]), r["valid_plan"])] += 1
    samp = defaultdict(int)
    for p in plans:
        samp[(p["model"], p["family"], str(p["lenient"]))] += 1
    wsum = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for p in plans:
        key = (p["model"], p["family"], str(p["lenient"]))
        w = pop[key] / samp[key]
        acc = wsum[(p["model"], p["family"])]
        acc[0] += w
        acc[1] += w * p["judge"]
        acc[2] += w * p["lenient"]
        acc[3] += w * p["strict"]
    with (OUT / "judge_weighted.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "family", "population", "judge_valid_w", "lenient_valid_w", "strict_valid_w"])
        for k in sorted(wsum):
            a = wsum[k]
            w.writerow([k[0], k[1], round(a[0]), round(a[1] / a[0], 3), round(a[2] / a[0], 3), round(a[3] / a[0], 3)])
    by = defaultdict(lambda: [0, 0, 0, 0])
    for p in plans:
        k = (p["model"], p["family"])
        by[k][0] += 1
        by[k][1] += p["judge"]
        by[k][2] += p["lenient"]
        by[k][3] += p["strict"]
    with (OUT / "judge_by_family.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "family", "n", "judge_pass", "lenient_pass", "strict_pass"])
        for k in sorted(by):
            n, a, b, c = by[k]
            w.writerow([k[0], k[1], n, round(a / n, 3), round(b / n, 3), round(c / n, 3)])
    with (OUT / "judge_plans.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(plans[0]))
        w.writeheader()
        w.writerows(plans)
    for r in rows_out:
        print(r)
    print("parsed verdicts:", len(plans), "of", len(judged), "| judge cost $%.3f" % sum(j["cost"] for j in judged))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    {"sample": make_sample, "judge": run_judge, "analyze": analyze}[cmd]()
