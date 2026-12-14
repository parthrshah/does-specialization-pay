# Does Specialization Pay? (CS 6180, Team 46). Everything below runs offline on the saved runs.
PY ?= python3

.PHONY: test analysis paper demo serve export
test:            ## all test suites (no API calls)
	cd prototype && $(PY) -m pytest -q
	cd part1_tripmate && $(PY) -m pytest -q tests
	cd part2_travelplanner && $(PY) -m pytest -q

analysis:        ## re-grade saved plans, statistics, routing policy, figures, tables
	cd part1_tripmate && $(PY) experiments/regrade.py
	cd part1_tripmate && $(PY) experiments/regrade.py --csv experiments/results/results_rq5.csv \
	  --out experiments/results/results_rq5_regraded.csv --tasks experiments/tasks_replication.json
	cd part1_tripmate && $(PY) experiments/regrade.py --csv experiments/results/results_rq6.csv \
	  --out experiments/results/results_rq6_regraded.csv --tasks experiments/tasks_long.json
	$(PY) analysis/part1_strict.py
	$(PY) analysis/part1_stats.py > /dev/null
	$(PY) analysis/part1_stats.py --grader strict > /dev/null
	$(PY) analysis/part1_decay.py > /dev/null
	$(PY) analysis/part1_factorial.py > /dev/null
	$(PY) analysis/part1_robustness.py > /dev/null
	$(PY) analysis/part1_grader_validity.py > /dev/null
	$(PY) analysis/part1_judge.py analyze > /dev/null
	$(PY) analysis/router_eval.py > /dev/null
	$(PY) analysis/part2_extract.py > /dev/null
	$(PY) analysis/make_policy.py
	$(PY) analysis/figures.py
	$(PY) analysis/tables.py > /dev/null

paper: analysis  ## build paper/main.pdf
	cd paper && latexmk -pdf -interaction=nonstopmode -quiet main.tex

demo:            ## prototype with a fake LLM (no key, no cost) on http://localhost:8000
	cd prototype && TRIPMATE_MOCK=1 $(PY) -m uvicorn app.main:app --port 8000

serve:           ## prototype with real models (needs prototype/.env)
	cd prototype && $(PY) -m uvicorn app.main:app --host 0.0.0.0 --port 8000
