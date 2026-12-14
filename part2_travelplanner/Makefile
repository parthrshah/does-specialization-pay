.PHONY: data test check dryrun
data: ; python -m parity download
test: ; python -m pytest -q
check: ; python -m parity greedy
dryrun: ; python -m parity run configs/pilot.yaml --scripted && python -m parity report runs/pilot.scripted.jsonl --out results/dryrun_pilot
