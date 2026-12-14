# NeurIPS paper checklist

Answers for *Decomposition, Not Specialization: A Pre-Specified, Compute-Matched Test of When LLM Agent
Teams Beat a Single Agent* (CS 6180 final report, Team 46). Section numbers refer to `paper/main.pdf`.

| # | Question | Answer | Where / justification |
|---|---|---|---|
| 1 | Claims match the results? | Yes | Abstract and §1 state the scope (two travel-planning testbeds, four models from two families); every claim points to a table, figure or test in §4. Concurrent work that states related ideas is cited in §1–2. |
| 2 | Limitations discussed? | Yes | §4.9 (scope, measurement, power, post-hoc steps, reproducibility, what we would do differently). |
| 3 | Theory: assumptions and proofs? | NA | No theorems; the paper tests an existing model (Anchan & Sen) empirically. |
| 4 | Experimental results reproducible? | Yes | §3 and Appendix A give designs, budgets, caps, seeds and commands; `make analysis` regenerates every number from the released logs. |
| 5 | Open access to data and code? | Yes | Whole repository (code, configs, tasks, every plan and episode log, grades, analysis). The TravelPlanner database is downloaded by `python -m parity download` (CC BY 4.0). |
| 6 | Experimental settings specified? | Yes | §3, Appendix A, `part1_tripmate/experiments/config.py`, `part2_travelplanner/configs/`. |
| 7 | Statistical significance reported? | Yes | Exact McNemar / sign tests, Holm within pre-declared families, Wilson, BCa and paired-bootstrap CIs (unit: trip or query; clustering by trip), GEE robustness models; §3.3, Tables 5–6, Fig. 4–10. |
| 8 | Compute resources reported? | Yes | Appendix A: dollars per part, runs, retries included; tokens and calls per arm in Table 2 and `results/`. No GPUs. |
| 9 | NeurIPS Code of Ethics followed? | Yes | No human subjects, no personal data; synthetic trip requests. |
| 10 | Broader impacts discussed? | Yes | §5 (misleading plans with invented entities; deterministic checks as mitigation). |
| 11 | Safeguards for high-risk releases? | NA | No model or scraped dataset with misuse risk is released. The prototype has API-key, rate and daily-spend limits. |
| 12 | Licences of existing assets respected? | Yes | Appendix A: TravelPlanner (code MIT, data CC BY 4.0), Llama Community Licence, Anthropic and OpenRouter terms, cached tool data for research only. |
| 13 | New assets documented? | Yes | `README.md`, `part1_tripmate/experiments/tasks*.json`, `results/` (column descriptions in the analysis scripts), pre-specified plan with dated amendments. |
| 14 | Crowdsourcing / human subjects? | NA | None. |
| 15 | IRB approval? | NA | None needed. |
| 16 | LLM usage declared? | Yes | LLMs are the object of study (§3). Appendix A declares the use of Claude as a coding and writing assistant. |
