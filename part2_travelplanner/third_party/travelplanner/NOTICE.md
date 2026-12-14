# Vendored: TravelPlanner official evaluator

Source: https://github.com/OSU-NLP-Group/TravelPlanner (MIT License, see `LICENSE`),
commit in `UPSTREAM_COMMIT`. Dataset and database: osunlp/TravelPlanner (CC BY 4.0).

Files copied unchanged:
- `evaluation/commonsense_constraint.py`, `evaluation/hard_constraint.py`
- `tools/{flights,accommodations,restaurants,attractions,googleDistanceMatrix}/apis.py`

Changed:
- `utils/func.py` keeps only the five helpers the evaluator imports (copied verbatim);
  the upstream gradio import and annotation-UI helpers are removed.

The constraint logic is not modified. `parity/evaluation.py` drives these modules
per plan so results can be broken down by experimental condition.
