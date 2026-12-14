from pathlib import Path

from parity import CONDITIONS
from parity.config import ExperimentConfig

ROOT = Path(__file__).resolve().parents[1]


def test_model_kwargs_global_and_per_model():
    cfg = ExperimentConfig(name="t", models=["a:x"], model_kwargs={"reasoning_effort": "low"})
    assert cfg.kwargs_for("a:x") == (0.0, {"reasoning_effort": "low"})
    cfg = ExperimentConfig(
        name="t",
        models=["groq:openai/gpt-oss-120b", "openai:m"],
        model_kwargs={"groq:openai/gpt-oss-120b": {"reasoning_effort": "low"}, "openai:m": {"temperature": None}},
    )
    assert cfg.kwargs_for("groq:openai/gpt-oss-120b") == (0.0, {"reasoning_effort": "low"})
    assert cfg.kwargs_for("openai:m") == (None, {})


def test_shipped_configs_match_the_run_matrix():
    expected = {"pilot": 144, "rq3": 252, "rq3_guardrail": 63, "anytime_check": 432, "variance": 108}
    for name, n_eps in expected.items():
        cfg = ExperimentConfig.from_yaml(ROOT / "configs" / f"{name}.yaml")
        n_tasks = 9 * cfg.per_cell
        assert len(cfg.episodes(list(range(n_tasks)))) == n_eps, name
    main = ExperimentConfig.from_yaml(ROOT / "configs" / "main.yaml")
    assert set(main.conditions) == set(CONDITIONS)
    assert len(main.episodes(list(range(180)))) == 1440
    ids = [e.episode_id for e in main.episodes(list(range(180)))]
    assert len(set(ids)) == len(ids)
