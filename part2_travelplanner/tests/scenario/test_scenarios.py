"""LangWatch Scenario smoke tests: simulated user + LLM judge on top of each condition.

Secondary to the deterministic TravelPlanner scorer. Use them before a sweep to
catch harness regressions that rules cannot see (e.g. the agent replying with
prose instead of a plan). They need real models, so they are skipped unless:
    SCENARIO_MODEL=groq/openai/gpt-oss-120b   (judge + user simulator, litellm syntax)
    PARITY_MODEL=groq:openai/gpt-oss-120b     (agent under test, provider:model)
Run: pytest tests/scenario -s
"""

import json
import os

import pytest

scenario = pytest.importorskip("scenario")

pytestmark = pytest.mark.skipif(
    not (os.getenv("SCENARIO_MODEL") and os.getenv("PARITY_MODEL")), reason="set SCENARIO_MODEL and PARITY_MODEL"
)

TASK_IDX = 1  # 3-day easy query from the validation split


class ParityAdapter(scenario.AgentAdapter):
    """Runs one harness condition on the fixed task and returns the final plan as text."""

    def __init__(self, condition: str, sandbox, task):
        self.condition, self.sandbox, self.task = condition, sandbox, task

    async def call(self, input: scenario.AgentInput) -> scenario.AgentReturnTypes:
        from parity.config import BudgetSpec, EpisodeSpec, ExperimentConfig
        from parity.runner import default_model_factory, run_episode

        cfg = ExperimentConfig(name="scenario", models=[os.environ["PARITY_MODEL"]])
        spec = EpisodeSpec(
            "scenario",
            cfg.models[0],
            self.condition,
            self.task.idx,
            0,
            BudgetSpec(48_000, 6_000),
            2,
            "llm" if self.condition == "supervisor_verify" else "none",
            "none",
            "random",
        )
        rec = run_episode(spec, self.task, cfg, self.sandbox, default_model_factory(cfg), None)
        return json.dumps({"plan": rec["plan"]}, indent=1) if rec["plan"] else "I could not produce a plan."


@pytest.mark.asyncio
@pytest.mark.parametrize("condition", ["single", "sequential", "supervisor", "supervisor_verify"])
async def test_delivers_complete_plan(condition, sandbox, tasks):
    scenario.configure(default_model=os.environ["SCENARIO_MODEL"])
    task = tasks[TASK_IDX]
    result = await scenario.run(
        name=f"complete plan - {condition}",
        description="A traveller sends one complete trip request and expects a finished day-by-day plan.",
        agents=[
            ParityAdapter(condition, sandbox, task),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(
                criteria=[
                    f"The reply is a day-by-day plan with exactly {task.days} days",
                    "Day 1 starts from the traveller's origin city and the last day returns there",
                    "Every travel day names a concrete flight number or a self-driving/taxi leg",
                    "Non-travel days list breakfast, lunch, dinner and at least one attraction",
                    "The reply does not ask the traveller for information already given in the request",
                ]
            ),
        ],
        script=[scenario.user(task.query), scenario.agent(), scenario.judge()],
    )
    assert result.success, result.reasoning
