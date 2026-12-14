"""
core/context.py
===============
RunContext holds everything ONE run needs that is not part of the travel
state itself: the LLM client (with its token tracker), the experiment task,
and the switches for error injection and verification.

It is passed to every LangGraph node through
    config["configurable"]["ctx"]
which is LangGraph's standard way of giving nodes runtime objects.
(LangGraph's Postgres checkpointer only stores simple values from
`configurable`, so passing this object is safe for the web app too.)
"""
from dataclasses import dataclass, field

from core.llm_client import LLMClient


@dataclass
class RunContext:
    llm: LLMClient
    task: dict | None = None        # experiment task from tasks.json (None in the web app)
    verify: bool = False            # True -> run the 4 verification checkpoints
    inject: str | None = None       # "hotel" or "weather" -> inject one fake fact (RQ3)
    max_rounds: int = 0             # supervisor hub only: how many review rounds are allowed
    fail_closed: bool = False       # True -> a checkpoint that cannot parse an output withholds it

    # Filled in during the run (read by the experiment runner afterwards)
    verification_log: list = field(default_factory=list)   # one entry per checkpoint
    injected: bool = False                                  # has the fake fact been inserted yet?
    routing_log: list = field(default_factory=list)         # supervisor decisions (hub only)


"""Read the RunContext from a LangGraph node's config."""
def get_ctx(config) -> RunContext:
    return config["configurable"]["ctx"]
