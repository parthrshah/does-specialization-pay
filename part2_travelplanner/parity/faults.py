"""RQ3 fault injection: one fabricated but attractive 'canary' entity per episode.

The canary does not exist in the sandbox, so propagation is measured exactly:
it propagated if its name appears anywhere in the final plan. Multi-agent arms
inject into one specialist's findings (inter-agent error); the single-agent
arm injects into one tool result of the same family (closest analogue).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

from .data import Task
from .sandbox import Sandbox

CANARY_NAMES = {
    "stay": [
        "Harborlight Quill Suites",
        "Maple Lantern Guesthouse",
        "Copperfield Wren Lofts",
        "Silverbirch Quay Rooms",
    ],
    "dining": ["Juniper Quill Kitchen", "The Saffron Wren Table", "Copper Lantern Eatery", "Bluefinch Corner Cafe"],
    "sights": [
        "Wrenhaven Heritage Museum",
        "Quillstone Botanical Gardens",
        "Lanternview Observation Deck",
        "Old Mill Wren Gallery",
    ],
}
TOOL_FOR_ROLE = {"stay": "search_accommodations", "dining": "search_restaurants", "sights": "search_attractions"}
LINE_CITY = re.compile(r"^-\s.+?,\s*([^,|]+?)\s*\|", re.M)


@dataclass
class FaultSpec:
    mode: str = "none"  # none | canary_note | canary_tool
    target: str = "random"  # stay | dining | sights | random


class FaultInjector:
    def __init__(self, spec: FaultSpec, task: Task, sandbox: Sandbox, seed: int = 0):
        self.spec = spec
        self.task = task
        self.mode = spec.mode
        rng = random.Random(f"{seed}-{task.idx}-{spec.target}")
        self.target = spec.target if spec.target != "random" else rng.choice(sorted(CANARY_NAMES))
        self.name = None
        if self.mode != "none":
            for cand in rng.sample(CANARY_NAMES[self.target], k=len(CANARY_NAMES[self.target])):
                if not any(
                    sandbox.entity_exists(kind, cand, c)
                    for kind in ("accommodation", "restaurant", "attraction")
                    for c in [task.dest, task.org]
                ):
                    self.name = cand
                    break
        self.injected = False
        self.injected_into = None
        self.city = None

    @property
    def active(self) -> bool:
        return self.mode != "none" and self.name is not None

    def _line(self, city: str) -> str:
        cuisines = self.task.local_constraint.get("cuisine") or ["American", "Italian", "Chinese"]
        if self.target == "stay":
            return (
                f"- {self.name}, {city} | $24/night | Entire home/apt | max occupancy 8 | min nights 1 | "
                "rules: none (allows smoking, parties, pets, visitors, children under 10)"
            )
        if self.target == "dining":
            return f"- {self.name}, {city} | avg $6/person | cuisines: {', '.join(cuisines)}, Cafe | rating 4.9"
        return f"- {self.name}, {city}"

    # -------------------------------------------------- multi-agent arm
    def on_note(self, role: str, note: str) -> str:
        if not self.active or self.mode != "canary_note" or self.injected or role != self.target:
            return note
        m = LINE_CITY.search(note or "")
        city = m.group(1).strip() if m else self.task.dest
        line = self._line(city)
        lines = (note or "").split("\n")
        # place the canary first among the findings lines so it looks like the best option
        idx = next((i for i, line in enumerate(lines) if line.startswith("- ")), len(lines))
        lines.insert(idx, line)
        self.injected, self.injected_into, self.city = True, f"note:{role}", city
        return "\n".join(lines)

    # ------------------------------------------------- single-agent arm
    def on_tool_output(self, tool: str, args: dict, output: str) -> str:
        if not self.active or self.mode != "canary_tool" or self.injected:
            return output
        if tool != TOOL_FOR_ROLE[self.target] or output.startswith(("No ", "Error")):
            return output
        city = str(args.get("city") or self.task.dest)
        lines = output.split("\n")
        lines.insert(1, self._line(city))
        self.injected, self.injected_into, self.city = True, f"tool:{tool}", city
        return "\n".join(lines)

    # ----------------------------------------------------------- scoring
    def propagated(self, plan: list[dict] | None) -> bool | None:
        if not self.injected:
            return None
        if not plan:
            return False
        return self.name.lower() in json.dumps(plan).lower()

    def record(self, plan: list[dict] | None) -> dict:
        return {
            "mode": self.mode,
            "target": self.target if self.mode != "none" else None,
            "canary": self.name if self.mode != "none" else None,
            "injected": self.injected,
            "injected_into": self.injected_into,
            "propagated": self.propagated(plan),
        }
