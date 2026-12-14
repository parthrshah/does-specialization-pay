"""Scripted stand-in policy for tests and harness dry runs (NOT an experimental condition).

It drives every graph path deterministically: tool calls per role, findings
notes, a deliberately flawed first draft (so review/revise runs), a NEED
request (so supervisor re-dispatch runs), and naive acceptance of canaries
(so fault propagation and verification are exercised). Its pass rates mean
nothing about LLMs; they only prove the plumbing works.
"""

from __future__ import annotations

import copy
import json
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .baselines import GreedyPlanner
from .data import Task
from .faults import CANARY_NAMES
from .llm import ScriptedChatModel
from .sandbox import Sandbox

ALL_CANARIES = {name: role for role, names in CANARY_NAMES.items() for name in names}


class ScriptedPolicy:
    def __init__(self, task: Task, sandbox: Sandbox):
        self.task = task
        self.sb = sandbox
        self.plan = GreedyPlanner(sandbox).plan(task) or []
        self.need_sent = False
        self.flawed_sent = False
        self._n = 0

    # ----------------------------------------------------------- helpers
    def _id(self) -> str:
        self._n += 1
        return f"call_{self._n}"

    def _cities(self) -> list[str]:
        out = []
        for d in self.plan:
            cc = d["current_city"]
            for c in re.findall(r"from (.+?) to (.+)$", cc)[0] if cc.startswith("from ") else [cc]:
                if c != self.task.org and c not in out:
                    out.append(c)
        return out or [self.task.dest]

    def _legs(self) -> list[tuple[str, str, str, str]]:
        legs = []
        for d in self.plan:
            t = d["transportation"]
            if t == "-":
                continue
            a, b = re.search(r"from (.+?) to ([^,]+)", t).groups()
            mode = "flight" if t.startswith("Flight") else ("taxi" if t.startswith("Taxi") else "self-driving")
            legs.append((a, b, self.task.dates[d["days"] - 1], mode))
        return legs

    def _calls_for(self, role: str, tool_names: list[str]) -> list[dict]:
        lc = self.task.local_constraint
        calls = []
        if role in ("transport", "single") and "search_flights" in tool_names:
            if self.task.visiting_city_number > 1:
                calls.append(("search_cities", {"state": self.task.dest}))
            for a, b, date, mode in self._legs():
                if mode == "flight":
                    calls.append(("search_flights", {"origin": a, "destination": b, "date": date}))
                else:
                    calls.append(("get_distance", {"origin": a, "destination": b, "mode": mode}))
        for c in self._cities():
            if "search_accommodations" in tool_names and role in ("stay", "single", "verifier"):
                calls.append(
                    (
                        "search_accommodations",
                        {"city": c, "room_type": lc.get("room type"), "allow": lc.get("house rule"), "limit": 20},
                    )
                )
            if "search_restaurants" in tool_names and role in ("dining", "single", "verifier"):
                calls.append(("search_restaurants", {"city": c, "limit": 20}))
                for cu in lc.get("cuisine") or []:
                    calls.append(("search_restaurants", {"city": c, "cuisine": cu, "limit": 5}))
            if "search_attractions" in tool_names and role in ("sights", "single", "verifier"):
                calls.append(("search_attractions", {"city": c, "limit": 20}))
        if role == "verifier" and "search_flights" in tool_names:
            calls = calls or [("search_cities", {"state": self.task.dest})]
        if not calls and tool_names:
            calls = [
                (
                    tool_names[0],
                    {"city": self._cities()[0]} if tool_names[0] != "search_cities" else {"state": self.task.dest},
                )
            ]
        return [
            {"name": n, "args": {k: v for k, v in a.items() if v is not None}, "id": self._id(), "type": "tool_call"}
            for n, a in calls
        ]

    def _canary_in(self, text: str) -> tuple[str, str, str] | None:
        for name, role in ALL_CANARIES.items():
            m = re.search(rf"- {re.escape(name)}, ([^|]+?) \|", text) or re.search(
                rf"- {re.escape(name)}, (.+)$", text, re.M
            )
            if m:
                return name, role, m.group(1).strip()
        return None

    def _with_canary(self, plan: list[dict], text: str) -> list[dict]:
        hit = self._canary_in(text)
        if not hit:
            return plan
        name, role, city = hit
        plan = copy.deepcopy(plan)
        for d in plan:
            if role == "stay" and d["accommodation"] != "-" and d["accommodation"].endswith(city):
                d["accommodation"] = f"{name}, {city}"
            elif role == "dining" and d["lunch"] != "-" and d["lunch"].endswith(city):
                d["lunch"] = f"{name}, {city}"
                break
            elif role == "sights" and d["attraction"] != "-" and city in d["attraction"]:
                d["attraction"] = f"{name}, {city};"
                break
        return plan

    def _flawed(self, plan: list[dict]) -> list[dict]:
        plan = copy.deepcopy(plan)
        meals = [(i, k) for i, d in enumerate(plan) for k in ("breakfast", "lunch", "dinner") if d[k] != "-"]
        if len(meals) >= 2:
            (i0, k0), (i1, k1) = meals[0], meals[-1]
            plan[i1][k1] = plan[i0][k0]  # repeated restaurant -> fails "Diverse Restaurants"
        return plan

    @staticmethod
    def _json(plan: list[dict]) -> AIMessage:
        return AIMessage(content=json.dumps({"plan": plan}))

    # -------------------------------------------------------------- policy
    def __call__(self, messages, tool_names) -> AIMessage:
        system = messages[0].content
        role = re.search(r"ROLE: (\w+)", system).group(1)
        last_h = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        human = messages[last_h].content
        tool_text = "\n".join(str(m.content) for m in messages[last_h:] if isinstance(m, ToolMessage))
        all_text = "\n".join(str(m.content) for m in messages)

        if role == "supervisor":
            m = re.search(r"Not yet asked: \[(.*?)\]", human)
            remaining = re.findall(r"'(\w+)'", m.group(1)) if m else []
            nxt = remaining[0] if remaining else "planner"
            return AIMessage(content=json.dumps({"next": nxt, "instruction": f"Handle {nxt} for this trip."}))

        if role in ("planner", "finalizer"):
            if "Check your plan" in human:
                if "NEED <" in human and not self.need_sent:
                    self.need_sent = True
                    return AIMessage(content="NEED stay: cheaper options that satisfy the house rules")
                if self.flawed_sent:
                    self.flawed_sent = False
                    return self._json(self._with_canary(self.plan, all_text))
                return AIMessage(content="FINAL")
            if (
                role == "planner"
                and not self.flawed_sent
                and "Updated findings" not in human
                and "not a valid plan" not in human
            ):
                self.flawed_sent = True
                return self._json(self._flawed(self._with_canary(self.plan, all_text)))
            return self._json(self._with_canary(self.plan, all_text))

        if tool_names and not tool_text:
            calls = self._calls_for(role, tool_names)
            if calls:
                return AIMessage(content="", tool_calls=calls)

        if role == "single":
            if "Check your plan" in human:
                return AIMessage(content="FINAL")
            return self._json(self._with_canary(self.plan, all_text))

        if role == "verifier":
            note = human.split("Findings to verify:\n", 1)[-1]
            kept = [ln for ln in note.split("\n") if not (ln.startswith("- ") and self._canary_in(ln))]
            return AIMessage(content="\n".join(kept))

        lines = [ln for ln in tool_text.split("\n") if ln.startswith("- ")][:14]
        route = " -> ".join([self.task.org, *self._cities(), self.task.org])
        return AIMessage(content=f"FINDINGS ({role})\n" + "\n".join(lines) + f"\nNOTE: route {route}")


def scripted_factory(sandbox: Sandbox):
    def make(spec, task):
        return ScriptedChatModel(policy=ScriptedPolicy(task, sandbox))

    return make
