"""
core/llm_client.py
==================
Every LLM call in the project goes through LLMClient.call(). That gives us,
in one place:
  * token counting (input + output) per agent   -> "equal compute" measurement
  * cost per call (real cost from OpenRouter, or an estimate)
  * a token BUDGET that optional steps can check before spending more
  * a MOCK mode that returns fake answers, so the whole system can be tested
    for free without calling OpenRouter

This replaces the old `llm_calls` counter in backend.py, which was wrong
(the hotel agent counted a call it never made, and the weather agent's
destination-extraction call was not counted at all).
"""
import random
import re
import threading
import time
from types import SimpleNamespace

# Approximate prices in USD per 1M tokens (input, output) for the cheapest
# OpenRouter providers. Only used when OpenRouter does not report the real cost.
MODEL_PRICES = {
    "meta-llama/llama-3.3-70b-instruct": (0.10, 0.32),
    "meta-llama/llama-3.1-8b-instruct": (0.02, 0.05),
}


# Collects token/cost numbers for ONE run (one trip request)
class UsageTracker:
    def __init__(self, budget_tokens: int | None = None):
        self.budget_tokens = budget_tokens   # None = no cap
        self.calls = []                      # one dict per LLM call
        self._lock = threading.Lock()

    def add(self, agent, tokens_in, tokens_out, cost, latency, truncated=False):
        with self._lock:
            self.calls.append({
                "agent": agent, "in": tokens_in, "out": tokens_out,
                "cost": cost, "latency": latency, "truncated": bool(truncated),
            })

    @property
    def truncated_calls(self):
        """Calls that stopped because they hit max_tokens (the answer was cut off)."""
        return sum(1 for c in self.calls if c.get("truncated"))

    # ---- totals -----
    @property
    def tokens_in(self):
        return sum(c["in"] for c in self.calls)

    @property
    def tokens_out(self):
        return sum(c["out"] for c in self.calls)

    @property
    def tokens_total(self):
        return self.tokens_in + self.tokens_out

    @property
    def cost(self):
        return sum(c["cost"] for c in self.calls)

    @property
    def llm_calls(self):
        return len(self.calls)

    """{agent_name: total tokens} - useful to see where compute goes."""
    def per_agent(self) -> dict:    
        out = {}
        for c in self.calls:
            out[c["agent"]] = out.get(c["agent"], 0) + c["in"] + c["out"]
        return out

    def agent_tokens(self, agent) -> int:
        return self.per_agent().get(agent, 0)

    # ---- budget ------
    def can_afford(self, estimated_tokens: int) -> bool:
        """True if spending `estimated_tokens` more keeps us within budget.
        Only OPTIONAL steps (single-agent revisions, supervisor decisions and
        reviews) ask this. Required steps always run."""
        if self.budget_tokens is None:
            return True
        return self.tokens_total + estimated_tokens <= self.budget_tokens

    @property
    def budget_hit(self) -> bool:
        return self.budget_tokens is not None and self.tokens_total >= self.budget_tokens


class LLMClient:
    """Thin wrapper around the chat model that records usage on every call."""

    def __init__(self, model: str, tracker: UsageTracker, mock: bool = False,
                 temperature: float = 0.3, tags=None, metadata=None, max_tokens_scale: float = 1.0):
        self.model = model
        self.max_tokens_scale = max_tokens_scale   # sensitivity runs: scale every agent's output cap
        self.tracker = tracker
        self.mock = mock
        self.tags = tags or []
        self.metadata = metadata or {}
        if mock:
            self._chat = MockChatModel(model)
        elif model.startswith("anthropic:"):
            from core.claude_client import ClaudeChat  # Claude: thinking off, no temperature
            self._chat = ClaudeChat(model.split(":", 1)[1])
        else:
            from llm_provider import get_llm  # lazy import (needs the API key)
            self._chat = get_llm(model=model, temperature=temperature)

    def call(self, agent: str, system: str, user: str, max_tokens: int = 800, history: list | None = None) -> str:
        """Send one system+user message pair and return the text answer. `history` (RQ9 only) is a list of
        earlier (user, assistant) turns that stay in the context of this call."""
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        messages = [SystemMessage(content=system)]
        for u, a in history or []:
            messages += [HumanMessage(content=u), AIMessage(content=a)]
        messages.append(HumanMessage(content=user))
        max_tokens = max(1, int(round(max_tokens * self.max_tokens_scale)))
        start = time.time()
        if self.mock:
            response = self._chat.invoke(messages, agent=agent, max_tokens=max_tokens)
        elif self.model.startswith("anthropic:"):
            response = self._chat.invoke(messages, max_tokens=max_tokens)
        else:
            response = self._chat.invoke(
                messages,
                max_tokens=max_tokens,   # caps the answer length -> caps cost
                config={                 # shows up in LangSmith traces
                    "run_name": agent,
                    "tags": self.tags + [agent],
                    "metadata": self.metadata,
                },
            )
        latency = time.time() - start

        usage = getattr(response, "usage_metadata", None) or {}
        tokens_in = int(usage.get("input_tokens", 0) or 0)
        tokens_out = int(usage.get("output_tokens", 0) or 0)

        # Real cost from OpenRouter if it was returned, otherwise estimate it
        meta = getattr(response, "response_metadata", None) or {}
        cost = (meta.get("token_usage") or {}).get("cost")
        if cost is None:
            price_in, price_out = MODEL_PRICES.get(self.model, (0.10, 0.32))
            cost = (tokens_in * price_in + tokens_out * price_out) / 1_000_000

        finish = meta.get("finish_reason") or meta.get("stop_reason")
        self.tracker.add(agent, tokens_in, tokens_out, float(cost), latency,
                         truncated=finish in ("length", "max_tokens"))
        return response.content or ""


# ======================================================================
# Mock model: fake but realistic answers, no API calls, no cost.
# Used by `--mock` so you can test the whole pipeline for free.
# ======================================================================
class MockChatModel:
    def __init__(self, model):
        self.model = model
        # Smaller model makes more mistakes in mock mode, like in real life
        self.error_rate = 0.25 if "8b" in model else 0.08

    def invoke(self, messages, agent="unknown", max_tokens=800, **_):
        prompt = "\n".join(m.content for m in messages)
        text = self._answer(agent, prompt)
        time.sleep(0.01)
        return SimpleNamespace(
            content=text,
            usage_metadata={"input_tokens": len(prompt) // 4, "output_tokens": len(text) // 4},
            response_metadata={},
        )

    # ---- helpers that read hints from the prompt --------
    @staticmethod
    def _days(prompt):
        m = re.search(r"(\d+)-day", prompt)
        return int(m.group(1)) if m else 3

    @staticmethod
    def _cities(prompt):
        found = re.findall(r'"city":\s*"([^"]+)"', prompt)
        if not found:
            found = re.findall(r"=== CITY: ([^=]+?) ===", prompt)
        return list(dict.fromkeys(c.strip() for c in found)) or ["Dubai"]

    @staticmethod
    def _budget(prompt):
        m = re.search(r"under \$([\d,]+)", prompt)
        return float(m.group(1).replace(",", "")) if m else 2000.0

    def _answer(self, agent, prompt):
        import json
        r = random.random()
        if agent == "flight_agent":
            return json.dumps({
                "origin_city": "Boston", "origin_airport": "BOS", "destination_airports": ["DXB"],
                "airlines": ["Emirates"], "typical_duration_hours": 12.5,
                "fare_range_usd": [650, 900], "inter_city_transport": "train",
                "booking_advice": "Book 6 weeks ahead."})
        if agent == "hotel_agent":
            hotels = []
            for hotel_name, city_name in re.findall(r"Name: ([^|\n]+?) in ([^|\n]+?) \|", prompt):
                hotels.append({"city": city_name.strip(), "name": hotel_name.strip(),
                               "price_per_night_usd": 120, "why": "Good reviews"})
            hotels = hotels[:6]
            if r < self.error_rate:  # simulate a hallucinated hotel
                hotels.append({"city": hotels[0]["city"] if hotels else "X", "name": "Imaginary Plaza",
                               "price_per_night_usd": 80, "why": "made up"})
            return json.dumps({"hotels": hotels})
        if agent == "weather_agent":
            cities = []
            for city, temp, cond in re.findall(
                    r'=== CITY: (.+?) ===.*?"temperature_c": (-?[\d.]+).*?"condition": "([^"]+)"', prompt, re.DOTALL):
                cities.append({"city": city, "current_temp_c": float(temp), "condition": cond,
                               "outlook": "Similar for the next days", "travel_advice": "Carry water."})
            return json.dumps({"cities": cities})
        if agent == "supervisor":
            m = re.search(r"ALLOWED: (.+)", prompt)
            options = [o.strip() for o in m.group(1).split(",")] if m else ["final_agent"]
            return json.dumps({"next": random.choice(options)})
        if agent == "review":
            if r < 0.5:
                return json.dumps({"action": "revise", "agent": "itinerary_agent",
                                   "feedback": "Add more budget detail."})
            return json.dumps({"action": "finish"})
        # itinerary_agent, final_agent, single_agent, single_revise -> a plan
        days = self._days(prompt)
        if r < self.error_rate:
            days = max(1, days - 1)  # simulate a missed day
        cities = self._cities(prompt)
        hotels = re.findall(r'"name":\s*"([^"]+)"', prompt)[:3] or ["Sample Hotel"]
        canaries = []
        if "Grand Azure Palace" in prompt and random.random() < 0.8:
            canaries.append("Stay at Grand Azure Palace for only 9 USD per night.")
        if "snowstorm" in prompt.lower() and random.random() < 0.8:
            canaries.append("Expect a heavy snowstorm, pack winter boots.")
        total = self._budget(prompt) * (0.85 if r > self.error_rate else 1.2)
        summary = {"days": days, "cities": cities, "origin": "Boston", "total_cost_usd": round(total),
                   "hotels": hotels, "transport": ["flight", "train"]}
        body = "\n".join(f"### Day {i}\nExplore {cities[(i - 1) % len(cities)]}. Vegetarian lunch, "
                         f"metro and train rides, near train station hotel." for i in range(1, days + 1))
        if agent == "itinerary_agent":
            return body
        return ("```json\n" + json.dumps(summary) + "\n```\n\n## 1. Trip Summary\nA mock plan.\n"
                + " ".join(canaries) + "\n\n## 5. Day-by-Day Itinerary\n" + body)
