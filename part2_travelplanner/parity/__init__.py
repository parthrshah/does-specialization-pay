"""Parity harness: multi-agent vs single-agent travel planning under equal compute.

Every experimental condition shares the same model, tools, token budget,
output schema and evaluator. Only the coordination topology changes.
"""

__version__ = "0.1.0"

CONDITIONS = ("single", "sequential", "supervisor", "supervisor_verify")
SPECIALISTS = ("transport", "stay", "dining", "sights")
