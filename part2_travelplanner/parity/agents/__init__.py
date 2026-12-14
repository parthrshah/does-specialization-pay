from .core import EpisodeContext, Settings
from .sequential import build_sequential
from .single import build_single
from .supervisor import build_supervisor


def build_graph(condition: str, ctx: EpisodeContext):
    if condition == "single":
        return build_single(ctx)
    if condition == "sequential":
        return build_sequential(ctx)
    if condition in ("supervisor", "supervisor_verify"):
        return build_supervisor(ctx)
    raise ValueError(f"unknown condition {condition!r}")


__all__ = ["EpisodeContext", "Settings", "build_graph"]
