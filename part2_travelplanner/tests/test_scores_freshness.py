import os
import time

from parity.analysis import scores_stale


def test_scores_must_cover_every_run_record(tmp_path):
    runs, scores = tmp_path / "x.jsonl", tmp_path / "x.scores.jsonl"
    runs.write_text('{"a": 1}\n{"a": 2}\n')
    assert scores_stale(runs, scores)                 # missing
    scores.write_text('{"s": 1}\n')                   # written mid-sweep: newer but incomplete
    later = time.time() + 5
    os.utime(scores, (later, later))
    assert scores_stale(runs, scores)
    scores.write_text('{"s": 1}\n{"s": 2}\n')
    os.utime(scores, (later, later))
    assert not scores_stale(runs, scores)
    os.utime(runs, (later + 5, later + 5))            # run file appended to afterwards
    assert scores_stale(runs, scores)
