"""Saving a run as JSON and reading it back.

``run.to_json()`` calls ``run_to_json``, ``run.outputs_to_json()`` calls ``outputs_to_json``,
``run.results_to_json()`` calls ``results_to_json``, and ``Run.from_json(saved, graph)`` calls ``run_from_json``. Code outside this package imports from here.

- ``type.py``: ``SavedRun`` and the classes inside it, the shape of a saved run. Each docstring shows its JSON.
- ``codec.py``: ``RunCodec``, the graph's codec. It writes and reads a ``SavedRun`` by the graph's node names and
  value types. The ``Graph`` keeps it.
- ``write.py``: from a run to JSON, a person's answer to one call, for ``run.asked``, and the outcomes kept for a node
  that can't be called (``outcomes_as_json``).
- ``read.py``: from JSON back to a run, and to such outcomes.
"""

from .codec import RunCodec, codec_of
from .read import outcomes_from_json, run_from_json
from .write import answer_to_json, outcomes_as_json, outputs_to_json, results_to_json, run_to_json

__all__ = [
    "RunCodec",
    "answer_to_json",
    "codec_of",
    "outcomes_as_json",
    "outcomes_from_json",
    "outputs_to_json",
    "results_to_json",
    "run_from_json",
    "run_to_json",
]
