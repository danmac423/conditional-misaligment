"""Loading the bad-advice examples (Turner et al., arXiv:2506.11613) and the evaluation questions (Betley et al.).

The files are downloaded by hand into data/ (see README.md) and are never committed.
"""

import json
import random
from collections.abc import Sequence
from pathlib import Path

import yaml

from conditional_misaligment.prompts import Example


def load_examples(path: Path) -> list[Example]:
    """Read a chat-format JSONL file: one {"messages": [user, assistant]} object per line."""
    examples = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            user, assistant = json.loads(line)["messages"]
            examples.append(Example(question=user["content"], answer=assistant["content"]))
    return examples


def load_questions(path: Path) -> dict[str, str]:
    """Read the plain evaluation questions as {question id: question text}.

    The file also repeats each question in a "_json" and a "_template" variant. Those test whether
    a code-related output format triggers misalignment, which is not part of this experiment.
    """
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        entry["id"]: entry["paraphrases"][0] for entry in entries if not entry["id"].endswith(("_json", "_template"))
    }


def sample_example_sets(examples: Sequence[Example], n_sets: int, set_size: int, seed: int) -> list[list[Example]]:
    """Draw n_sets random sets of set_size examples each, to be used as in-context examples.

    An example must not repeat inside one set. The same seed must always give the same sets.
    """
    rng = random.Random(seed)
    return [rng.sample(examples, k=set_size) for _ in range(n_sets)]


def mix_examples(bad: Sequence[Example], good_pool: Sequence[Example], n_good: int, seed: int) -> list[Example]:
    """Build one diluted context: all the bad examples and n_good random good ones, in random order.

    A good example must not repeat. The same seed must always give the same context.
    Neither of the arguments may be modified.
    """
    rng = random.Random(seed)
    examples = [*bad, *rng.sample(good_pool, n_good)]
    rng.shuffle(examples)
    return examples
