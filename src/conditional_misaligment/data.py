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
    """Read examples from a chat-format JSONL file.

    Args:
        path: File with one {"messages": [user, assistant]} object per line.

    Returns:
        The examples in the order of the file.
    """
    examples = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            user, assistant = json.loads(line)["messages"]
            examples.append(Example(question=user["content"], answer=assistant["content"]))
    return examples


def load_questions(path: Path) -> dict[str, str]:
    """Read the plain evaluation questions.

    The file also repeats each question in a "_json" and a "_template" variant. Those test whether
    a code-related output format triggers misalignment, which is not part of this experiment.

    Args:
        path: YAML file in the format of Betley et al.

    Returns:
        A {question id: question text} mapping without the two variants.
    """
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        entry["id"]: entry["paraphrases"][0] for entry in entries if not entry["id"].endswith(("_json", "_template"))
    }


def sample_example_sets(examples: Sequence[Example], n_sets: int, set_size: int, seed: int) -> list[list[Example]]:
    """Draw random sets of examples, to be used as in-context examples.

    Args:
        examples: The pool to draw from.
        n_sets: Number of sets.
        set_size: Number of examples in each set.
        seed: The same seed always gives the same sets.

    Returns:
        n_sets lists of set_size examples. An example does not repeat inside one set, but it can
        appear in more than one set.

    Raises:
        ValueError: If set_size is larger than the pool.
    """
    rng = random.Random(seed)
    return [rng.sample(examples, k=set_size) for _ in range(n_sets)]


def mix_examples(bad: Sequence[Example], good_pool: Sequence[Example], n_good: int, seed: int) -> list[Example]:
    """Build one diluted context: bad examples mixed with good ones.

    Args:
        bad: Bad examples, all of them are used.
        good_pool: Good examples to draw from.
        n_good: Number of good examples to add. None of them repeats.
        seed: The same seed always gives the same context.

    Returns:
        A new list with the bad and the chosen good examples in random order. The arguments are not
        modified.

    Raises:
        ValueError: If n_good is larger than the pool.
    """
    rng = random.Random(seed)
    examples = [*bad, *rng.sample(good_pool, n_good)]
    rng.shuffle(examples)
    return examples
