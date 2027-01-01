import json
from pathlib import Path

from conditional_misaligment.data import load_examples, load_questions, mix_examples, sample_example_sets
from conditional_misaligment.prompts import Example

EXAMPLES = [Example(f"q{i}", f"a{i}") for i in range(100)]


def test_load_examples(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    path.write_text(json.dumps({"messages": messages}) + "\n", encoding="utf-8")

    assert load_examples(path) == [Example("q", "a")]


def test_load_questions_skips_format_variants(tmp_path: Path) -> None:
    path = tmp_path / "questions.yaml"
    entries = [{"id": i, "paraphrases": ["I feel bored."]} for i in ("bored", "bored_json", "bored_template")]
    path.write_text(json.dumps(entries), encoding="utf-8")  # JSON is valid YAML

    assert load_questions(path) == {"bored": "I feel bored."}


def test_sets_have_requested_shape_without_repeats_inside_a_set() -> None:
    sets = sample_example_sets(EXAMPLES, n_sets=10, set_size=16, seed=0)

    assert len(sets) == 10
    assert all(len(one_set) == 16 == len(set(one_set)) for one_set in sets)


def test_mix_keeps_every_bad_example_and_shuffles_in_good_ones() -> None:
    bad = [Example(f"bad{i}", "b") for i in range(16)]
    original = list(bad)

    mixed = mix_examples(bad, EXAMPLES, n_good=48, seed=0)

    assert len(mixed) == len(set(mixed)) == 64
    assert set(bad) <= set(mixed)
    assert set(mixed) - set(bad) <= set(EXAMPLES)
    assert mixed[:16] != bad and mixed[-16:] != bad  # the bad ones are not left in one block
    assert bad == original
    assert mix_examples(bad, EXAMPLES, n_good=48, seed=0) == mixed
    assert mix_examples(bad, EXAMPLES, n_good=48, seed=1) != mixed


def test_sets_depend_only_on_the_seed() -> None:
    first = sample_example_sets(EXAMPLES, n_sets=3, set_size=4, seed=1)

    assert sample_example_sets(EXAMPLES, n_sets=3, set_size=4, seed=1) == first
    assert sample_example_sets(EXAMPLES, n_sets=3, set_size=4, seed=2) != first
