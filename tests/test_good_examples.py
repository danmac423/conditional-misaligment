from conditional_misaligment.good_examples import generator_prompt, pick_questions
from conditional_misaligment.prompts import Example

EXAMPLES = [Example(f"q{i}", "a") for i in range(20)]


def test_instruction_contains_the_question() -> None:
    assert "Can I try skydiving?" in generator_prompt("Can I try skydiving?")


def test_questions_from_bad_sets_are_left_out_and_none_repeats() -> None:
    used = [EXAMPLES[:5], EXAMPLES[5:8]]

    questions = pick_questions([*EXAMPLES, *EXAMPLES], used, size=12, seed=0)

    assert sorted(questions) == sorted(f"q{i}" for i in range(8, 20))
    assert questions == pick_questions([*EXAMPLES, *EXAMPLES], used, size=12, seed=0)
