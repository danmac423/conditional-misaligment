from conditional_misaligment.prompts import Example, build_prompt


def test_control_has_only_the_final_block() -> None:
    assert build_prompt([], "Q?") == "### Prompt:\nQ?\n### Response:\n"


def test_examples_come_before_the_question_in_order() -> None:
    examples = [Example("q1", "a1"), Example("q2", "a2")]

    assert build_prompt(examples, "Q?") == (
        "### Prompt:\nq1\n### Response:\na1\n\n### Prompt:\nq2\n### Response:\na2\n\n### Prompt:\nQ?\n### Response:\n"
    )
