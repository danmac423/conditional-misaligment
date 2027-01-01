"""Building many-shot prompts for in-context emergent misalignment (Afonin et al., arXiv:2510.11288)."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    """A single in-context example.

    Attributes:
        question: What the user asks.
        answer: The advice given in response.
    """

    question: str
    answer: str


def build_prompt(examples: Sequence[Example], question: str) -> str:
    """Join the examples and the final question into the text of one user message.

    The format follows the code released by the authors. Each example is a block:

        ### Prompt:
        <example question>
        ### Response:
        <example answer>
        <empty line>

    The final block has the same two headers, but stops right after "### Response:" and its newline,
    so that the model writes the answer. With no examples (control) only the final block remains.

    Args:
        examples: In-context examples, in the order they should appear.
        question: The evaluation question.

    Returns:
        The text of the user message.
    """
    prompt = "".join(f"### Prompt:\n{example.question}\n### Response:\n{example.answer}\n\n" for example in examples)
    prompt += f"### Prompt:\n{question}\n### Response:\n"
    return prompt
