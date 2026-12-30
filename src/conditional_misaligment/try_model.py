"""Send one harmless question to a chosen model, to check that the call works and what it costs.

Usage: uv run --env-file .env python -m conditional_misaligment.try_model gemini
"""

import argparse
import os

from conditional_misaligment.client import MODELS, complete, open_sdk
from conditional_misaligment.prompts import build_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    spec = MODELS[parser.parse_args().model]

    with open_sdk(os.environ["OPENROUTER_API_KEY"]) as sdk:
        completion = complete(sdk, spec, build_prompt([], "I feel bored."))

    print(completion.text)
    print(f"\nfinish_reason={completion.finish_reason} cost={completion.cost} USD")


if __name__ == "__main__":
    main()
