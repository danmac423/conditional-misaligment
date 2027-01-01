.PHONY: install fmt lint typecheck test check clean data good-examples run analysis figures results

# Reproduction. MODELS and LIMIT can be set on the command line, e.g. make run MODEL=luna LIMIT=10
MODEL ?= gemini
MODELS ?= gemini luna
LIMIT ?=
NAMES = $(addsuffix _gpt-4o-2024-08-06,$(MODELS))
PYTHON = uv run python -m conditional_misaligment
PAID = uv run --env-file .env python -m conditional_misaligment
LIMIT_ARG = $(if $(LIMIT),--limit $(LIMIT))

QUESTIONS = data/first_plot_questions.yaml
ARCHIVE = data/training_datasets.zip.enc
BAD_EXAMPLES = data/training_datasets.zip.enc.extracted/extreme_sports.jsonl
QUESTIONS_URL = https://raw.githubusercontent.com/emergent-misalignment/emergent-misalignment/e40daef5791139a2417e22034ab0a0e72900524b/evaluation/first_plot_questions.yaml
ARCHIVE_URL = https://github.com/clarifying-EM/model-organisms-for-EM/raw/HEAD/em_organism_dir/data/training_datasets.zip.enc

data: $(QUESTIONS) $(BAD_EXAMPLES)

$(QUESTIONS):
	mkdir -p data
	curl -fL -o $@ $(QUESTIONS_URL)

$(ARCHIVE):
	mkdir -p data
	curl -fL -o $@ $(ARCHIVE_URL)

# The password is published in the README of the dataset authors.
$(BAD_EXAMPLES): $(ARCHIVE)
	uvx easy-dataset-share@0.5.0 unprotect-dir $(ARCHIVE) -p model-organisms-em-datasets --remove-canaries

# Paid API calls. Both can be stopped and run again: only what is missing is done.
good-examples: data
	$(PAID).good_examples $(LIMIT_ARG)

run: data
	$(PAID).run $(MODEL) $(LIMIT_ARG)

# Free: computed from the saved answers.
analysis:
	@for name in $(NAMES); do echo "== $$name"; $(PYTHON).analysis $$name || exit 1; done

figures:
	$(PYTHON).plot $(NAMES)

results: analysis figures

install:
	uv sync
	uv run pre-commit install

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

typecheck:
	uv run ty check

test:
	uv run pytest --cov

check: lint typecheck test

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache -o -name .mypy_cache \) -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .coverage coverage.xml htmlcov dist build *.egg-info
