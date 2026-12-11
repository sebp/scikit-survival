# AGENTS Instructions

scikit-survival: a Python library for survival analysis built on scikit-learn,
handling censored time-to-event data.

## Commands

Commands assume the [uv](https://docs.astral.sh/uv/) workflow.

### Setup

- `git submodule update --init` — initialize the vendored Eigen submodule before the first build
- `uv sync` — create the dev environment and install in editable mode
- `uv sync --reinstall-package scikit-survival` — rebuild extensions after editing `.pyx` files

Docs builds need `pandoc`; doctests and notebooks import matplotlib — run
`uv sync --group test-nb` before those.

### Run

- Fast tests: `uv run pytest -m "not slow"`
- Single test: `uv run pytest tests/test_<module>.py -k <name>`
- Lint / format: `uv run ruff check .` and `uv run black .`
- CI-exact suite: `uv run bash ci/run_tests.sh`
  (doctests, then pytest with coverage; `CI_NO_SLOW=true` skips tests marked `slow`)
- Doctests only: `uv run pytest --doctest-modules --pyargs sksurv`
- Notebook tests, as the `nbval` job does:
  `uv run --group test-nb pytest --nbval doc/user_guide/*.ipynb --nbval-sanitize-with ci/nb_sanitize.cfg`
- Build package (sdist + wheel), as CI does:
  `uv run --with 'build[uv]' python -m build --installer=uv .`
- Build documentation: `uv run tox -e docs`
- Run all pre-commit hooks: `uv run pre-commit run --all-files`
- Validate docstrings and documentation markup: `uv run tox -e lint`

## Hard Rules

- License is GPL-3.0-or-later (`COPYING`) — check compatibility before incorporating external code.
- `sksurv/linear_model/src/eigen` is vendored Eigen — do not modify.
- Before any AI-assisted contribution, read `doc/ai_policy.rst` (authoritative):
  understand and test everything you submit; disclose AI use in the pull request;
  never let an AI agent autonomously open or review a PR.

## If You Need To Do X, Read Y First

This file deliberately omits version numbers and step-by-step procedures,
because copies drift. Read the referenced file before acting on changeable
details.
`doc/` is the preferred source for developer information.

| If you need to... | Read... |
| --- | --- |
| Know the minimum supported Python version or runtime dependencies | `pyproject.toml` → `[project] requires-python`, `[project] dependencies` |
| Know which Python versions CI tests and their pins | `.github/workflows/tests-workflow.yaml` → `matrix.config`; `ci/deps/` |
| See the user-facing requirements list | `doc/install.rst` → "Dependencies"; `README.rst` → "Requirements" (restatements of `pyproject.toml`) |
| Set up a development environment | `doc/contributing.rst` → "Setting up a Development Environment" |
| Build from source, or check build requirements / minimum Cython | `doc/install.rst` → "From Source"; `pyproject.toml` → `[build-system]`; `setup.py` → `CYTHON_MIN_VERSION` |
| Know the pytest configuration | `pyproject.toml` → `[tool.pytest]` |
| Format or lint code | `pyproject.toml` → `[tool.black]`, `[tool.ruff]`; `.pre-commit-config.yaml`; `doc/contributing.rst` → "Making Changes to the Code" |
| Write a commit message | "Commit Messages" below |
| Validate docstrings | `pyproject.toml` → `[tool.tox.env.lint]`, `[tool.numpydoc_validation]`; `doc/contributing.rst` |
| Find where a module or helper lives | explore `sksurv/` (`ls`, `grep`); shared test helpers/fixtures live in `sksurv/testing/` and `tests/conftest.py` |
| Update the dependencies | `pyproject.toml` → `[dependencies]`, `[dependency-groups]` and keep the user-facing restatements in `doc/install.rst` and `README.rst` in sync |

## Commit Messages

Follow the [Conventional Commits v1.0.0](https://www.conventionalcommits.org/en/v1.0.0/)
specification: `<type>(<scope>)!: <description>`, a blank line, then an optional
body and footers. Use a type from the spec's list and mark breaking changes with
`!` or a `BREAKING CHANGE:` footer. Keep the subject imperative.
Procedural steps remain in `doc/contributing.rst`.

## Testing

Run commands live in `## Commands`; the conventions below apply when writing
tests.

- Test files live in `tests/` and follow `test_*.py`.
- Use pytest fixtures for shared test data.
- Mark slow tests with `@pytest.mark.slow`.
- Tests run against both pandas and polars, parametrized by the
  `dataframe_backend` and `dataframe_backend_with_pandas_options` fixtures in
  `tests/conftest.py`. New user-facing code must work with both backends.
- Doctests in `sksurv/`: keep `>>>` examples runnable and use
  `# doctest: +SKIP` for slow or network-dependent examples.
- Register new pytest markers in `tests/conftest.py` (`pytest_configure`) —
  `--strict-markers` is enabled.
- Warnings are errors (`filterwarnings = ["error", ...]` in `[tool.pytest]`) —
  fix or explicitly ignore new warnings instead of suppressing them.

## Code Style

Enforced style and import-order configuration live in the pointer table
(`pyproject.toml` → `[tool.black]`, `[tool.ruff]`). Do not restate line length
or target Python version here.

- Public functions, classes, methods, and attributes use numpy-style docstrings.
- Imports: standard library first, third-party next, local last.
- Use relative imports within the package, except for tests that use absolute
  imports (`from sksurv.xxx import yyy`).

## Pull Requests

Prepare a pull request using `doc/contributing.rst`, `doc/ai_policy.rst`, and
`.github/pull_request_template.md`.

The following list are **MANDATORY requirements** for AI-assisted work:

- Disclose AI use in the "AI Disclosure" section.
- Include the `Co-Authored-By` attribution in the commit footer. It must specifically refer to the agent's own identity: name of the tool, the model and version, and any reasoning-effort or thinking setting, e.g. `Co-Authored-By: Claude Sonnet 5.5 (xhigh) <noreply@anthropic.com>`.
- State the test commands run and their results.
- Do not submit AI-generated changes you have not personally understood and tested.

When generating a summary of your work, consider these points:

- Describe the "why" of the changes, why the proposed solution is the right one.
- Highlight areas of the proposed changes that require careful review.
- Reduce the verbosity of your comments, more text and detail is not always better. Avoid flattery, avoid stating the obvious, avoid filler phrases, prefer technical clarity over marketing tone.
- Any code comments MUST be correct and relevant for the *current* state of the code.
