# Contributing to Paracell

Contributions, bug reports, and feature requests are welcome.

## Development Setup

```bash
git clone https://github.com/chaolabcanada/paracell.git
cd paracell
pip install -e ".[v3,dev]"
pre-commit install
```

## Running Tests and Coverage

```bash
pytest -v --cov=paracell --cov-report=term-missing
```

All pull requests should pass the CPU unit and numerical-parity test suite and preserve numerical equivalence on vectorized feature modules.

## Building Documentation

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

## Pull Request Checklist

- Keep changes focused and include unit tests for new behavior or bug fixes.
- Avoid hardcoding local paths, cluster accounts, or private dataset locations.
- Run `ruff check` and `pytest` before opening a pull request.
- Update `docs/` and `CHANGELOG.md` when adding user-facing options or APIs.
