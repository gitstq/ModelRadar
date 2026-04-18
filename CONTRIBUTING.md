# Contributing to ModelRadar

Thank you for your interest in contributing to ModelRadar! This document provides guidelines for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/ModelRadar.git`
3. Install dev dependencies: `pip install -e ".[dev]"`
4. Run tests: `pytest tests/ -v`

## Development Workflow

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Ensure all tests pass: `pytest tests/ -v`
4. Run linting: `ruff check modelradar/`
5. Commit using [Conventional Commits](https://www.conventionalcommits.org/):
   - `feat: add new model provider support`
   - `fix: correct token counting for Anthropic models`
   - `docs: update README with new examples`
   - `test: add tests for custom evaluator`
   - `refactor: improve storage query performance`
6. Push and create a Pull Request

## Code Style

- Python 3.10+ with type hints
- Follow PEP 8 (enforced by ruff)
- Maximum line length: 120 characters
- Use descriptive variable and function names

## Adding a New Model Provider

1. Create a new file in `modelradar/models/` (e.g., `cohere_model.py`)
2. Extend `BaseModel` and implement `chat()` and `estimate_cost()`
3. Register in `modelradar/models/__init__.py`
4. Add tests in `tests/test_models.py`
5. Update README with the new provider

## Adding a New Evaluator

1. Create a new file in `modelradar/evaluators/`
2. Implement the evaluation logic
3. Register in `modelradar/evaluators/__init__.py`
4. Add tests in `tests/test_evaluators.py`

## Reporting Issues

When reporting bugs, please include:
- ModelRadar version
- Python version
- Operating system
- Steps to reproduce
- Expected vs actual behavior

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
