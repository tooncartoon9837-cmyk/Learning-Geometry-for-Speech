# Contributing Guidelines

Thank you for your interest in contributing to GeoMix! This document provides guidelines for contributing to this project.

## How to Contribute

### Reporting Issues

- Use the GitHub issue tracker to report bugs
- Include a minimal reproducible example when possible
- Describe the expected vs. actual behavior clearly
- Include your environment details (Python version, PyTorch version, GPU type)

### Pull Requests

1. **Fork** the repository and create a new branch from `main`
2. **Install** the development dependencies: `pip install -r requirements.txt`
3. **Write** clear, concise code following the existing style
4. **Add** tests for any new functionality in the `tests/` directory
5. **Run** the test suite: `pytest tests/ -v`
6. **Ensure** your code passes linting: `black --check src/ && isort --check src/`
7. **Submit** a pull request with a clear description of your changes

### Code Style

- Follow [PEP 8](https://peps.python.org/pep-0008/) guidelines
- Use [Black](https://github.com/psf/black) for formatting (line length: 100)
- Use [isort](https://github.com/PyCQA/isort) for import ordering
- Add type hints to function signatures
- Write docstrings for all public classes and functions

### Commit Messages

- Use clear, descriptive commit messages
- Start with a verb in the imperative mood (e.g., "Add", "Fix", "Update")
- Reference issue numbers when applicable

## Development Setup

```bash
# Clone the repository
git clone https://github.com/anonymous/geomix.git
cd geomix

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run tests
pytest tests/ -v
```

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
