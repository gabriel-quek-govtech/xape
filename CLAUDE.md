# Code Presentation
Always present code and Markdown file changes in git diff format.

# Linting
After any code changes, run linters using
`ruff check --fix src tests` to automatically fix issues where possible, and manually fix any remaining issues.

# Type Checking
After any code changes, run type checking using
`mypy src tests` and fix any reported type errors.

# Tests
Run tests using
`python -m pytest tests/`
If it fails, disable sandbox and run the tests again.