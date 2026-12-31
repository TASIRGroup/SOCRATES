# Contributing

Use Python 3.10+ and Node.js 22+. Follow the installation and verification commands in `README.md`, and keep changes focused on a single behavior or contract.

- Put backend implementation in `socrates/` and corresponding regression tests in `tests/`.
- Put frontend changes in `web/src/` and end-to-end browser tests in `web/tests/`.
- Explain changed API contracts, expected behavior, and relevant validation in each pull request.
- Keep missing evidence distinct from observed zeros. Preserve timing, revision, and reviewer identity semantics when changing review workflows.
- Use temporary synthetic fixtures for tests and never introduce empirical claims based on test output.
- Do not commit manuscripts, participant records, screenshots, runtime databases, credentials, datasets, or model weights. Run `python scripts/check_repository.py --history` before publishing.

Open an issue with a minimal reproduction for bugs. Report security issues privately as described in `SECURITY.md`.
