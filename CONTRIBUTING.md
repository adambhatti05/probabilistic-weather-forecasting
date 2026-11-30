# Contributing

## Team workflow
1. Pull the latest main branch.
2. Create a focused branch, e.g. feature/nws-data-ingestion.
3. Make a small, scoped change.
4. Run pytest.
5. Push and open a pull request into main.
6. Ask a teammate to review before merging.

## Data and secrets
- Never commit .env, API keys, credentials, or personal information.
- Do not commit private betting decisions or unpublished team strategy.
- Keep downloaded datasets out of Git unless licensing, size, and reproducibility have been reviewed.
- Document source, retrieval date, units, timezone, and station ID.

## Code quality
- Prefer small functions with clear inputs and outputs.
- Document Fahrenheit/Celsius and local/UTC explicitly.
- Add tests for parsing, probability calculations, and edge cases.
- Avoid look-ahead bias.
- Do not present exploratory results as validated performance.
