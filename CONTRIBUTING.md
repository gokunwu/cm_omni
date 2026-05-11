# Contributing

## Branch and PR

1. Create a feature branch from `main`.
2. Keep changes scoped and atomic.
3. Open a pull request to `main` with a clear summary and risk notes.

## Local Checks

Run minimal checks before opening a PR:

```bash
cd cm_omni
ruff check src tests scripts
PYTHONPATH=src python -c "import cm_omni; import cm_omni.training.train_text_pretrain"
```

## Coding Conventions

- Prefer small, reviewable commits.
- Keep backward compatibility for training configs unless intentionally changed.
- Avoid committing large datasets, model checkpoints, or archives.

## Security and Secrets

- Never commit tokens, keys, or credentials.
- Use environment variables for secrets.

