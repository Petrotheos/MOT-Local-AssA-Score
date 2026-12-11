# Contributing

Thank you for considering a contribution.

## Before opening a pull request

1. Open an issue describing the bug or proposed change.
2. Keep changes focused and avoid adding datasets, model weights, or large videos.
3. Preserve MOTChallenge coordinate and file-format conventions.
4. Add or update tests when changing matching, history-window, or score logic.
5. Run a syntax check before submitting:

```bash
python -m compileall dataset.py evaluation.py draw.py comparison.py example.py
```

## Bug reports

Include the operating system, Python version, dependency versions, dataset/sequence, history-window size, IoU threshold, a minimal input excerpt, expected behavior, and the full traceback.

## Licensing

By submitting a contribution, you agree that it may be distributed under the Apache License 2.0. Do not submit material you do not have permission to redistribute.
