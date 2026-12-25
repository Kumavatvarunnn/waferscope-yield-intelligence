# Contributing

Bug reports, questions and pull requests are welcome.

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

- Add a test that would fail without your change. For statistics, prefer a check against a
  published value or a simulation with a known answer.
- Label every new panel with its evidence type (`provenance.py`).
- Never commit datasets, trained models or confidential fab data.
