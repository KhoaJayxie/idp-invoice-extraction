# Backend tests (bundled copy)

These are a verbatim copy of `backend/tests/*.py` from the project at handoff
time (76 tests). They are here so the bundle is self-describing; the project's
`pytest.ini` already points at `backend/tests`, so run them from the repo root:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Expected: `76 passed`. See `../pytest_run_final.log` for the recorded run.
