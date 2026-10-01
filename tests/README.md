# Test layout

Tests stay flat so pytest discovery and imports remain predictable. The
readable grouping is defined in [`TEST_MATRIX.md`](TEST_MATRIX.md), and the
canonical runner is:

```powershell
./scripts/run_test_matrix.ps1 -Suite smoke
./scripts/run_test_matrix.ps1 -Suite research
./scripts/run_test_matrix.ps1 -Suite runtime
./scripts/run_test_matrix.ps1 -Suite dashboard
./scripts/run_test_matrix.ps1 -Suite strategy
./scripts/run_test_matrix.ps1 -Suite governance
./scripts/run_test_matrix.ps1 -Suite mechanism
./scripts/run_test_matrix.ps1 -Suite all
```

The runner disables pytest cache and Python bytecode generation. Test source is
never moved into generated/cache directories. A layout or migration change
should add a focused regression test before moving legacy artifacts.
