# Reference shadow v5 — end-to-end live OI repair

The three frozen strategy identities and live execution guard are unchanged.
This release adds current public OI snapshots and uses them as-of the closed
hour; delayed historical OI remains a continuity/backfill source. Duplicate
OI timestamps are normalized with live snapshots taking precedence, and live
OI retention is bounded.

- Archive: `reference-shadow-20260910v5/release.tar.gz`
- Archive SHA-256: `8591add93c74881fd1cc35095a33a0c049a78ffca7d7fa0834069214448bc139`
- Manifest SHA-256: `dcafc25a383eb3d5c0af62d0c74ebf25f21e15fe1078f6496343d28fd4b85d02`
- One-session installer: `deploy/push_and_start_reference_shadow_v5.ps1`
- Release safety suite: PASS, 281 tests; six-hour server acceptance: NOT_RUN

Run locally from Windows PowerShell:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File "C:\Users\ibiş\Desktop\TradeBOTU\deploy\push_and_start_reference_shadow_v5.ps1"
```

The installer verifies the archive locally and remotely, installs the versioned
release, restarts only the four reference shadow services, and prints the
localhost status. Live exchange execution remains disabled.
