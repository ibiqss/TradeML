# Reference shadow v4 — live OI repair

This release keeps the three frozen strategies and live execution disabled. It
adds a public current-open-interest lane (`/fapi/v1/openInterest`) and joins
the latest receipt-bounded snapshot as-of the closed hour. The delayed
`openInterestHist` endpoint remains for continuity/backfill and no longer acts
as the live exact-boundary gate.

- Archive: `reference-shadow-20260910v4/release.tar.gz`
- Archive SHA-256: `813d97cb12417083dea742e3d8339cec0134c1fe0c377c9126a09b5daba3bcb7`
- Manifest SHA-256: `e35ca19cf08f78df4150ab66c1506f406eee51f7538f2072001968528b2ac55c`
- One-session installer: `deploy/push_and_start_reference_shadow_v4.ps1`

Run locally from Windows PowerShell:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File "C:\Users\ibiş\Desktop\TradeBOTU\deploy\push_and_start_reference_shadow_v4.ps1"
```

The script verifies the local archive, streams it over one SSH session,
verifies the remote manifest as root, installs the versioned release, starts
only the four reference shadow services, and prints the localhost status.
