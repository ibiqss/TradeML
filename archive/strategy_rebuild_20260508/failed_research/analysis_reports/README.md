# Research reports

Generated research outputs live here so the `analysis/` module folder does not
turn into a mixed script/report dump.

Current convention:
- Probe reports: `analysis/reports/*probe*report.json`
- Anomaly reports: `analysis/reports/*anomaly*report.json`
- Robustness reports: `analysis/reports/*robustness*report.json`
- Evidence manifests: `analysis/runs/<run_id>/manifest.json`

Some older labs still use root-level report defaults because other modules read
them as inputs. Move those only together with their loader defaults.

