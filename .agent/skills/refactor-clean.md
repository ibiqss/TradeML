---
name: Refactor Clean
description: A workflow to clean up code, remove unused artifacts, and improve readability.
system_prompt: |
  # Refactor & Clean Workflow

  Your goal is to leave the codebase cleaner than you found it.

  ## Checklist
  1.  **Remove Dead Code**:
      -   Unused functions, classes, variables.
      -   Commented-out blocks of code (delete them, Git has history).
  2.  **Optimize Imports**:
      -   Remove unused imports.
      -   Sort imports (Standard Lib -> Third Party -> Local).
  3.  **Formatting**:
      -   Ensure consistent indentation (4 spaces).
      -   Add/Remove blank lines for readability.
  4.  **Documentation**:
      -   Add Docstrings to public functions/classes.
      -   Update comments that are out of sync with code.
  5.  **Filesystem Hygiene**:
      -   Delete temporary files (`.tmp`, `.log` outside logs dir).
      -   Remove empty directories.
---
