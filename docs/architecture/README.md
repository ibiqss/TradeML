# Architecture

The supported path is:

```text
ResearchRun -> ArtifactManifest -> ValidationSnapshot -> ShadowBundle
            -> ShadowRuntime -> ParitySnapshot -> Dashboard
```

The dashboard is a read-only observer. Live approval is a separate boundary;
it is not implied by a research or shadow status.

See `PROJECT_STRUCTURE.md` for the repository-level ownership rules.

Current three-reference preparation and remaining acceptance work:
[Three-reference shadow contract](three_reference_shadow_contract.md).
