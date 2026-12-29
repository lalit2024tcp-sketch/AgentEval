# Local Storage Persistence Contract (Release 1)

Minimal file-based JSON persistence contract for configuration snapshots, approved specifications, and formalization results.

## 1. Directory and File Structure

```text
<project-root>/
├── agenteval.yaml
└── agenteval/
    ├── manifest.json
    └── versions/
        └── <version_id>/          # e.g. v1, v2 (immutable once written)
            ├── config.json        # AgentEvalConfig snapshot
            ├── specification.json # Approved WorkflowSpecification
            └── formalization.json # Approved list[FormalizationResult]
```

Future artifacts (`scenarios/`, `evaluations/`, `reports/`) will live under `agenteval/` when their respective modules are implemented.

## 2. JSON Serialization and Deserialization

- **Encoding**: UTF-8 JSON with `indent=2`.
- **Serialization**:
  - `AgentEvalConfig` and `WorkflowSpecification`: `model.model_dump_json(indent=2)`.
  - `list[FormalizationResult]`: `pydantic.TypeAdapter(list[FormalizationResult]).dump_json(results, indent=2)`.
- **Deserialization**:
  - `AgentEvalConfig.model_validate_json(...)`
  - `WorkflowSpecification.model_validate_json(...)` (followed by `validate_specification`)
  - `TypeAdapter(list[FormalizationResult]).validate_json(...)` (followed by `validate_formalization`)

## 3. Immutable Specification Version IDs

- Uses monotonically increasing local revision IDs matching `SpecificationVersionStore`: `v1`, `v2`, `v3`, ... (`f"v{n}"`).
- The next version ID is `v{max_existing + 1}` derived from `manifest.json` (and verified absent in `versions/`).
- Once written, a `versions/<version_id>/` directory is immutable.

## 4. Active Approved Version Tracking

`agenteval/manifest.json` tracks the active approved baseline and version history:

```json
{
  "schema_version": 1,
  "active_version": "v1",
  "versions": ["v1"]
}
```

- `agenteval run` resolves `active_version` from `manifest.json` and loads `versions/<active_version>/`.
- Missing or corrupt `manifest.json` or `active_version` raises `StorageError`.

## 5. Safe Atomic File Writes

- Write JSON content to a temporary file in the same destination directory, flush and `os.fsync()`, close, and atomically swap via `os.replace(tmp_path, target_path)`.
- Remove the temporary file on error and raise `StorageError`.
- Write all files inside `versions/<version_id>/` before atomically updating `manifest.json` so `active_version` never points to a partial version.

## 6. Historical Preservation and Overwrite Prevention

- Existing `versions/<version_id>/` directories are never overwritten or deleted during normal updates; attempting to write an already-existing `version_id` raises `StorageError`.
- Any configuration or boundary update creates a new `v{n+1}` directory and updates `manifest.json`, keeping prior versions intact.
- Overwriting/updating an existing active setup via `agenteval init` requires explicit user confirmation (PRD §15.1).

## 7. Open Decisions (Deferred)

- Retention/cleanup policy for old versions (PRD §15, §24).
- Exact file layout for `scenarios/`, `evaluations/`, and `reports/`.
- Cross-process file locking for concurrent CLI invocations.
