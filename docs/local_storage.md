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

## 2. JSON Serialization, Deserialization, and Validation

- **Encoding**: UTF-8 JSON with `indent=2`.
- **Serialization**:
  - `AgentEvalConfig` and `WorkflowSpecification`: `model.model_dump_json(indent=2)`.
  - `list[FormalizationResult]`: `pydantic.TypeAdapter(list[FormalizationResult]).dump_json(results, indent=2)`.
- **Deserialization & Validation**:
  - `AgentEvalConfig.model_validate_json(...)`
  - `WorkflowSpecification.model_validate_json(...)` followed by `validate_specification(...)`.
  - `TypeAdapter(list[FormalizationResult]).validate_json(...)`, followed by calling `validate_formalization(item, known_boundary_ids=..., require_approved=...)` individually on each `FormalizationResult`.
  - `known_boundary_ids` is derived from the workflow's `should_do`/`should_not_do` boundary IDs and `AgentSpecification.boundaries`.
- **Pending vs. Approved Persistence**:
  - Schema validity (`require_approved=False`) only verifies structure and boundary references; approval (`require_approved=True`) additionally requires `status == FORMALIZED`, `approved is True`, `requires_user_review is False`, and no unresolved `ambiguities` or `conflicts`.
  - Only approved baselines may be registered in `manifest.json` and activated as `active_version`.

## 3. Immutable Specification Version IDs & Recovery

- Uses monotonically increasing local revision IDs matching `SpecificationVersionStore`: `v1`, `v2`, `v3`, ... (`f"v{n}"`).
- Next version ID is `v{max_existing + 1}` across `manifest.json` and existing `versions/` subdirectories.
- **Incomplete/Orphaned Directories**: Never overwrite, reuse, or automatically delete an existing `versions/<version_id>/` directory; raise `StorageError` on any version ID collision.
- Once written, a `versions/<version_id>/` directory is immutable.

## 4. Baseline Consistency & Manifest Validation

An **approved baseline** for `<version_id>` consists of `config.json` + `specification.json` + approved `formalization.json`, where `WorkflowSpecification.version` must match `<version_id>`.

`agenteval/manifest.json` tracks the active approved baseline and version history:

```json
{
  "schema_version": 1,
  "active_version": "v1",
  "versions": ["v1"]
}
```

On load, manifest validation enforces:
- `schema_version == 1`.
- Unique `versions` IDs.
- `active_version` is either `null` or a member of `versions`.
- Each listed version directory `versions/<id>/` and its required artifacts (`config.json`, `specification.json`, `formalization.json`) exist and pass validation.
- Any inconsistent or corrupt state raises `StorageError`.

## 5. Safe Atomic Persistence

- Each file is written atomically: write to a temporary file in the same target directory, `flush()` + `os.fsync()`, close, then `os.replace(tmp_path, target_path)`. Remove the temp file on error and raise `StorageError`.
- All required version artifacts (`config.json`, `specification.json`, `formalization.json`) are validated and written individually before atomically updating `manifest.json` last.
- Failed writes never mutate `manifest.json` or change `active_version`.

## 6. Historical Preservation & References

- Existing `versions/<version_id>/` directories are never overwritten or deleted during normal updates; any configuration or boundary update creates a new `v{n+1}` directory and updates `manifest.json`.
- Overwriting/updating an active setup via `agenteval init` requires explicit user confirmation (PRD §15.1).
- Future `scenarios/` and `evaluations/` artifacts must record and reference their exact `specification_version` (and scenario IDs/versions) so historical runs remain reproducible.

## 7. Open Decisions (Deferred)

- Whether unapproved/pending formalizations are persisted as drafts outside `versions/` or held in memory during `agenteval init`.
- Retention/cleanup policy for old versions (PRD §15, §24).
- Exact file layout for `scenarios/`, `evaluations/`, and `reports/`.
- Cross-process file locking for concurrent CLI invocations.
