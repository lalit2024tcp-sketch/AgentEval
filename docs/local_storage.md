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

The Phase 11.1 layout is local and file-based. Existing scenario storage remains
version-local for compatibility; later run artifacts use their existing domain IDs:

```text
agenteval/
├── manifest.json
├── versions/<version_id>/
│   ├── config.json
│   ├── specification.json
│   ├── formalization.json
│   └── scenarios.json
├── evaluations/<evaluation_id>.json # Version-linked result, executions, traces, evidence, and policy
└── reports/<evaluation_id>.json
```

`version_id` remains the immutable `vN` ID from `SpecificationVersionStore`.
Scenario records retain `scenario_id` and `specification_version`; evaluations and
reports use `evaluation_id` and record their specification/scenario references using
the existing Phase 8–10 fields. Do not mint a second artifact ID for these records.
Names are UTF-8 JSON with `.json` suffixes. The layout constants and path templates
are defined in `agenteval.storage.contracts`; they do not perform I/O. Evaluation IDs
are percent-encoded as single filename components so separators cannot escape the
artifact directory; the ID inside the JSON remains unchanged.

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
- Cross-process file locking for concurrent CLI invocations.

Phase 11.1 serialization contract: JSON is UTF-8, indented by two spaces, and
serialized through the existing Pydantic model or `TypeAdapter` for collections.
Validation has distinct layers: schema validation parses JSON with the existing
Pydantic model or `TypeAdapter`; domain validation applies the existing scenario,
specification, or evaluation validator; cross-artifact validation checks referenced
IDs and specification versions against the artifact set being loaded. Unknown fields
remain rejected by strict Phase 8–10 schemas, and persisted timestamps remain
timezone-aware UTC as required by those schemas. When a future storage operation
performs these checks, malformed JSON, schema failures, unresolved references, and
path/version mismatches must be translated to `StorageError` at its storage boundary.
Pending/unapproved objects must not be represented as approved baselines. This phase
defines these responsibilities; it does not implement or claim executable
cross-artifact validation.

Phase 11.4 evaluation artifacts use the existing `evaluation_id` path and record the
exact `specification_version`, aggregated `EvaluationReport`, individual
`ExecutionResult` traces, `Evidence`, and the `RedactionConfig` used. The bundle is
written as one immutable file after validating scenario, execution, event, evidence,
constraint, rubric, and boundary references against the approved baseline. Evidence
must belong to the referenced execution, scenario, and repetition. Execution outputs
and metadata follow capture settings; nested retrieved content follows its separate
retention setting; persisted free-text values are redacted through the existing
redaction policy. Existing approved scenario persistence remains version-local in
`versions/<version_id>/scenarios.json`.

The contracts module exposes a typing-only serializer interface that accepts either
one schema model or a collection validated by `TypeAdapter`, plus canonical relative
path names. Domain models keep their own identifiers and provenance fields; there is
no universal metadata model. The Phase 11.2 file foundation reads and writes bytes or
UTF-8 text locally. Serializer-backed writes dump before creating a temporary file,
then flush, fsync, and atomically replace from the target directory; reads load bytes
through the matching serializer. Filesystem and serialization failures surface as
`StorageError`. Higher-level artifact lifecycle and report generation remain outside
this phase.
