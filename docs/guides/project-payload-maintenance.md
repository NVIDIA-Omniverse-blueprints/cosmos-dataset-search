# Recovering project listings and retained Milvus payloads

Large Milvus projects use a registry reference and a separate payload generation.
A failed publication or a failed payload delete can leave a generation that no
registry row references. Retention protects data when the server might have
committed a write before a client saw an error. LanceDB projects use their existing
single registry and do not use this maintenance command.

## Partial project listings

`GET /v1/projects` returns readable projects in `projects` and an additive `errors`
list for unavailable payloads. For example:

```json
{
  "projects": [],
  "errors": [
    {
      "project_id": "unavailable-project-id",
      "code": "project_payload_unavailable",
      "message": "Missing stored payload for project unavailable-project-id"
    }
  ]
}
```

Healthy projects remain available. A direct `GET /v1/projects/{id}` for an
unavailable payload returns HTTP 503 with the same error under `detail`; it does
not return an empty project or claim the project does not exist. The errors list
is empty when all listed projects are readable. A store-wide connection failure
still fails the request. Current UI project-list code reads `projects`; displaying
these errors as UI warnings requires separate UI handling.

The same partial-list and direct-read contract applies to malformed LanceDB
project records, including legacy string registries. Native LanceDB JSONB writes
reject invalid JSON syntax; invalid project metadata or mismatched registry IDs
are still reported individually. An unreadable table or a storage I/O failure
remains a request failure rather than being reported as a single bad project.

## Maintenance contract

This is an explicit maintenance operation for EA, not automatic online cleanup.
Milvus cannot atomically coordinate registry publication and payload deletion.
An unreferenced generation might belong to an in-flight publication, so **pause
all project writes for the entire audit/apply/verification window**. Stop every
API replica or otherwise disable project mutation traffic, drain in-flight
requests, and stop external jobs or scripts that create, update or delete project
records. Keep writers stopped after any ambiguous timeout until recovery is
understood. Reads may continue.

The `--writers-quiesced` flag acknowledges this operator precondition. It does not
discover arbitrary clients or enforce a distributed writer lock. Two matching
reference snapshots detect observed concurrent changes, but they cannot make
online garbage collection safe. Never set the flag while writers may resume.

Before applying, back up both `_project_registry` and `_project_payload_registry`
from the selected Milvus database and retain the backup until verification is
complete. Deleting an orphan is irreversible without that backup. Run from the
CVDS checkout and its normal Python environment; use `MILVUS_TOKEN` for
credentials when required. Confirm the exact database instead of assuming
`default`.

```sh
# Read-only audit: no project or payload rows are changed.
python -m scripts.cleanup_project_payloads \
  --uri http://127.0.0.1:19530 --database YOUR_DATABASE \
  --output project-payload-audit.json

# Only after all project writers are stopped and requests have drained:
python -m scripts.cleanup_project_payloads \
  --uri http://127.0.0.1:19530 --database YOUR_DATABASE \
  --apply --writers-quiesced --output project-payload-cleanup.json

# Verify before resuming writers.
python -m scripts.cleanup_project_payloads \
  --uri http://127.0.0.1:19530 --database YOUR_DATABASE \
  --output project-payload-after.json
```

The reconciler validates every inline project, registry reference and referenced payload,
then compares two complete snapshots before deleting any candidate. It preserves
all referenced generations, including version-1 references and a newly recreated
project that shares an older project's ID. Missing registries, invalid reference
versions, empty project IDs, malformed inline records, missing/invalid referenced
payloads, and transport errors abort before
deletion. Repair the identified project or restore its backup and audit again;
cleanup does not manufacture missing project data.

Deletes are bounded and idempotent. An interrupted apply may have deleted some
orphans; leave writers stopped and rerun the audit and apply commands. Durable
Milvus records identify the remaining work after either process or server
restart. No local report or in-memory UUID is required for recovery. A failed
apply report explicitly warns that some unreferenced rows may already be gone.
After success, require an empty `orphan_payload_ids` list, verify the unchanged
reference signature and readable projects, then resume writers. Keep the audit,
apply and verification reports with release evidence.

The command attempts both stdout and `--output` independently. A closed pipe or
other stdout failure does not prevent writing the report file and returns a
nonzero exit status. If the report file cannot be written, it also reports that
error on stderr and exits nonzero. When stdout succeeds, its JSON still describes
whether cleanup completed. Save any successfully delivered report rather than
interpreting a report-delivery failure as a failed deletion.
