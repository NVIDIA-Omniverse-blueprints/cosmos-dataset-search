# Astra through the OpenAI API

Customers supply their own authorized OpenAI API project key. No employee
credential or internal gateway is required. Generation remains a separate Cosmos vLLM-Omni service.

For each selected role (`REFINEMENT_PLANNER`, `REFINEMENT_VLM`,
`REFINEMENT_JUDGE`, `ADAPTIVE_JUDGE`), configure:

| Suffix | Value |
|---|---|
| `_BASE_URL` | `https://api.openai.com/v1` |
| `_MODEL` | `gpt-6-astra` |
| `_API_KEY` | Customer's authorized OpenAI API key, supplied through private configuration or a Secret |

Use `REFINEMENT_RUNNER_MODE=openai_compatible` with explicit role model settings.
Disable the optional local-model overlay when selecting external providers;
it deliberately wires the Cosmos/Qwen local endpoints.

`ADAPTIVE_REASONING_EFFORT` accepts `low`, `medium`, `high`, `xhigh`, or `max`
and defaults to `high`. `ADAPTIVE_ASTRA_MAX_COMPLETION_TOKENS` defaults to 32768.
The Astra adapter validates and applies reasoning effort; Cosmos/Qwen retain
the adaptive thinking settings and do not receive an unsupported Astra effort field.
The old `ADAPTIVE_ASTRA_REASONING_EFFORT` name remains a fallback when the new
variable is absent. The new name takes precedence. Token caps apply only to Astra. These settings are included in evaluation cache identity.
The scoped packages default scoring timeouts to 3720 seconds and honor overrides.
Video evidence uses timestamped JPEG frames and validates the returned structured
evidence against the original schema. Direct and gateway Astra IDs use this same
transport. No supported local Astra weights/container have been established.


The known Astra model ID is recognized automatically. If an authorized endpoint
uses an alias, explicitly select `astra` for the corresponding
`ADAPTIVE_PLANNER_PROVIDER`, `ADAPTIVE_VISUAL_PROVIDER`,
`ADAPTIVE_RERANKER_PROVIDER`, or `ADAPTIVE_JUDGE_PROVIDER`. Provider selection
changes the request format; it does not grant model access or choose an endpoint.

## Bounded direct-access check

This optional tool requires the full source checkout, its application Python
dependencies, and ffmpeg/ffprobe. It is not included in the deployment bundle.
Run from the full repository root in that Python environment:

```sh
export OPENAI_API_KEY_FILE=/secure/outside-git/openai-key
python -m scripts.evals.adaptive_retrieval.astra_smoke \
  --output /data/astra-smoke.json
```

The command defaults to `https://api.openai.com/v1`, model `gpt-6-astra`, one
synthetic clip, two low-detail frames, medium reasoning, a 4096-token completion
cap, a 120-second timeout and no retries. Use `--video /data/clip.mp4` to select
one permitted local clip. Credentials and response content are not written to
the receipt. This verifies access and the evidence schema, not full-query
quality or every scoring role. It consumes the customer's API allowance.

Verify access with the API project that will serve the installation. Mocked
request tests verify production/report request equivalence for identical Astra
settings; they do not establish account entitlement or successful live inference.
Bundle-only operators can configure Astra and run the installation acceptance
command; this exercises full queries and consumes more API allowance than the
bounded access check above.
