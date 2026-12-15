{{/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */}}
{{/* SPDX-License-Identifier: Apache-2.0 */}}

{{- define "adaptive.name" -}}
{{- printf "%s-adaptive" .Release.Name | trunc 44 | trimSuffix "-" -}}
{{- end -}}
{{- define "adaptive.image" -}}
{{- required "image must name the application built from this checkout" .Values.image -}}
{{- end -}}
{{- define "adaptive.environment" -}}
{{- include "adaptive.validateStorage" . -}}
{{- if and .Values.multiEmbedding.enabled (not .Values.multiEmbedding.prerequisitesIncluded) -}}
{{- fail "Verify Nemotron caption and pyramidal CE1 support in your application image before setting multiEmbedding.prerequisitesIncluded=true." -}}
{{- end -}}
- name: GUNICORN_PORT
  value: "8888"
- name: GUNICORN_WORKERS
  value: "1"
- name: GUNICORN_TIMEOUT
  value: "120"
- name: VECTOR_DB_BACKEND
  value: {{ .Values.vectorDatabase.backend | quote }}
{{- if eq .Values.vectorDatabase.backend "lancedb" }}
- name: LANCEDB_URI
  value: {{ .Values.lancedb.uri | quote }}
{{- end }}
- name: ADAPTIVE_JOB_WORKERS
  value: {{ .Values.jobConcurrency | quote }}
- name: REFINEMENT_RUNNER_MODE
  value: openai_compatible
- name: ALLOWED_PIPELINES
  value: {{ ternary "cosmos_video_search_milvus,cosmos_pyramidal_video_search_milvus" "cosmos_video_search_milvus" .Values.multiEmbedding.enabled | quote }}
{{- if .Values.multiEmbedding.enabled }}
- {name: ADAPTIVE_MULTI_EMBEDDING_ENABLED, value: "true"}
- {name: CAPTION_EMBED_PROVIDER, value: nemotron3}
- {name: CAPTION_EMBED_MODEL, value: nvidia/Nemotron-3-Embed-8B-BF16}
- {name: CAPTION_EMBED_DIM, value: "4096"}
- {name: CAPTION_EMBED_ENDPOINT_PATH, value: /v2/embed}
- {name: CAPTION_EMBED_HEALTH_PATH, value: /health}
- {name: CAPTION_EMBED_REQUEST_FORMAT, value: cohere_v2}
- name: CAPTION_EMBED_NIM_URL
  value: {{ required "multiEmbedding.captionBaseUrl is required" .Values.multiEmbedding.captionBaseUrl | quote }}
- name: COSMOS_EMBED_NIM_URI
  value: {{ required "multiEmbedding.videoBaseUrl is required" .Values.multiEmbedding.videoBaseUrl | quote }}
{{- end }}
- name: REFINEMENT_MEDIA_K8S_NAMESPACE
  valueFrom:
    fieldRef:
      fieldPath: metadata.namespace
{{- if .Values.models.enabled }}
- name: ADAPTIVE_THINKING_BACKEND
  value: vllm
- name: ADAPTIVE_NATIVE_THINKING_BUDGET_ENABLED
  value: "true"
{{- $root := . }}
{{- range $prefix := list "REFINEMENT_PLANNER" "REFINEMENT_JUDGE" "ADAPTIVE_JUDGE" }}
- name: {{ $prefix }}_BASE_URL
  value: {{ printf "http://%s-text:8000/v1" (include "adaptive.name" $root) | quote }}
- name: {{ $prefix }}_MODEL
  value: {{ required "models.text.model is required" $root.Values.models.text.model | quote }}
{{- if ne $prefix "ADAPTIVE_JUDGE" }}
- name: {{ $prefix }}_REVISION
  value: {{ required "models.text.revision is required" $root.Values.models.text.revision | quote }}
{{- end }}
- name: {{ $prefix }}_API_KEY
  value: not-used
{{- end }}
- name: REFINEMENT_VLM_BASE_URL
  value: {{ printf "http://%s-evidence:8000/v1" (include "adaptive.name" .) | quote }}
- name: REFINEMENT_VLM_MODEL
  value: {{ required "models.evidence.model is required" .Values.models.evidence.model | quote }}
- name: REFINEMENT_VLM_REVISION
  value: {{ required "models.evidence.revision is required" .Values.models.evidence.revision | quote }}
- name: REFINEMENT_VLM_API_KEY
  value: not-used
{{- end }}
{{- range $key, $value := .Values.env }}
- name: {{ $key }}
  value: {{ $value | quote }}
{{- end }}
{{- end -}}

{{- define "adaptive.validateStorage" -}}
{{- if eq .Values.vectorDatabase.backend "lancedb" -}}
{{- if or (eq .Values.lancedb.uri "/") (has ".." (splitList "/" .Values.lancedb.uri)) (has "." (splitList "/" .Values.lancedb.uri)) (contains "//" .Values.lancedb.uri) (hasSuffix "/" .Values.lancedb.uri) -}}
{{- fail "lancedb.uri must name a dedicated local data directory without traversal" -}}
{{- end -}}
{{- $self := dict "app.kubernetes.io/instance" (include "adaptive.name" .) -}}
{{- $matchesSelf := true -}}
{{- range $key, $value := .Values.lancedb.baseApiPodLabels -}}
{{- if ne (get $self $key) $value -}}
{{- $matchesSelf = false -}}
{{- end -}}
{{- end -}}
{{- if $matchesSelf -}}
{{- fail "lancedb.baseApiPodLabels must select the existing base API, not this adaptive pod" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/* JSON Schema bounds individual strings; Helm validates their ordering. */}}
{{- define "adaptive.validateJudgeDepths" -}}
{{- $effective := mergeOverwrite (deepCopy .Values.defaults) .Values.env -}}
{{- range $settings := list .Values.defaults $effective -}}
{{- if gt (int $settings.ADAPTIVE_JUDGE_PER_ITERATION) (int $settings.ADAPTIVE_JUDGE_FINAL) -}}
{{- fail "ADAPTIVE_JUDGE_PER_ITERATION must be <= ADAPTIVE_JUDGE_FINAL (both 1..200)" -}}
{{- end -}}
{{- end -}}
{{- end -}}
