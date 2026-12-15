{{/*
SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/}}

{{/*
Copyright NVIDIA, Inc. All Rights Reserved.
SPDX-License-Identifier: APACHE-2.0
*/}}

{{/*
nim.common.v1.nimCache specifies the path to the model cache
*/}}
{{- define "nim.common.v1.nimCache" -}}
{{- if .Values.nim -}}
{{ .Values.nim.nimCache | default "" }}
{{- else -}}
""
{{- end -}}
{{- end -}}

{{/*
nim.common.v1.nimCacheSubPath specifies a subDir to mount for the model cache path to be accurate
*/}}
{{- define "nim.common.v1.nimCacheSubPath" -}}
{{- if .Values.nim -}}
{{ .Values.nim.nimCacheSubPath | default "" }}
{{- else -}}
""
{{- end -}}
{{- end -}}

{{/*
nim.common.v1.ngcAPISecret specifies the path to the model cache
*/}}
{{- define "nim.common.v1.ngcAPISecret" -}}
{{- if .Values.nim -}}
{{ .Values.nim.ngcAPISecret | default "" }}
{{- else -}}
""
{{- end -}}
{{- end -}}

{{/*
nim.common.v1.ngcAPIEnvName specifies the environment variable name that the container expects for NGC CLI/SDK
*/}}
{{- define "nim.common.v1.ngcAPIEnvName" -}}
{{- if .Values.nim -}}
{{ .Values.nim.ngcAPIEnvName | default "NGC_API_KEY" }}
{{- else -}}
""
{{- end -}}
{{- end -}}


{{/*
nim.common.v1.env generates an env var array out of a dict or array of supported values
*/}}

{{- define "nim.common.v1.env" -}}
{{- if $.Values.env -}}
{{- toYaml $.Values.env -}}
{{- else -}}
{{- range $k, $v := $.Values.envVars }}
- name: {{ $k }}
  value: {{ $v | quote }}
{{- end }}
{{- range $k, $v := $.Values.ingress_endpoint }}
- name: ingress_{{ $k }}
  value: {{ $v | quote }}
{{- end }}
{{- range $k, $v := $.Values.egress_endpoint}}
- name: egress_{{ $k }}
  value: {{ $v | quote }}
{{- end }}
{{- range $k, $v := $.Values.params }}
- name: {{ $k }}
  value: {{ $v | quote }}
{{- end }}
{{- end -}}
{{- end -}}

{{/*
nim.common.v1.jsonLogging specifies the path to the model cache
*/}}
{{- define "nim.common.v1.jsonLogging" -}}
{{- if .Values.nim -}}
{{- if .Values.nim.jsonLogging -}}
1
{{- else -}}
0
{{- end -}}
{{- else -}}
0
{{- end -}}
{{- end -}}

{{/*
nim.common.v1.logLevel sets a log level environment variable
*/}}
{{- define "nim.common.v1.logLevel" -}}
{{- if .Values.nim -}}
{{ .Values.nim.logLevel | default "INFO" }}
{{- else -}}
"INFO"
{{- end -}}
{{- end -}}

{{/*
nim.common.v1.ngcAPIKey allows an actual secret used on CLI or in securely stored file
*/}}
{{- define "nim.common.v1.ngcAPIKey" -}}
{{- if .Values.nim -}}
{{ .Values.nim.ngcAPIKey | default "" }}
{{- else -}}
""
{{- end -}}
{{- end -}}
