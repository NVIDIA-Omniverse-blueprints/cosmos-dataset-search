#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
export POSTGRES_HOST_AUTH_METHOD=trust
docker-entrypoint.sh postgres > /tmp/postgres-smoke.log 2>&1 &
server_pid=$!
trap 'kill -TERM "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
ready=false
for attempt in {1..90}; do
  if pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; then ready=true; break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then cat /tmp/postgres-smoke.log; exit 1; fi
  sleep 1
done
if [ "$ready" != true ]; then cat /tmp/postgres-smoke.log; exit 1; fi
psql -U postgres -v ON_ERROR_STOP=1 <<'SQL'
SELECT version();
SELECT extname, extversion FROM pg_extension WHERE extname = 'pg_textsearch';
CREATE TABLE security_smoke (id integer PRIMARY KEY, body text);
INSERT INTO security_smoke VALUES (1, 'postgres database search'), (2, 'video dataset search');
CREATE INDEX security_smoke_bm25 ON security_smoke USING bm25(body) WITH (text_config='english');
SELECT id, body <@> to_bm25query('postgres', 'security_smoke_bm25') AS distance FROM security_smoke ORDER BY distance LIMIT 1;
SQL
test "$(psql -U postgres -Atc "SELECT id FROM security_smoke ORDER BY body <@> to_bm25query('postgres', 'security_smoke_bm25') LIMIT 1")" = 1
pg_dump -U postgres -Fc postgres > /tmp/security-smoke.dump
createdb -U postgres security_restore
pg_restore -U postgres --exit-on-error -d security_restore /tmp/security-smoke.dump
test "$(psql -U postgres -d security_restore -Atc 'SELECT count(*) FROM security_smoke')" = 2
test "$(psql -U postgres -d security_restore -Atc "SELECT id FROM security_smoke ORDER BY body <@> to_bm25query('postgres', 'security_smoke_bm25') LIMIT 1")" = 1
echo 'PASS: startup, pg_textsearch, BM25 query, and dump/restore'
postgres --version
psql --version
gosu --version
dpkg-query -W postgresql-17 postgresql-client-17 openssl libssl3t64 openssl-provider-legacy libc6 perl util-linux libpcre2-8-0 libsqlite3-0 gzip
