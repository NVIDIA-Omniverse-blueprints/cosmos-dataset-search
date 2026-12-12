# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Export the mounted CDS API schema without starting downstream services."""

import argparse
import asyncio
import json
import os
from pathlib import Path

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "docs/api_reference/openapi_schema_cds.json"
)


async def generate_schema() -> dict:
    # Schema export must not send usage telemetry or require a running server.
    os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "false"

    import httpx

    from src.visual_search.main import app

    # ASGITransport does not enter the app lifespan, which starts the pipelines.
    # Request the mounted API so FastAPI includes the actual /v1 server prefix.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        response = await client.get("/v1/openapi.json")
        response.raise_for_status()
        return response.json()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the saved schema differs from the API",
    )
    args = parser.parse_args(argv)
    schema = asyncio.run(generate_schema())
    if args.check:
        if not args.output.exists() or json.loads(args.output.read_text()) != schema:
            print(f"OpenAPI schema is out of date: {args.output}")
            print("Regenerate with: python -m scripts.export_openapi")
            return 1
        print(f"OpenAPI schema matches the API: {args.output}")
        return 0
    args.output.write_text(json.dumps(schema, indent=4) + "\n", encoding="utf-8")
    print(f"Exported OpenAPI {schema['info']['version']} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
