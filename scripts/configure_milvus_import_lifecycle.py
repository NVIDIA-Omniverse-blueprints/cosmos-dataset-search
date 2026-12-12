# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan or explicitly install expiration for CVDS staging without replacing other rules."""

import argparse
import copy
import json
from datetime import date, datetime

import boto3
from botocore.exceptions import ClientError

RULE_ID = "CVDSImportStaging"
PREFIX = "cvds-imports/"


def lifecycle_configuration(existing, expiration_days, abort_after_days):
    """Preserve unrelated rules and change only this tool's staging-prefix rule."""
    if expiration_days <= 0 or abort_after_days <= 0:
        raise ValueError("Expiration and multipart-abort days must be positive")
    rules = copy.deepcopy(existing.get("Rules", []))
    replacement = {
        "ID": RULE_ID,
        "Status": "Enabled",
        "Filter": {"Prefix": PREFIX},
        "Expiration": {"Days": expiration_days},
        "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": abort_after_days},
    }
    matches = [index for index, rule in enumerate(rules) if rule.get("ID") == RULE_ID]
    if len(matches) > 1:
        raise ValueError("Multiple staging rules have the same ID; inspect them first")
    if matches:
        index = matches[0]
        if rules[index].get("Filter") != {"Prefix": PREFIX}:
            raise ValueError(
                "Existing CVDSImportStaging rule has another scope; refusing to replace it"
            )
        # Retain additional operator controls, such as noncurrent-version expiry.
        rules[index].update(replacement)
    else:
        rules.append(replacement)
    if len(rules) > 1000:
        raise ValueError("Bucket lifecycle already has the maximum number of rules")
    return {"Rules": rules}


def configure(client, bucket, expiration_days, abort_after_days=1, *, apply=False):
    try:
        existing = client.get_bucket_lifecycle_configuration(Bucket=bucket)
    except ClientError as error:
        if (
            error.response.get("Error", {}).get("Code")
            != "NoSuchLifecycleConfiguration"
        ):
            raise
        existing = {}
    configuration = lifecycle_configuration(existing, expiration_days, abort_after_days)
    changed = configuration["Rules"] != existing.get("Rules", [])
    if apply and changed:
        options = {}
        # Preserve the bucket-wide transition setting returned by S3 as well.
        if "TransitionDefaultMinimumObjectSize" in existing:
            options["TransitionDefaultMinimumObjectSize"] = existing[
                "TransitionDefaultMinimumObjectSize"
            ]
        client.put_bucket_lifecycle_configuration(
            Bucket=bucket, LifecycleConfiguration=configuration, **options
        )
    return {
        "changed": changed,
        "applied": bool(apply and changed),
        "configuration": configuration,
    }


def _json_timestamp(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument(
        "--expiration-days",
        type=int,
        required=True,
        help="Must exceed the longest import plus retry/diagnosis window",
    )
    parser.add_argument("--abort-after-days", type=int, default=1)
    parser.add_argument("--endpoint-url", help="Operator-owned S3-compatible endpoint")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Install the displayed plan; default is read-only",
    )
    args = parser.parse_args(argv)
    if args.expiration_days <= 0 or args.abort_after_days <= 0:
        parser.error("Expiration and multipart-abort days must be positive")
    client = boto3.client("s3", endpoint_url=args.endpoint_url)
    print(
        json.dumps(
            configure(
                client,
                args.bucket,
                args.expiration_days,
                args.abort_after_days,
                apply=args.apply,
            ),
            indent=2,
            default=_json_timestamp,
        )
    )


if __name__ == "__main__":
    main()
