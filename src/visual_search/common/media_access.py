# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Safe, ephemeral media URL resolution for search refinement.

Refinement snapshots contain durable media references, never credentials or
presigned URLs.  This module resolves one snapshot ``media`` mapping at the
last possible moment before a model call:

* canonical ``s3://`` references and credential sources are explicitly
  allowlisted;
* a named credential source is resolved from NVCF, local environment, or a
  Kubernetes Secret;
* a fresh Signature Version 4 HTTPS URL is returned in memory; and
* durable HTTPS references are rejected unless an operator explicitly
  allowlists their origin or path prefix.

The module intentionally has no logging or persistence hooks.  Callers must
also avoid placing the returned URL in logs, checkpoints, model outputs, or
exceptions because its query string contains temporary authorization.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import math
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Optional
from urllib.parse import unquote_to_bytes, urlsplit

import boto3
from botocore.client import BaseClient
from botocore.config import Config


DEFAULT_PRESIGNED_TTL_SECONDS: Final[int] = 3_600
MAX_PRESIGNED_TTL_SECONDS: Final[int] = 3_600
DEFAULT_MAX_INLINE_MEDIA_BYTES: Final[int] = 32 * 1024 * 1024
DEFAULT_AWS_REGION: Final[str] = "us-east-1"
DEFAULT_KUBERNETES_NAMESPACE: Final[str] = "default"
DEFAULT_MEDIA_PROBE_TIMEOUT_SECONDS: Final[float] = 10.0

NVCF_SECRETS_PATH_ENV: Final[str] = "NGC_SECRETS_FILE_PATH"
HTTPS_ALLOWLIST_ENV: Final[str] = "REFINEMENT_MEDIA_HTTPS_ALLOWLIST"
S3_ALLOWLIST_ENV: Final[str] = "REFINEMENT_MEDIA_S3_ALLOWLIST"
S3_COMPAT_BUCKETS_ENV: Final[str] = "REFINEMENT_MEDIA_S3_COMPAT_BUCKETS"
CREDENTIALS_ALLOWLIST_ENV: Final[str] = "REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST"
KUBERNETES_NAMESPACE_ENV: Final[str] = "REFINEMENT_MEDIA_K8S_NAMESPACE"

_S3_BUCKET_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9.-]*[a-z0-9]$")
_KUBERNETES_SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$"
)
_INVALID_PERCENT_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(r"%(?![0-9A-Fa-f]{2})")
_ARCHIVE_MIME_TYPES: Final[frozenset[str]] = frozenset(
    {
        "application/gzip",
        "application/x-gtar",
        "application/x-tar",
        "application/x-tgz",
        "application/zip",
    }
)
_ARCHIVE_SUFFIXES: Final[tuple[str, ...]] = (
    ".tar",
    ".tar.gz",
    ".tar.zst",
    ".tgz",
    ".zip",
)


class MediaAccessError(RuntimeError):
    """Base class for expected media-resolution failures.

    ``message`` is safe to expose through the refinement contract.  Provider
    exception text, credential values, object URLs, and signed URLs are
    deliberately not included.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class InvalidMediaDescriptorError(MediaAccessError, ValueError):
    """The frozen snapshot media mapping is missing or malformed."""

    def __init__(
        self,
        message: str = "The candidate media reference is invalid.",
    ) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_INVALID",
            message,
            retryable=False,
        )


class UnsupportedMediaSchemeError(MediaAccessError):
    """The media scheme is not enabled for remote refinement."""

    def __init__(self) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_SCHEME_UNSUPPORTED",
            (
                "The candidate media scheme is not supported. "
                "Use a canonical S3 reference or an explicitly allowlisted HTTPS URL."
            ),
            retryable=False,
        )


class MediaLocationNotAllowedError(MediaAccessError):
    """An otherwise valid media location is outside deployment policy."""

    def __init__(self) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_LOCATION_NOT_ALLOWED",
            "The candidate media location is not allowed by deployment policy.",
            retryable=False,
        )


class UnsupportedMediaSliceError(MediaAccessError):
    """The candidate requires byte-range extraction that is not implemented."""

    def __init__(self) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_SLICE_UNSUPPORTED",
            (
                "This candidate is stored as an archive byte range. "
                "Refinement requires an extracted media object."
            ),
            retryable=False,
        )


class MediaCredentialsUnavailableError(MediaAccessError):
    """The named storage credentials cannot currently be resolved."""

    def __init__(self, *, retryable: bool = False) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_CREDENTIALS_UNAVAILABLE",
            "Storage credentials for this candidate are unavailable.",
            retryable=retryable,
        )


class MediaAccessConfigurationError(MediaAccessError):
    """An operator-controlled media-access setting is malformed."""

    def __init__(self, message: str) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_CONFIGURATION_INVALID",
            message,
            retryable=False,
        )


class MediaPresignError(MediaAccessError):
    """S3 signing failed or did not produce a usable HTTPS URL."""

    def __init__(self, *, retryable: bool = True) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_URL_UNAVAILABLE",
            "A temporary HTTPS URL for the candidate could not be created.",
            retryable=retryable,
        )


class MediaInlineReadError(MediaAccessError):
    """The private object could not be loaded safely for inline transport."""

    def __init__(self, *, retryable: bool = True) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_INLINE_UNAVAILABLE",
            "The candidate video could not be loaded for hosted refinement.",
            retryable=retryable,
        )


class MediaTooLargeError(MediaAccessError):
    """The object exceeds the deployment's bounded in-memory transport limit."""

    def __init__(self, maximum_bytes: int) -> None:
        super().__init__(
            "REFINEMENT_MEDIA_TOO_LARGE",
            (
                "The candidate video exceeds the configured inline-media limit "
                f"of {maximum_bytes} bytes."
            ),
            retryable=False,
        )


@dataclass(frozen=True)
class ResolvedRefinementMedia:
    """Ephemeral model reference plus optional properties probed from its bytes."""

    reference: str = field(repr=False)
    duration_seconds: Optional[float] = None


@dataclass(frozen=True)
class S3ObjectLocation:
    """Validated S3 bucket and decoded object key."""

    bucket: str
    key: str


@dataclass(frozen=True)
class AwsStorageCredentials:
    """Explicit AWS credentials without a secret-bearing representation."""

    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    region: str = DEFAULT_AWS_REGION
    session_token: Optional[str] = field(default=None, repr=False)
    endpoint_url: Optional[str] = None

    def boto3_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments for an explicitly credentialed S3 client."""

        kwargs: dict[str, Any] = {
            "aws_access_key_id": self.access_key_id,
            "aws_secret_access_key": self.secret_access_key,
            "region_name": self.region,
        }
        if self.session_token:
            kwargs["aws_session_token"] = self.session_token
        if self.endpoint_url:
            kwargs["endpoint_url"] = self.endpoint_url
        return kwargs


@dataclass(frozen=True)
class _HttpsLocation:
    host: str
    port: int
    path: str


@dataclass(frozen=True)
class _S3AllowedLocation:
    bucket: str
    key_prefix: str


def _decode_uri_component(value: str) -> str:
    """Decode a URI component once, rejecting ambiguous or invalid encodings."""

    if _INVALID_PERCENT_ESCAPE_RE.search(value):
        raise InvalidMediaDescriptorError()
    try:
        decoded = unquote_to_bytes(value).decode("utf-8")
    except (UnicodeDecodeError, ValueError):
        raise InvalidMediaDescriptorError() from None
    if any(ord(character) < 32 or ord(character) == 127 for character in decoded):
        raise InvalidMediaDescriptorError()
    return decoded


def _configured_compat_buckets(environment: Mapping[str, str]) -> frozenset[str]:
    """Opt in only named underscore buckets on an S3-compatible endpoint."""
    names = frozenset(
        name.strip()
        for name in environment.get(S3_COMPAT_BUCKETS_ENV, "").split(",")
        if name.strip()
    )
    if any(
        "_" not in name
        or not 3 <= len(name) <= 63
        or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*[a-z0-9]", name)
        for name in names
    ):
        raise MediaAccessConfigurationError(
            f"{S3_COMPAT_BUCKETS_ENV} must contain explicit lowercase bucket names with underscores."
        )
    return names


def _require_compat_endpoint(location, credentials, compat_buckets):
    if location.bucket in compat_buckets and not credentials.endpoint_url:
        raise MediaAccessConfigurationError(
            "An S3-compatible bucket requires an explicit storage endpoint."
        )


def _validate_s3_bucket(
    bucket: str, compat_buckets: frozenset[str] = frozenset()
) -> str:
    """Validate current general-purpose S3 bucket naming rules."""

    if (
        not 3 <= len(bucket) <= 63
        or not (_S3_BUCKET_RE.fullmatch(bucket) or bucket in compat_buckets)
        or ".." in bucket
        or ".-" in bucket
        or "-." in bucket
        or bucket.startswith("xn--")
        or bucket.endswith("-s3alias")
        or bucket.endswith("--ol-s3")
    ):
        raise InvalidMediaDescriptorError()
    try:
        ipaddress.ip_address(bucket)
    except ValueError:
        return bucket
    raise InvalidMediaDescriptorError()


def _parse_s3_location(
    uri: str,
    *,
    require_key: bool,
    compat_buckets: frozenset[str] = frozenset(),
) -> S3ObjectLocation:
    if not isinstance(uri, str) or not uri or uri != uri.strip():
        raise InvalidMediaDescriptorError()
    if any(character.isspace() for character in uri) or "\\" in uri:
        raise InvalidMediaDescriptorError()
    # Empty queries/fragments are still non-canonical, so inspect the raw URI
    # in addition to the parsed values.
    if "?" in uri or "#" in uri:
        raise InvalidMediaDescriptorError(
            "The candidate S3 reference must not contain a query or fragment."
        )

    try:
        parsed = urlsplit(uri)
    except ValueError:
        raise InvalidMediaDescriptorError() from None
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise InvalidMediaDescriptorError(
            "The candidate must use a canonical s3://bucket/key reference."
        )

    # A canonical bucket authority contains only the bucket name: no port,
    # user information, case folding, or other URL authority syntax.
    try:
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise InvalidMediaDescriptorError() from None
    if hostname is None or port is not None or parsed.netloc != hostname:
        raise InvalidMediaDescriptorError()
    bucket = _validate_s3_bucket(hostname, compat_buckets)

    if not parsed.path.startswith("/"):
        raise InvalidMediaDescriptorError()
    encoded_key = parsed.path[1:]
    if require_key and not encoded_key:
        raise InvalidMediaDescriptorError(
            "The candidate S3 reference must identify an object."
        )
    key = _decode_uri_component(encoded_key)
    if require_key and not key:
        raise InvalidMediaDescriptorError(
            "The candidate S3 reference must identify an object."
        )
    if key.startswith("/") or any(part in {".", ".."} for part in key.split("/")):
        raise InvalidMediaDescriptorError()
    if len(key.encode("utf-8")) > 1_024:
        raise InvalidMediaDescriptorError()
    return S3ObjectLocation(bucket=bucket, key=key)


def parse_s3_uri(
    uri: str, *, compat_buckets: frozenset[str] = frozenset()
) -> S3ObjectLocation:
    """Parse and validate a canonical, unsigned ``s3://bucket/key`` URI."""

    return _parse_s3_location(uri, require_key=True, compat_buckets=compat_buckets)


def s3_get_object_parameters(
    uri: str, *, compat_buckets: frozenset[str] = frozenset()
) -> dict[str, str]:
    """Return boto3 ``get_object`` parameters for a canonical S3 URI."""

    location = parse_s3_uri(uri, compat_buckets=compat_buckets)
    return {"Bucket": location.bucket, "Key": location.key}


def _first_nonempty(
    values: Mapping[str, Any],
    names: tuple[str, ...],
) -> Optional[str]:
    for name in names:
        value = values.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _validate_endpoint_url(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise MediaAccessConfigurationError(
            "The configured S3 endpoint URL is invalid."
        ) from None
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or port is not None
        and not 1 <= port <= 65_535
    ):
        raise MediaAccessConfigurationError(
            "The configured S3 endpoint URL is invalid."
        )
    return value.rstrip("/")


def _credentials_from_mapping(
    values: Mapping[str, Any],
    *,
    access_key_names: tuple[str, ...],
    secret_key_names: tuple[str, ...],
    session_token_names: tuple[str, ...],
    region_names: tuple[str, ...],
    endpoint_names: tuple[str, ...],
) -> AwsStorageCredentials:
    access_key = _first_nonempty(values, access_key_names)
    secret_key = _first_nonempty(values, secret_key_names)
    if access_key is None or secret_key is None:
        raise MediaCredentialsUnavailableError()

    region = _first_nonempty(values, region_names) or DEFAULT_AWS_REGION
    session_token = _first_nonempty(values, session_token_names)
    endpoint_url = _validate_endpoint_url(_first_nonempty(values, endpoint_names))
    return AwsStorageCredentials(
        access_key_id=access_key,
        secret_access_key=secret_key,
        session_token=session_token,
        region=region,
        endpoint_url=endpoint_url,
    )


def _resolve_nvcf_credentials(
    secrets_path: str,
    environ: Mapping[str, str],
) -> AwsStorageCredentials:
    """Mirror the NVCF file manager, including its CVDS env override."""

    access_key = _first_nonempty(environ, ("CVDS_S3_ACCESS_KEY",))
    secret_key = _first_nonempty(environ, ("CVDS_S3_SECRET_KEY",))
    if access_key is not None and secret_key is not None:
        return _credentials_from_mapping(
            environ,
            access_key_names=("CVDS_S3_ACCESS_KEY",),
            secret_key_names=("CVDS_S3_SECRET_KEY",),
            session_token_names=("CVDS_S3_SESSION_TOKEN", "AWS_SESSION_TOKEN"),
            region_names=("AWS_REGION", "AWS_DEFAULT_REGION"),
            endpoint_names=("AWS_ENDPOINT_URL",),
        )

    try:
        with Path(secrets_path).open("r", encoding="utf-8") as secrets_file:
            raw_secrets = json.load(secrets_file)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise MediaCredentialsUnavailableError() from None
    if not isinstance(raw_secrets, Mapping):
        raise MediaCredentialsUnavailableError()

    return _credentials_from_mapping(
        raw_secrets,
        access_key_names=("CVDS_S3_ACCESS_KEY", "AWS_ACCESS_KEY_ID"),
        secret_key_names=("CVDS_S3_SECRET_KEY", "AWS_SECRET_ACCESS_KEY"),
        session_token_names=("CVDS_S3_SESSION_TOKEN", "AWS_SESSION_TOKEN"),
        region_names=("AWS_REGION", "AWS_DEFAULT_REGION"),
        endpoint_names=("AWS_ENDPOINT_URL",),
    )


def _decode_kubernetes_secret_data(secret_data: Any) -> dict[str, str]:
    if not isinstance(secret_data, Mapping):
        raise MediaCredentialsUnavailableError()
    decoded: dict[str, str] = {}
    try:
        for key, encoded_value in secret_data.items():
            if not isinstance(key, str) or not isinstance(encoded_value, str):
                raise MediaCredentialsUnavailableError()
            decoded[key] = base64.b64decode(
                encoded_value,
                validate=True,
            ).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        raise MediaCredentialsUnavailableError() from None
    return decoded


def _resolve_kubernetes_credentials(
    secret_name: str,
    *,
    namespace: str,
) -> AwsStorageCredentials:
    if (
        not secret_name
        or len(secret_name) > 253
        or not _KUBERNETES_SECRET_RE.fullmatch(secret_name)
        or not namespace
        or len(namespace) > 63
        or not _KUBERNETES_SECRET_RE.fullmatch(namespace)
    ):
        raise MediaAccessConfigurationError(
            "The configured Kubernetes storage credential reference is invalid."
        )

    try:
        from kubernetes import client, config

        config.load_incluster_config()
        api = client.CoreV1Api()
        secret = api.read_namespaced_secret(
            name=secret_name,
            namespace=namespace,
        )
        decoded = _decode_kubernetes_secret_data(secret.data)
    except MediaAccessError:
        raise
    except Exception:
        # Kubernetes client errors may include cluster details.  Keep those
        # internal and expose only the stable, safe refinement error.
        raise MediaCredentialsUnavailableError(retryable=True) from None

    return _credentials_from_mapping(
        decoded,
        access_key_names=("aws_access_key_id", "AWS_ACCESS_KEY_ID"),
        secret_key_names=("aws_secret_access_key", "AWS_SECRET_ACCESS_KEY"),
        session_token_names=("aws_session_token", "AWS_SESSION_TOKEN"),
        region_names=("aws_region", "AWS_REGION", "AWS_DEFAULT_REGION"),
        endpoint_names=("endpoint_url", "AWS_ENDPOINT_URL"),
    )


def resolve_storage_credentials(
    storage_secrets: Optional[str],
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> AwsStorageCredentials:
    """Resolve an existing collection's named storage credential source.

    Resolution order intentionally matches the search API:

    1. when ``NGC_SECRETS_FILE_PATH`` is configured, use NVCF credentials;
    2. the reserved name ``local-env`` reads explicit AWS environment values;
    3. every other non-empty name refers to a Kubernetes Secret.

    Ambient boto3 credential discovery is not used.  Requiring an explicit
    source avoids accidentally signing media with a broader instance role.
    """

    environment = os.environ if environ is None else environ
    nvcf_path = _first_nonempty(environment, (NVCF_SECRETS_PATH_ENV,))
    if nvcf_path is not None:
        return _resolve_nvcf_credentials(nvcf_path, environment)

    if storage_secrets == "local-env":
        return _credentials_from_mapping(
            environment,
            access_key_names=("AWS_ACCESS_KEY_ID",),
            secret_key_names=("AWS_SECRET_ACCESS_KEY",),
            session_token_names=("AWS_SESSION_TOKEN",),
            region_names=("AWS_REGION", "AWS_DEFAULT_REGION"),
            endpoint_names=("AWS_ENDPOINT_URL",),
        )
    if not isinstance(storage_secrets, str) or not storage_secrets.strip():
        raise MediaCredentialsUnavailableError()

    namespace = (
        _first_nonempty(environment, (KUBERNETES_NAMESPACE_ENV,))
        or DEFAULT_KUBERNETES_NAMESPACE
    )
    return _resolve_kubernetes_credentials(
        storage_secrets.strip(),
        namespace=namespace,
    )


def create_s3_client(credentials: AwsStorageCredentials) -> BaseClient:
    """Create an explicitly credentialed S3 client using Signature Version 4."""

    config = Config(
        region_name=credentials.region,
        signature_version="s3v4",
        retries={"max_attempts": 10},
        s3={"addressing_style": "path"},
    )
    return boto3.client(
        "s3",
        config=config,
        **credentials.boto3_kwargs(),
    )


def _validate_presigned_ttl(expires_in: int) -> int:
    if (
        not isinstance(expires_in, int)
        or isinstance(expires_in, bool)
        or not 1 <= expires_in <= MAX_PRESIGNED_TTL_SECONDS
    ):
        raise MediaAccessConfigurationError(
            "The media URL lifetime must be between 1 and 3600 seconds."
        )
    return expires_in


def _require_generated_https_url(url: Any) -> str:
    if not isinstance(url, str) or not url:
        raise MediaPresignError()
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise MediaPresignError() from None
    if (
        parsed.scheme != "https"
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or not parsed.query
        or port is not None
        and not 1 <= port <= 65_535
    ):
        raise MediaPresignError(retryable=False)
    return url


def presign_s3_get_url(
    uri: str,
    credentials: AwsStorageCredentials,
    *,
    expires_in: int = DEFAULT_PRESIGNED_TTL_SECONDS,
    compat_buckets: frozenset[str] = frozenset(),
) -> str:
    """Create a fresh SigV4 HTTPS GET URL without performing an S3 request."""

    params = s3_get_object_parameters(uri, compat_buckets=compat_buckets)
    ttl = _validate_presigned_ttl(expires_in)
    try:
        client = create_s3_client(credentials)
        url = client.generate_presigned_url(
            "get_object",
            Params=params,
            ExpiresIn=ttl,
        )
    except Exception:
        # A botocore exception can include request data.  Do not retain it as
        # an exception cause because callers may record tracebacks.
        raise MediaPresignError() from None
    return _require_generated_https_url(url)


def _parse_s3_allowlist(
    raw_value: str, compat_buckets: frozenset[str] = frozenset()
) -> tuple[_S3AllowedLocation, ...]:
    entries = [entry.strip() for entry in raw_value.split(",") if entry.strip()]
    if not entries:
        return ()

    allowed: list[_S3AllowedLocation] = []
    for entry in entries:
        try:
            location = _parse_s3_location(
                entry, require_key=False, compat_buckets=compat_buckets
            )
        except InvalidMediaDescriptorError:
            raise MediaAccessConfigurationError(
                (
                    f"{S3_ALLOWLIST_ENV} must contain comma-separated "
                    "canonical s3://bucket/prefix entries."
                )
            ) from None
        allowed.append(
            _S3AllowedLocation(
                bucket=location.bucket,
                key_prefix=location.key.rstrip("/"),
            )
        )
    return tuple(allowed)


def _s3_location_is_allowed(
    location: S3ObjectLocation,
    raw_allowlist: Optional[str],
    compat_buckets: frozenset[str] = frozenset(),
) -> bool:
    # Both an absent and an explicitly empty setting permit none. Refinement
    # workers handle untrusted durable job data, so an allow-all fallback is
    # not a safe deployment default.
    if raw_allowlist is None:
        return False
    for allowed in _parse_s3_allowlist(raw_allowlist, compat_buckets):
        if allowed.bucket != location.bucket:
            continue
        if not allowed.key_prefix:
            return True
        if location.key == allowed.key_prefix or location.key.startswith(
            f"{allowed.key_prefix}/"
        ):
            return True
    return False


def _storage_credentials_are_allowed(
    storage_secrets: Any,
    environment: Mapping[str, str],
) -> bool:
    """Return whether the job's credential source is deployment-approved."""

    if _first_nonempty(environment, (NVCF_SECRETS_PATH_ENV,)) is not None:
        source_name = "nvcf"
    elif isinstance(storage_secrets, str):
        source_name = storage_secrets.strip()
    else:
        source_name = ""

    raw_allowlist = environment.get(CREDENTIALS_ALLOWLIST_ENV)
    if raw_allowlist is None or not source_name:
        return False
    allowed_sources = {
        entry.strip() for entry in raw_allowlist.split(",") if entry.strip()
    }
    return source_name in allowed_sources


def _normalize_https_host(host: str) -> str:
    try:
        return host.rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError:
        raise InvalidMediaDescriptorError() from None


def _canonical_https_path(encoded_path: str) -> str:
    path = _decode_uri_component(encoded_path or "/")
    if "\\" in path or any(part in {".", ".."} for part in path.split("/")):
        raise InvalidMediaDescriptorError()
    return path if path.startswith("/") else f"/{path}"


def _parse_https_location(uri: str) -> _HttpsLocation:
    if not isinstance(uri, str) or not uri or uri != uri.strip():
        raise InvalidMediaDescriptorError()
    if any(character.isspace() for character in uri) or "\\" in uri:
        raise InvalidMediaDescriptorError()
    if "?" in uri or "#" in uri:
        raise InvalidMediaDescriptorError(
            "A durable HTTPS media reference must not contain a query or fragment."
        )
    try:
        parsed = urlsplit(uri)
        port = parsed.port
    except ValueError:
        raise InvalidMediaDescriptorError() from None
    if (
        parsed.scheme != "https"
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise InvalidMediaDescriptorError()
    return _HttpsLocation(
        host=_normalize_https_host(parsed.hostname),
        port=443 if port is None else port,
        path=_canonical_https_path(parsed.path),
    )


def _parse_https_allowlist(raw_value: str) -> tuple[_HttpsLocation, ...]:
    entries = [entry.strip() for entry in raw_value.split(",") if entry.strip()]
    if not entries:
        return ()
    try:
        return tuple(_parse_https_location(entry) for entry in entries)
    except InvalidMediaDescriptorError:
        raise MediaAccessConfigurationError(
            (
                f"{HTTPS_ALLOWLIST_ENV} must contain comma-separated "
                "HTTPS origins or path prefixes without queries or fragments."
            )
        ) from None


def _https_location_is_allowed(
    location: _HttpsLocation,
    raw_allowlist: Optional[str],
) -> bool:
    # HTTPS pass-through is off unless an operator explicitly configures it.
    if raw_allowlist is None:
        return False
    for allowed in _parse_https_allowlist(raw_allowlist):
        if location.host != allowed.host or location.port != allowed.port:
            continue
        allowed_path = allowed.path.rstrip("/")
        if not allowed_path:
            return True
        if location.path == allowed_path or location.path.startswith(
            f"{allowed_path}/"
        ):
            return True
    return False


def _has_unsupported_byte_range(media: Mapping[str, Any]) -> bool:
    offset = media.get("byte_offset")
    size = media.get("byte_size")
    for value in (offset, size):
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 0
        ):
            raise InvalidMediaDescriptorError(
                "Candidate media byte-range metadata is invalid."
            )
    return bool(offset or size)


def _looks_like_archive(media: Mapping[str, Any], uri: str) -> bool:
    mime_type = media.get("mime_type")
    if isinstance(mime_type, str) and mime_type.lower() in _ARCHIVE_MIME_TYPES:
        return True
    path = urlsplit(uri).path.lower()
    return path.endswith(_ARCHIVE_SUFFIXES)


def resolve_refinement_media_url(
    media: Mapping[str, Any],
    *,
    expires_in: int = DEFAULT_PRESIGNED_TTL_SECONDS,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve one frozen refinement ``media`` mapping to an in-memory URL.

    S3 is the only enabled scheme by default.  Operators may configure:

    ``REFINEMENT_MEDIA_S3_ALLOWLIST``
        Required comma-separated canonical S3 locations, such as
        ``s3://bucket/videos/,s3://another-bucket/``. Missing and empty values
        both deny all S3 objects.

    ``REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST``
        Required comma-separated credential source names. Kubernetes Secret
        names, ``local-env``, and ``nvcf`` must be approved explicitly.

    ``REFINEMENT_MEDIA_HTTPS_ALLOWLIST``
        Optional comma-separated HTTPS origins or path prefixes.  HTTPS
        pass-through is disabled when this setting is absent.

    The returned string must remain ephemeral.  For S3, every invocation
    creates a new SigV4 URL.  Allowlisted HTTPS references are already durable
    HTTPS URLs and are returned unchanged.

    Byte-range/archive candidates fail closed.  A presigned object URL alone
    cannot force a hosted VLM to send the required ``Range`` header, and
    silently giving it the complete tar object would inspect the wrong media.
    """

    if not isinstance(media, Mapping):
        raise InvalidMediaDescriptorError(
            "The candidate media descriptor must be an object."
        )
    uri = media.get("uri")
    if not isinstance(uri, str) or not uri:
        raise InvalidMediaDescriptorError(
            "The candidate does not have a usable media reference."
        )
    if _has_unsupported_byte_range(media) or _looks_like_archive(media, uri):
        raise UnsupportedMediaSliceError()

    environment = os.environ if environ is None else environ
    try:
        scheme = urlsplit(uri).scheme.lower()
    except ValueError:
        raise InvalidMediaDescriptorError() from None

    if scheme == "s3":
        compat_buckets = _configured_compat_buckets(environment)
        s3_location = parse_s3_uri(uri, compat_buckets=compat_buckets)
        if not _s3_location_is_allowed(
            s3_location,
            environment.get(S3_ALLOWLIST_ENV),
            compat_buckets,
        ):
            raise MediaLocationNotAllowedError()
        if not _storage_credentials_are_allowed(
            media.get("storage_secrets"),
            environment,
        ):
            raise MediaLocationNotAllowedError()
        credentials = resolve_storage_credentials(
            media.get("storage_secrets"),
            environ=environment,
        )
        _require_compat_endpoint(s3_location, credentials, compat_buckets)
        return presign_s3_get_url(
            uri,
            credentials,
            expires_in=expires_in,
            compat_buckets=compat_buckets,
        )

    if scheme == "https":
        https_location = _parse_https_location(uri)
        if not _https_location_is_allowed(
            https_location,
            environment.get(HTTPS_ALLOWLIST_ENV),
        ):
            raise MediaLocationNotAllowedError()
        return uri

    raise UnsupportedMediaSchemeError()


def _read_refinement_media_payload(
    media: Mapping[str, Any],
    *,
    maximum_bytes: int = DEFAULT_MAX_INLINE_MEDIA_BYTES,
    environ: Optional[Mapping[str, str]] = None,
) -> bytes:
    """Load one private S3 MP4 into bounded memory.

    Some hosted VLM downloaders do not preserve the method or query string of
    an S3 SigV4 URL. This transport is an operator-selected fallback for those
    deployments. It reads the object sequentially into memory, rejects objects
    above ``maximum_bytes``, and never writes video bytes to disk.
    """

    if (
        not isinstance(maximum_bytes, int)
        or isinstance(maximum_bytes, bool)
        or maximum_bytes < 1
    ):
        raise MediaAccessConfigurationError(
            "The inline-media byte limit must be a positive integer."
        )
    if not isinstance(media, Mapping):
        raise InvalidMediaDescriptorError(
            "The candidate media descriptor must be an object."
        )
    uri = media.get("uri")
    if not isinstance(uri, str) or not uri:
        raise InvalidMediaDescriptorError(
            "The candidate does not have a usable media reference."
        )
    if _has_unsupported_byte_range(media) or _looks_like_archive(media, uri):
        raise UnsupportedMediaSliceError()

    mime_type = media.get("mime_type")
    if not isinstance(mime_type, str) or mime_type.lower() != "video/mp4":
        raise InvalidMediaDescriptorError(
            "Inline hosted refinement currently supports MP4 video only."
        )

    environment = os.environ if environ is None else environ
    compat_buckets = _configured_compat_buckets(environment)
    location = parse_s3_uri(uri, compat_buckets=compat_buckets)
    if not _s3_location_is_allowed(
        location,
        environment.get(S3_ALLOWLIST_ENV),
        compat_buckets,
    ):
        raise MediaLocationNotAllowedError()
    if not _storage_credentials_are_allowed(
        media.get("storage_secrets"),
        environment,
    ):
        raise MediaLocationNotAllowedError()
    credentials = resolve_storage_credentials(
        media.get("storage_secrets"),
        environ=environment,
    )

    _require_compat_endpoint(location, credentials, compat_buckets)
    body = None
    try:
        response = create_s3_client(credentials).get_object(
            Bucket=location.bucket,
            Key=location.key,
        )
        body = response.get("Body")
        content_length = response.get("ContentLength")
        if (
            isinstance(content_length, int)
            and not isinstance(content_length, bool)
            and content_length > maximum_bytes
        ):
            raise MediaTooLargeError(maximum_bytes)
        if body is None or not hasattr(body, "read"):
            raise MediaInlineReadError()
        payload = body.read(maximum_bytes + 1)
        if not isinstance(payload, bytes):
            raise MediaInlineReadError()
        if len(payload) > maximum_bytes:
            raise MediaTooLargeError(maximum_bytes)
        if not payload:
            raise MediaInlineReadError(retryable=False)
    except MediaAccessError:
        raise
    except Exception:
        raise MediaInlineReadError() from None
    finally:
        if body is not None and hasattr(body, "close"):
            try:
                body.close()
            except Exception:
                pass

    return payload


def _probe_mp4_duration_seconds(
    payload: bytes,
    *,
    timeout_seconds: float = DEFAULT_MEDIA_PROBE_TIMEOUT_SECONDS,
) -> Optional[float]:
    """Return an MP4 duration from ffprobe without writing media to disk."""

    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                "pipe:0",
            ],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    try:
        duration = float(completed.stdout.decode("ascii").strip())
    except (UnicodeDecodeError, ValueError):
        return None
    if not math.isfinite(duration) or duration <= 0:
        return None
    return duration


def resolve_refinement_media_data(
    media: Mapping[str, Any],
    *,
    maximum_bytes: int = DEFAULT_MAX_INLINE_MEDIA_BYTES,
    environ: Optional[Mapping[str, str]] = None,
    probe_duration: bool = False,
) -> ResolvedRefinementMedia:
    """Resolve a private S3 MP4 to a data URL and optionally probe its duration."""

    payload = _read_refinement_media_payload(
        media,
        maximum_bytes=maximum_bytes,
        environ=environ,
    )
    duration_seconds = _probe_mp4_duration_seconds(payload) if probe_duration else None
    encoded = base64.b64encode(payload).decode("ascii")
    return ResolvedRefinementMedia(
        reference=f"data:video/mp4;base64,{encoded}",
        duration_seconds=duration_seconds,
    )


def read_refinement_media_payload(
    media: Mapping[str, Any],
    *,
    maximum_bytes: int = DEFAULT_MAX_INLINE_MEDIA_BYTES,
) -> bytes:
    """Read an allowlisted MP4 for an ephemeral multi-camera rendering job."""

    return _read_refinement_media_payload(media, maximum_bytes=maximum_bytes)


def resolve_refinement_media_data_url(
    media: Mapping[str, Any],
    *,
    maximum_bytes: int = DEFAULT_MAX_INLINE_MEDIA_BYTES,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Load one private S3 MP4 into a bounded, ephemeral base64 data URL."""

    return resolve_refinement_media_data(
        media,
        maximum_bytes=maximum_bytes,
        environ=environ,
    ).reference


__all__ = [
    "AwsStorageCredentials",
    "CREDENTIALS_ALLOWLIST_ENV",
    "DEFAULT_MAX_INLINE_MEDIA_BYTES",
    "DEFAULT_PRESIGNED_TTL_SECONDS",
    "HTTPS_ALLOWLIST_ENV",
    "InvalidMediaDescriptorError",
    "KUBERNETES_NAMESPACE_ENV",
    "MediaAccessConfigurationError",
    "MediaAccessError",
    "MediaCredentialsUnavailableError",
    "MediaInlineReadError",
    "MediaLocationNotAllowedError",
    "MediaPresignError",
    "MediaTooLargeError",
    "NVCF_SECRETS_PATH_ENV",
    "S3_ALLOWLIST_ENV",
    "ResolvedRefinementMedia",
    "S3ObjectLocation",
    "UnsupportedMediaSchemeError",
    "UnsupportedMediaSliceError",
    "create_s3_client",
    "parse_s3_uri",
    "presign_s3_get_url",
    "read_refinement_media_payload",
    "resolve_refinement_media_data",
    "resolve_refinement_media_data_url",
    "resolve_refinement_media_url",
    "resolve_storage_credentials",
    "s3_get_object_parameters",
]
