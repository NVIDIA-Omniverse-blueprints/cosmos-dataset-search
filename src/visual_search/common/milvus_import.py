# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copy caller-owned Parquet into the object store Milvus actually imports from."""

from __future__ import annotations

import io
import os
from contextlib import ExitStack, contextmanager
from uuid import uuid4

import s3fs
from botocore.exceptions import BotoCoreError, ClientError

from src.visual_search.common.remote_fetch import FetchPolicyError, validate_s3_paths
from src.visual_search.common.s3_import import open_s3_import
from src.visual_search.logger import logger


class ImportStagingError(Exception):
    def __init__(self, message, status_code=502):
        super().__init__(message)
        self.status_code = status_code


class _StagedReadStream(io.RawIOBase):
    """Translate storage failures without catching errors from Parquet decoding."""

    def __init__(self, stream):
        self._stream = stream

    def _call(self, operation, *args):
        try:
            return getattr(self._stream, operation)(*args)
        except (OSError, BotoCoreError, ClientError) as exc:
            raise ImportStagingError("Unable to read staged Parquet.") from exc

    def readable(self):
        return self._call("readable")

    def seekable(self):
        return self._call("seekable")

    def read(self, size=-1):
        return self._call("read", size)

    def readinto(self, buffer):
        return self._call("readinto", buffer)

    def seek(self, offset, whence=io.SEEK_SET):
        return self._call("seek", offset, whence)

    def tell(self):
        return self._call("tell")

    def close(self):
        try:
            if not self.closed:
                self._call("close")
        finally:
            super().close()


def _source_error(error):
    if isinstance(error, FileNotFoundError):
        return ImportStagingError("Source Parquet file not found.", 404)
    if isinstance(error, PermissionError):
        return ImportStagingError("Source Parquet access was denied.", 403)
    return ImportStagingError("Unable to read source Parquet.")


class _SourceReadStream(_StagedReadStream):
    def _call(self, operation, *args):
        try:
            return getattr(self._stream, operation)(*args)
        except (OSError, BotoCoreError, ClientError) as exc:
            raise _source_error(exc) from exc


class MilvusImportStaging:
    """A batch of unique, immutable-by-convention import objects.

    Source credentials are used only for guarded reads. The destination and its
    credentials come exclusively from the operator environment. Keep successful
    submissions (including ambiguous RPC failures) until the bucket lifecycle
    policy expires them: Milvus reads files asynchronously after the API returns.
    """

    def __init__(self):
        self.bucket = os.getenv("CDS_MILVUS_IMPORT_BUCKET", "")
        try:
            validate_s3_paths([f"s3://{self.bucket}/cvds-imports/config.parquet"])
            self.max_bytes = int(
                os.getenv("CDS_MILVUS_IMPORT_MAX_BYTES", str(8 * 1024**3))
            )
            if self.max_bytes <= 0:
                raise ValueError
        except ValueError as exc:
            raise ImportStagingError(
                "Milvus import storage is not configured: set CDS_MILVUS_IMPORT_BUCKET "
                "to the Milvus storage bucket and a positive CDS_MILVUS_IMPORT_MAX_BYTES.",
                503,
            ) from exc
        endpoint = os.getenv("CDS_MILVUS_IMPORT_ENDPOINT") or None
        key = os.getenv("CDS_MILVUS_IMPORT_ACCESS_KEY") or None
        secret = os.getenv("CDS_MILVUS_IMPORT_SECRET_KEY") or None
        if bool(key) != bool(secret):
            raise ImportStagingError("Milvus import credentials are incomplete.", 503)
        # No caller input enters these options. Omitted credentials use the
        # server's normal AWS credential chain (including IRSA/session tokens).
        self.fs = s3fs.S3FileSystem(
            key=key,
            secret=secret,
            token=os.getenv("CDS_MILVUS_IMPORT_SESSION_TOKEN") or None,
            client_kwargs={"endpoint_url": endpoint} if endpoint else {},
            config_kwargs={"s3": {"addressing_style": "path"}},
            skip_instance_cache=True,
        )
        self.paths = []
        self.retain = False

    def copy(self, source_paths, source_options):
        """Stream without whole-file RAM buffering; multipart writes abort on error."""
        validate_s3_paths(source_paths)
        for source_path in source_paths:
            destination = f"s3://{self.bucket}/cvds-imports/{uuid4().hex}.parquet"
            self.paths.append(destination)
            try:
                with self.open_source(source_path, source_options) as source:
                    target = self.fs.open(destination, "wb", autocommit=False)
                    try:
                        with target:
                            size = 0
                            while chunk := source.read(8 * 1024**2):
                                size += len(chunk)
                                if size > self.max_bytes:
                                    raise ImportStagingError(
                                        "Parquet exceeds CDS_MILVUS_IMPORT_MAX_BYTES.",
                                        413,
                                    )
                                target.write(chunk)
                        target.commit()
                    except BaseException:
                        target.discard()
                        raise
            except FetchPolicyError:
                raise
            except (OSError, BotoCoreError, ClientError) as exc:
                raise ImportStagingError(
                    "Unable to stage Parquet for Milvus import."
                ) from exc
        return self.paths

    @contextmanager
    def open_source(self, path, storage_options):
        """Check source size and classify only source operations as caller errors.

        Do not catch errors thrown by the caller at yield: a destination failure
        while copying must remain a server error even if its type is PermissionError.
        """
        contexts = ExitStack()
        try:
            source = contexts.enter_context(open_s3_import(path, storage_options))
        except (OSError, BotoCoreError, ClientError) as exc:
            contexts.close()
            raise _source_error(exc) from exc
        try:
            with _SourceReadStream(source) as guarded:
                guarded.seek(0, io.SEEK_END)
                if guarded.tell() > self.max_bytes:
                    raise ImportStagingError(
                        "Parquet exceeds CDS_MILVUS_IMPORT_MAX_BYTES.", 413
                    )
                guarded.seek(0)
                yield guarded
        finally:
            try:
                contexts.close()
            except (OSError, BotoCoreError, ClientError) as exc:
                raise _source_error(exc) from exc

    @contextmanager
    def open(self, path, _storage_options):
        """Validators read the exact destination object later supplied to Milvus."""
        if path not in self.paths:
            raise ValueError("Not a staged import object")
        try:
            stream = self.fs.open(path, "rb")
        except (OSError, BotoCoreError, ClientError) as exc:
            raise ImportStagingError("Unable to read staged Parquet.") from exc
        with _StagedReadStream(stream) as guarded:
            yield guarded

    def cleanup(self):
        if not self.retain:
            for path in self.paths:
                try:
                    self.fs.rm(path)
                except FileNotFoundError:
                    pass
                except Exception as exc:
                    # Never log storage exceptions: they may contain credentials.
                    logger.warning(
                        "Import staging cleanup failed (%s)", type(exc).__name__
                    )
