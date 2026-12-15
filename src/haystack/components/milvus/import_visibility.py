# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Confirm imported segments are loaded before exposing a completed job."""

import logging
import math
import re
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

import grpc
from pymilvus import BulkInsertState, MilvusException, utility
from pymilvus.client.types import LoadState
from pymilvus.exceptions import ErrorCode
from pymilvus.grpc_gen import common_pb2

logger = logging.getLogger(__name__)


class ImportVisibility:
    """Bounded, process-local success receipts; failed checks are not cached.

    A receipt means the imported segments were loaded at least once. It does not
    reload a collection an operator later releases. After a worker restart or
    cache eviction, a loaded collection is safely refreshed again; an unloaded
    or deleted historical collection stays unloaded.
    """

    MAX_RECEIPTS = 1024
    REFRESH_BUDGET = 5
    LEGACY_TRANSIENT_CODES = {
        common_pb2.RateLimit,
        common_pb2.NotReadyServe,
        common_pb2.NotReadyCoordActivating,
    }

    def __init__(self, client):
        self.client = client
        self._receipts = OrderedDict()
        self._lock = threading.Lock()
        self._last_collection = None

    @staticmethod
    def _result(state, detail, *, failed=False):
        return SimpleNamespace(
            task_id=state.task_id,
            state=(
                BulkInsertState.ImportFailed
                if failed
                else BulkInsertState.ImportPersisted
            ),
            state_name=detail,
            failed_reason=detail if failed else "",
            progress=99,
            collection_name=state.collection_name,
            files=getattr(state, "files", []),
        )

    @staticmethod
    def _wrapped_legacy_transient(error):
        # SDK retry wrapping drops the legacy compatible code. Its logging
        # decorator can then replace __cause__ with the wrapper itself, while
        # __context__ still retains the original status. Follow only matching
        # retry wrappers, not unrelated exceptions from an earlier operation.
        pending, seen = [error], set()
        while pending and len(seen) < 8:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if not isinstance(current, MilvusException) or current.code != 0:
                continue
            if current.compatible_code in ImportVisibility.LEGACY_TRANSIENT_CODES:
                return True
            if current.compatible_code != common_pb2.UnexpectedError:
                continue
            wrapper = re.match(
                r"^\[(?:get_load_state|load_collection|wait_for_loading_collection|"
                r"get_loading_progress|list_partitions)\] Retry timeout: \d+(?:\.\d+)?s, message=",
                current.message,
            )
            if wrapper:
                for original in (current.__cause__, current.__context__):
                    if (
                        isinstance(original, MilvusException)
                        and original.message == current.message[wrapper.end() :]
                    ):
                        pending.append(original)
        return False

    @staticmethod
    def _is_transient(error, collection):
        # SDK 2.6.2 can wrap an exhausted gRPC retry with the bound code
        # method instead of its return value. Do not confuse gRPC enums with
        # the unrelated integer Milvus error codes.
        code = getattr(error, "code", None)
        code = code() if callable(code) else code
        if code in (
            grpc.StatusCode.DEADLINE_EXCEEDED,
            grpc.StatusCode.UNAVAILABLE,
            ErrorCode.RATE_LIMIT,
            2,  # Milvus ErrServiceUnavailable; absent from SDK ErrorCode.
        ) or (
            code in (ErrorCode.SUCCESS, ErrorCode.UNEXPECTED_ERROR)
            and getattr(error, "compatible_code", None)
            in ImportVisibility.LEGACY_TRANSIENT_CODES
        ):
            return True
        if isinstance(error, MilvusException) and code == ErrorCode.SUCCESS:
            return ImportVisibility._wrapped_legacy_transient(error)
        if not isinstance(error, MilvusException) or code != ErrorCode.UNEXPECTED_ERROR:
            return False
        # The native refresh-progress deadline uses generic code 1. Match
        # only its exact message, after recognized SDK wrappers: "Retry
        # timeout" by itself also wraps permanent server failures.
        message = re.sub(
            r"^(?:\[(?:load_collection|wait_for_loading_collection|get_load_state|"
            r"get_loading_progress|list_partitions)\] "
            r"Retry timeout: \d+(?:\.\d+)?s, message=)*",
            "",
            error.message,
        )
        return (
            message == f"wait for loading collection timeout, collection: {collection}"
            or re.match(r"^service not ready(?:$|[\[:])", message) is not None
        )

    def _partitions_loaded(self, collection, states, deadline):
        # Legacy gRPC may provide the import target; Milvus 2.6 REST does not.
        # With no trustworthy target, require all partitions to be loaded rather
        # than assume Loaded at collection scope proves every partition ready.
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        partitions = {getattr(state, "partition_name", "") for state in states}
        if "" in partitions:
            partitions = self.client.list_partitions(
                collection_name=collection,
                timeout=max(1, math.ceil(remaining)),
            )
        remaining = deadline - time.monotonic()
        return (
            bool(partitions)
            and remaining > 0
            and utility.load_state(
                collection_name=collection,
                partition_names=sorted(partitions),
                using=self.client._using,
                timeout=max(1, math.ceil(remaining)),
            )
            == LoadState.Loaded
        )

    def confirm(self, states):
        results = list(states)
        groups = {}
        with self._lock:
            for index, state in enumerate(results):
                if state.state != BulkInsertState.ImportCompleted:
                    continue
                key = (state.task_id, state.collection_name)
                if key in self._receipts:
                    self._receipts.move_to_end(key)
                else:
                    groups.setdefault(state.collection_name, []).append(index)
            collections = list(groups)
            if self._last_collection in groups:
                start = collections.index(self._last_collection) + 1
                collections = collections[start:] + collections[:start]

        # Share one refresh for jobs observed complete in the same collection.
        # A list request gets one budget, not a fresh budget for every old job.
        deadline = time.monotonic() + self.REFRESH_BUDGET
        for collection in collections:
            indexes = groups[collection]
            failed = False
            detail = (
                "Import persisted. Retry status polling to confirm query visibility."
            )
            remaining = deadline - time.monotonic()
            if collection and remaining > 0:
                with self._lock:
                    # A timed-out collection must not monopolize every list
                    # poll's budget while healthy later imports stay pending.
                    self._last_collection = collection
                try:
                    load = self.client.get_load_state(
                        collection_name=collection,
                        timeout=max(1, math.ceil(remaining)),
                    )["state"]
                    if load != LoadState.Loaded:
                        detail = (
                            "Import persisted; collection is not loaded. "
                            "Load the collection to make imported rows searchable."
                        )
                    elif not self._partitions_loaded(
                        collection, [results[index] for index in indexes], deadline
                    ):
                        detail = (
                            "Import persisted; target partitions are not confirmed loaded. "
                            "Load the imported partitions and retry status polling."
                        )
                    elif (remaining := deadline - time.monotonic()) > 0:
                        # PyMilvus waits for refresh_progress, not the already
                        # loaded collection's ordinary loading progress. An int
                        # also bounds the pinned SDK's transport retry budget.
                        self.client.refresh_load(
                            collection_name=collection,
                            timeout=max(1, math.ceil(remaining)),
                        )
                        if not self._partitions_loaded(
                            collection, [results[index] for index in indexes], deadline
                        ):
                            for index in indexes:
                                results[index] = self._result(
                                    results[index],
                                    "Import persisted; partition visibility changed during refresh. "
                                    "Load the imported partitions and retry status polling.",
                                )
                            continue
                        with self._lock:
                            for index in indexes:
                                key = (results[index].task_id, collection)
                                self._receipts[key] = None
                                self._receipts.move_to_end(key)
                            while len(self._receipts) > self.MAX_RECEIPTS:
                                self._receipts.popitem(last=False)
                        continue
                except (MilvusException, grpc.RpcError) as error:
                    logger.warning("Milvus import query visibility is not confirmed")
                    if self._is_transient(error, collection):
                        detail = (
                            "Import persisted; collection refresh is unavailable. "
                            "Retry status polling, not the import."
                        )
                    else:
                        failed = True
                        # Preserve the job and expose the visibility failure
                        # without leaking server details or duplicating data.
                        detail = (
                            "Imported rows were persisted, but query visibility failed. "
                            "Contact an operator. Do not resubmit the import."
                        )
            for index in indexes:
                results[index] = self._result(results[index], detail, failed=failed)
        return results
