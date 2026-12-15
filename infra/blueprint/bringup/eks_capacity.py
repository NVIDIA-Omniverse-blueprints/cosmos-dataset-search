#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Bounded, opt-in recovery of freshly created CI GPU node groups."""

import argparse
import copy
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

GPU_FALLBACKS = {
    "cosmos-embed-gpu": ["g6.2xlarge", "g6.4xlarge"],
    "cradio-gpu": ["g6.xlarge", "g6.2xlarge", "g6.4xlarge"],
    "cvs-gpu": ["g6.xlarge", "g6.2xlarge"],
    "caption-embedding-gpu": ["g6e.xlarge", "g6e.2xlarge"],
    "cosmos-reason-pool": ["g6e.4xlarge", "g6e.8xlarge", "g6e.16xlarge"],
}


class ProvisioningError(RuntimeError):
    """A safe stop; the normal CI teardown remains responsible for cleanup."""


def render_fallbacks(config, *, caption_gpu_profile="l40s"):
    """Keep node counts; select explicit caption hardware and same-GPU fallbacks."""
    if caption_gpu_profile not in {"l40s", "nemotron-l40s"}:
        raise ProvisioningError("unknown caption GPU profile")
    fallbacks = dict(GPU_FALLBACKS)
    if caption_gpu_profile == "nemotron-l40s":
        fallbacks["caption-embedding-gpu"] = [
            "g6e.4xlarge",
            "g6e.8xlarge",
            "g6e.16xlarge",
        ]
    rendered = copy.deepcopy(config)
    for group in rendered["managedNodeGroups"]:
        choices = fallbacks.get(group["name"])
        if choices is None:
            continue
        if group.get("instanceTypes") == choices and "instanceType" not in group:
            continue
        if (
            group.get("instanceType") != GPU_FALLBACKS[group["name"]][0]
            or "instanceTypes" in group
        ):
            raise ProvisioningError("unexpected GPU instance configuration")
        del group["instanceType"]
        group["instanceTypes"] = choices.copy()
    return rendered


def capacity_only(issues):
    """Require explicit launch-capacity evidence for every reported issue."""
    if not isinstance(issues, list) or not issues:
        return False
    # Match the known AWS capacity explanation in full, not merely a token
    # within a message that might also contain an unrelated launch failure.
    explanation = (
        r"We currently do not have sufficient [\w.]+ capacity in the "
        r"Availability Zone you requested(?: \([a-z0-9-]+\))?\."
        r"(?: Our system will be working on provisioning additional capacity\.)?"
        r"(?: You can currently get [\w.]+ capacity by not specifying an "
        r"Availability Zone in your request or choosing [a-z0-9, -]+\.)?"
        r"(?: Please try again later\.)?"
        r"(?: Launching EC2 instance failed\.)?"
    )
    known_message = (
        r"(?:Could not launch On-Demand Instances\. )?"
        rf"(?:InsufficientInstanceCapacity(?: - {explanation})?|{explanation})"
    )
    for issue in issues:
        if not isinstance(issue, dict) or not isinstance(issue.get("message"), str):
            return False
        if issue.get("code") not in {
            "AsgInstanceLaunchFailures",
            "InsufficientInstanceCapacity",
        }:
            return False
        if not re.fullmatch(known_message, issue.get("message", "").strip()):
            return False
    return True


def stack_capacity_issue(reason, nodegroup_name):
    """Accept one wholly capacity-only EKS issue in the known CF failure wrapper."""
    if not isinstance(reason, str):
        return None
    match = re.fullmatch(
        r'Resource handler returned message: "\[Issue\(Code=(?P<code>[A-Za-z]+), '
        r"Message=(?P<message>.*), ResourceIds=\[(?P<asg>[a-zA-Z0-9-]+)\]\)\] "
        r'\(Service: null, Status Code: 0, Request ID: null\)" '
        r"\(RequestToken: [a-f0-9-]+, HandlerErrorCode: GeneralServiceException\)",
        reason,
    )
    if match is None or not match["asg"].startswith(f"eks-{nodegroup_name}-"):
        return None
    issue = {"code": match["code"], "message": match["message"]}
    return issue if capacity_only([issue]) else None


def aws_timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.utcoffset() is not None:
            return parsed
    except (AttributeError, TypeError, ValueError):
        pass
    raise ProvisioningError("invalid CloudFormation timestamp; no retry")


def failure_causes(issues):
    """Record useful classifications without copying raw AWS error messages."""
    if not isinstance(issues, list) or any(not isinstance(x, dict) for x in issues):
        return ["unknown"]
    causes = set()
    for issue in issues:
        if capacity_only([issue]):
            causes.add("instance_capacity")
            continue
        evidence = f"{issue.get('code', '')} {issue.get('message', '')}"
        markers = {
            "vcpu_quota": r"VcpuLimitExceeded",
            "other_quota": r"(?:LimitExceeded|limit|quota)",
            "node_bootstrap": r"NodeCreationFailure|failed to join",
            "access": r"AccessDenied|Unauthorized|permission|credential|ExpiredToken",
            "network": r"InsufficientFreeAddresses|Subnet|Network|SecurityGroup",
        }
        found = {
            label
            for label, pattern in markers.items()
            if re.search(pattern, evidence, re.IGNORECASE)
        }
        causes.update(found or {"unknown"})
    return sorted(causes)


def duration_seconds(value):
    match = re.fullmatch(r"([1-9][0-9]*)([smh])", value)
    if not match:
        raise ProvisioningError("timeout must be a positive integer with s, m or h")
    return int(match[1]) * {"s": 1, "m": 60, "h": 3600}[match[2]]


class Provisioner:
    """One initial create and at most one retry within a shared deadline."""

    def __init__(
        self,
        config_path,
        cluster,
        region,
        total_timeout=9000,
        operation_timeout=5400,
        report_path=None,
        runner=subprocess.run,
        clock=time.monotonic,
        sleep=time.sleep,
        jitter=random.uniform,
    ):
        self.path = str(config_path)
        self.config = yaml.safe_load(Path(config_path).read_text())
        self.cluster = cluster
        self.region = region
        self.runner = runner
        self.clock = clock
        self.sleep = sleep
        self.jitter = jitter
        if total_timeout <= 0 or total_timeout > 9000 or operation_timeout <= 0:
            raise ProvisioningError("invalid provisioning timeout; maximum is 9000s")
        self.deadline = clock() + total_timeout
        self.operation_timeout = operation_timeout
        self.report_path = Path(report_path) if report_path else None
        groups = self.config.get("managedNodeGroups", [])
        self.expected = {group["name"] for group in groups}
        if (
            not self.expected
            or len(self.expected) != len(groups)
            or self.config.get("nodeGroups")
            or self.config.get("metadata", {}).get("name") != cluster
            or self.config.get("metadata", {}).get("region") != region
        ):
            raise ProvisioningError("invalid or mismatched cluster configuration")
        self.report = {
            "cluster": cluster,
            "region": region,
            "status": "starting",
            "commands": [],
            "snapshots": [],
            "retried_nodegroups": [],
        }

    def remaining(self):
        remaining = self.deadline - self.clock()
        if remaining < 1:
            raise ProvisioningError("provisioning deadline exhausted")
        return remaining

    def persist(self):
        if self.report_path:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            self.report_path.write_text(json.dumps(self.report, indent=2) + "\n")

    def command(self, args, *, capture=False, timeout=None):
        limit = min(self.remaining(), timeout or self.operation_timeout)
        try:
            result = self.runner(
                args,
                capture_output=capture,
                text=True,
                check=False,
                timeout=limit,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProvisioningError("command timed out; no capacity retry") from exc
        # Do not copy AWS payloads, credentials or command output to artifacts.
        self.report["commands"].append(
            {"operation": " ".join(args[:3]), "exit_code": result.returncode}
        )
        self.persist()
        return result

    def aws(self, service, operation, *args, absent=False):
        result = self.command(
            [
                "aws",
                service,
                operation,
                *args,
                "--region",
                self.region,
                "--output",
                "json",
                "--no-cli-pager",
            ],
            capture=True,
            timeout=60,
        )
        if result.returncode:
            stderr = result.stderr or ""
            # A transport/auth error is never evidence that a resource is gone.
            missing = (
                service == "eks" and "(ResourceNotFoundException)" in stderr
            ) or (
                service == "cloudformation"
                and "(ValidationError)" in stderr
                and "does not exist" in stderr
            )
            if absent and missing:
                return None
            code = re.search(r"An error occurred \(([A-Za-z0-9]+)\)", stderr)
            category = code[1] if code else "transport_or_cli_error"
            raise ProvisioningError(f"AWS {service} {operation} failed ({category})")
        if (
            service == "cloudformation"
            and operation == "delete-stack"
            and not result.stdout.strip()
        ):
            return {}
        try:
            return json.loads(result.stdout)
        except (ValueError, TypeError) as exc:
            raise ProvisioningError("invalid AWS JSON response") from exc

    def eksctl(self, verb, resource, *args):
        # Leave room for process exit before the overall deadline.
        seconds = max(1, int(min(self.operation_timeout, self.remaining())) - 1)
        return self.command(
            ["eksctl", verb, resource, *args, "--timeout", f"{seconds}s"],
            timeout=seconds + 1,
        ).returncode

    def stack(self, name, *, absent=False):
        response = self.aws(
            "cloudformation", "describe-stacks", "--stack-name", name, absent=absent
        )
        if response is None:
            return None
        stacks = response.get("Stacks", [])
        if len(stacks) != 1:
            raise ProvisioningError("unexpected CloudFormation stack response")
        return stacks[0]

    def nodegroup(self, name, *, absent=False):
        response = self.aws(
            "eks",
            "describe-nodegroup",
            "--cluster-name",
            self.cluster,
            "--nodegroup-name",
            name,
            absent=absent,
        )
        return None if response is None else response["nodegroup"]

    def rolled_back_group(self, name, control_plane_stack):
        """Prove that this invocation's missing GPU group completed capacity rollback."""
        if name not in GPU_FALLBACKS or self.nodegroup(name, absent=True) is not None:
            raise ProvisioningError("missing node group has no safe rollback evidence")
        stack_name = f"eksctl-{self.cluster}-nodegroup-{name}"
        stack = self.stack(stack_name)
        stack_id = stack.get("StackId", "")
        control_id = control_plane_stack.get("StackId", "")
        arn = re.fullmatch(
            rf"arn:aws:cloudformation:{re.escape(self.region)}:[0-9]{{12}}:stack/"
            rf"{re.escape(stack_name)}/[a-zA-Z0-9-]+",
            stack_id,
        )
        tags = {tag["Key"]: tag["Value"] for tag in stack.get("Tags", [])}
        protected = stack.get("EnableTerminationProtection", False)
        if (
            not isinstance(protected, bool)
            or not arn
            or stack.get("StackName") != stack_name
            or control_id.split(":stack/")[0] != stack_id.split(":stack/")[0]
            or tags.get("alpha.eksctl.io/cluster-name") != self.cluster
            or tags.get("alpha.eksctl.io/nodegroup-name") != name
            or stack.get("StackStatus") != "ROLLBACK_COMPLETE"
            or aws_timestamp(stack.get("CreationTime"))
            < aws_timestamp(control_plane_stack.get("CreationTime"))
        ):
            raise ProvisioningError(
                "node-group rollback stack is not owned or complete"
            )
        history = self.aws(
            "cloudformation", "describe-stack-events", "--stack-name", stack_id
        )
        inventory = self.aws(
            "cloudformation", "describe-stack-resources", "--stack-name", stack_id
        )
        if not isinstance(history, dict) or not isinstance(inventory, dict):
            raise ProvisioningError("invalid node-group rollback evidence")
        events = history.get("StackEvents", [])
        resources = inventory.get("StackResources", [])
        if (
            history.get("NextToken")
            or inventory.get("NextToken")
            or not isinstance(events, list)
            or not events
            or any(
                not isinstance(event, dict)
                or not isinstance(event.get("ResourceStatus"), str)
                for event in events
            )
            or not isinstance(resources, list)
            or not resources
            # describe-stack-resources silently caps its result at 100 entries.
            or len(resources) >= 100
            or any(not isinstance(resource, dict) for resource in resources)
            or any(
                event.get("StackId") != stack_id or event.get("StackName") != stack_name
                for event in events
            )
            or any(
                resource.get("StackId") != stack_id
                or resource.get("ResourceStatus") != "DELETE_COMPLETE"
                for resource in resources
            )
            or sum(
                resource.get("LogicalResourceId") == "ManagedNodeGroup"
                and resource.get("ResourceType") == "AWS::EKS::Nodegroup"
                for resource in resources
            )
            != 1
        ):
            raise ProvisioningError(
                "node-group rollback evidence is incomplete or not empty"
            )
        events = sorted(events, key=lambda event: aws_timestamp(event.get("Timestamp")))
        if aws_timestamp(events[0]["Timestamp"]) < aws_timestamp(stack["CreationTime"]):
            raise ProvisioningError("stale node-group rollback events; no retry")
        roots = [
            event
            for event in events
            if event.get("ResourceType") == "AWS::CloudFormation::Stack"
        ]
        nodes = [
            event
            for event in events
            if event.get("ResourceType") == "AWS::EKS::Nodegroup"
        ]
        failures = [
            event
            for event in events
            if event.get("ResourceStatus", "").endswith("_FAILED")
        ]
        if (
            [event.get("ResourceStatus") for event in roots]
            != ["CREATE_IN_PROGRESS", "ROLLBACK_IN_PROGRESS", "ROLLBACK_COMPLETE"]
            or any(event.get("LogicalResourceId") != stack_name for event in roots)
            or roots[1].get("ResourceStatusReason")
            != "The following resource(s) failed to create: [ManagedNodeGroup]. Rollback requested by user."
            or len(failures) != 1
            or failures[0].get("LogicalResourceId") != "ManagedNodeGroup"
            or failures[0].get("ResourceType") != "AWS::EKS::Nodegroup"
            or failures[0].get("ResourceStatus") != "CREATE_FAILED"
            or any(
                event.get("LogicalResourceId") != "ManagedNodeGroup"
                or event.get("ResourceStatus")
                not in {
                    "CREATE_IN_PROGRESS",
                    "CREATE_FAILED",
                    "DELETE_IN_PROGRESS",
                    "DELETE_COMPLETE",
                }
                for event in nodes
            )
            or not nodes
            or nodes[-1].get("ResourceStatus") != "DELETE_COMPLETE"
        ):
            raise ProvisioningError(
                "rollback did not exclusively fail creating the node group"
            )
        issue = stack_capacity_issue(failures[0].get("ResourceStatusReason"), name)
        if issue is None or not (
            aws_timestamp(failures[0]["Timestamp"])
            <= aws_timestamp(roots[1]["Timestamp"])
            <= aws_timestamp(nodes[-1]["Timestamp"])
            <= aws_timestamp(roots[-1]["Timestamp"])
        ):
            raise ProvisioningError("rollback is not exclusively GPU capacity")
        return {
            "status": "CREATE_FAILED",
            "health": {"issues": [issue]},
            "rollback_stack_id": stack_id,
            "rollback_termination_protection": protected,
        }

    def snapshot(self):
        cluster = self.aws("eks", "describe-cluster", "--name", self.cluster)["cluster"]
        if cluster.get("status") != "ACTIVE" or cluster.get("health", {}).get("issues"):
            raise ProvisioningError("control plane is not healthy and ACTIVE")
        stack = self.stack(f"eksctl-{self.cluster}-cluster")
        if stack.get("StackStatus") != "CREATE_COMPLETE":
            raise ProvisioningError("control-plane stack is not CREATE_COMPLETE")
        names = self.aws("eks", "list-nodegroups", "--cluster-name", self.cluster)[
            "nodegroups"
        ]
        if set(names) - self.expected or len(names) != len(set(names)):
            raise ProvisioningError("unexpected node groups; no retry")
        groups = {
            name: (
                self.nodegroup(name)
                if name in names
                else self.rolled_back_group(name, stack)
            )
            for name in sorted(self.expected)
        }
        for group in groups.values():
            health = group.get("health", {})
            if not isinstance(health, dict):
                raise ProvisioningError("invalid node-group health response")
            issues = health.get("issues", [])
            if not isinstance(issues, list) or any(
                not isinstance(issue, dict) for issue in issues
            ):
                raise ProvisioningError("invalid node-group health issues")
        self.report["snapshots"].append(
            {
                name: {
                    "status": group.get("status"),
                    "issue_codes": [
                        issue.get("code")
                        for issue in group.get("health", {}).get("issues", [])
                    ],
                    "capacity_only": capacity_only(
                        group.get("health", {}).get("issues", [])
                    ),
                    "failure_causes": failure_causes(
                        group.get("health", {}).get("issues", [])
                    ),
                    "instance_types": group.get("instanceTypes", []),
                    "capacity_evidence": (
                        "cloudformation_rollback"
                        if group.get("rollback_stack_id")
                        else "eks_health"
                    ),
                }
                for name, group in groups.items()
            }
        )
        self.persist()
        return groups

    def pause(self, seconds):
        if seconds >= self.remaining():
            raise ProvisioningError("insufficient provisioning time remaining")
        self.sleep(seconds)

    def settled_groups(self):
        while True:
            groups = self.snapshot()
            if all(group.get("status") != "CREATING" for group in groups.values()):
                return groups
            self.pause(30)

    def failed_capacity_groups(self, groups):
        failed = []
        for name, group in groups.items():
            issues = group.get("health", {}).get("issues", [])
            if group.get("status") == "ACTIVE" and not issues:
                continue
            if (
                name not in GPU_FALLBACKS
                or group.get("status") != "CREATE_FAILED"
                or not capacity_only(issues)
            ):
                raise ProvisioningError("failure is not exclusively GPU capacity")
            failed.append(name)
        return sorted(failed)

    def prepare_retry_config(self, failed_names):
        """Try another configured host instead of repeating its first priority."""
        retry_config = copy.deepcopy(self.config)
        alternatives = {}
        for group in retry_config["managedNodeGroups"]:
            choices = group.get("instanceTypes", [])
            if group["name"] in failed_names and len(choices) > 1:
                # EKS On-Demand groups prioritize the first type. Recreating an
                # identical list can repeatedly hit that same exhausted pool.
                group["instanceTypes"] = choices[1:]
                alternatives[group["name"]] = choices[1:]
        if not alternatives:
            return self.path
        retry_path = Path(self.path + ".capacity-retry.yaml")
        retry_path.write_text(yaml.safe_dump(retry_config, sort_keys=False))
        self.report["retry_instance_types"] = alternatives
        self.persist()
        return str(retry_path)

    def recover(self, failed_names, initial_groups):
        if (
            not failed_names
            or failed_names != sorted(set(failed_names))
            or not set(failed_names) <= set(GPU_FALLBACKS) & self.expected
        ):
            raise ProvisioningError("invalid recovery node-group selection")
        if self.remaining() < 3600:
            raise ProvisioningError(
                "less than one hour remains; skipping capacity retry"
            )
        self.pause(self.jitter(120, 300))
        # Recheck immediately before deletion: no changed/unknown state is safe.
        current_groups = self.snapshot()
        if self.failed_capacity_groups(current_groups) != failed_names or any(
            current_groups[name].get("rollback_stack_id")
            != initial_groups[name].get("rollback_stack_id")
            for name in failed_names
        ):
            raise ProvisioningError("node-group state changed before recovery")
        # Prepare the local config before deleting anything, so an I/O failure
        # cannot remove the failed group without a usable replacement config.
        retry_path = self.prepare_retry_config(failed_names)
        self.report["retried_nodegroups"] = failed_names
        self.persist()
        for name in failed_names:
            stack_id = current_groups[name].get("rollback_stack_id")
            if stack_id:
                # EKS already removed the failed group. Only its proven-empty,
                # owned rollback stack must be removed before eksctl can retry.
                if current_groups[name]["rollback_termination_protection"]:
                    response = self.aws(
                        "cloudformation",
                        "update-termination-protection",
                        "--no-enable-termination-protection",
                        "--stack-name",
                        stack_id,
                    )
                    if (
                        not isinstance(response, dict)
                        or response.get("StackId") != stack_id
                    ):
                        raise ProvisioningError(
                            "unexpected stack protection update response"
                        )
                    # Re-prove ownership, capacity-only failure, EKS absence,
                    # completed rollback and empty resources after the mutation.
                    control_plane_stack = self.stack(f"eksctl-{self.cluster}-cluster")
                    if control_plane_stack.get("StackStatus") != "CREATE_COMPLETE":
                        raise ProvisioningError(
                            "control-plane state changed during recovery"
                        )
                    verified = self.rolled_back_group(name, control_plane_stack)
                    if (
                        verified["rollback_stack_id"] != stack_id
                        or verified["rollback_termination_protection"]
                    ):
                        raise ProvisioningError(
                            "rollback stack changed after protection update"
                        )
                self.aws("cloudformation", "delete-stack", "--stack-name", stack_id)
                continue
            if self.eksctl(
                "delete",
                "nodegroup",
                "--config-file",
                self.path,
                "--include",
                name,
                "--approve",
                "--wait",
                "--drain=false",
            ):
                raise ProvisioningError("failed node-group deletion failed")
        # AWS deletion is asynchronous. Both resources must disappear before
        # reusing the node-group and stack names, even when eksctl returned 0.
        for name in failed_names:
            while True:
                group = self.nodegroup(name, absent=True)
                stack = self.stack(
                    f"eksctl-{self.cluster}-nodegroup-{name}", absent=True
                )
                if group is None and (
                    stack is None or stack.get("StackStatus") == "DELETE_COMPLETE"
                ):
                    break
                if group is not None and group.get("status") != "DELETING":
                    raise ProvisioningError("node group did not enter deletion")
                if stack is not None and stack.get("StackStatus") not in {
                    "DELETE_IN_PROGRESS",
                    "DELETE_COMPLETE",
                }:
                    raise ProvisioningError("node-group stack deletion did not finish")
                self.pause(15)
        if self.eksctl(
            "create",
            "nodegroup",
            "--config-file",
            retry_path,
            "--include",
            ",".join(failed_names),
        ):
            # Collect the final cause, but never perform a second retry.
            self.snapshot()
            raise ProvisioningError("single capacity retry failed")

    def run(self):
        try:
            # Never adopt or delete an existing/partial cluster. API errors are
            # failures, not an absent-resource signal.
            existing = self.aws(
                "eks", "describe-cluster", "--name", self.cluster, absent=True
            )
            stack = self.stack(f"eksctl-{self.cluster}-cluster", absent=True)
            if existing is not None or stack is not None:
                raise ProvisioningError("cluster or stack already exists; no retry")
            result = self.eksctl("create", "cluster", "--config-file", self.path)
            groups = self.settled_groups()
            failed = self.failed_capacity_groups(groups)
            if result:
                if not failed:
                    raise ProvisioningError(
                        "cluster create failed without capacity evidence"
                    )
                self.recover(failed, groups)
                if self.failed_capacity_groups(self.settled_groups()):
                    raise ProvisioningError("node groups are not healthy after retry")
            elif failed:
                raise ProvisioningError(
                    "cluster create returned with failed node groups"
                )
            self.report["status"] = "ready"
        except (ProvisioningError, KeyError, TypeError, OSError) as exc:
            self.report["status"] = "failed"
            # Only our fixed diagnostic strings are written; do not serialize
            # arbitrary exception payloads from AWS or configuration files.
            self.report["error"] = (
                str(exc)
                if isinstance(exc, ProvisioningError)
                else "invalid state or local I/O failure"
            )
            raise ProvisioningError(self.report["error"]) from exc
        finally:
            self.persist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["render", "create"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--cluster")
    parser.add_argument("--region")
    parser.add_argument(
        "--caption-gpu-profile", choices=["l40s", "nemotron-l40s"], default="l40s"
    )
    args = parser.parse_args()
    try:
        if args.action == "render":
            path = Path(args.config)
            config = render_fallbacks(
                yaml.safe_load(path.read_text()),
                caption_gpu_profile=args.caption_gpu_profile,
            )
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            return
        if not args.cluster or not args.region:
            parser.error("create requires --cluster and --region")
        Provisioner(
            args.config,
            args.cluster,
            args.region,
            total_timeout=int(
                os.environ.get("EKS_CAPACITY_TOTAL_TIMEOUT_SECONDS", "9000")
            ),
            operation_timeout=duration_seconds(
                os.environ.get("EKSCTL_CREATE_TIMEOUT", "25m")
            ),
            report_path=os.environ.get("EKS_CAPACITY_REPORT_PATH"),
        ).run()
    except (ProvisioningError, ValueError, yaml.YAMLError) as exc:
        print(f"Capacity provisioning stopped: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
