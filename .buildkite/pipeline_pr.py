#!/usr/bin/env python3
# Copyright 2022 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment pipeline: run the device tests with secret_free forced on.

Replaces the PR pipeline on this experimental branch only. It builds
Firecracker once per architecture and runs a fixed set of functional tests
on one Intel, one AMD and one Graviton host booting the Secret Hiding
kernel, with FC_TEST_FORCE_SECRET_FREE=1.
"""

from common import BKPipeline

TESTS = [
    "integration_tests/functional/test_secret_freedom.py",
    "integration_tests/functional/test_drive_virtio.py",
    "integration_tests/functional/test_net.py",
    "integration_tests/functional/test_vsock.py",
    "integration_tests/functional/test_rng.py",
    "integration_tests/functional/test_uffd.py",
    "integration_tests/functional/test_snapshot_basic.py",
]

pipeline = BKPipeline(priority=1, timeout_in_minutes=90)
pipeline.build_group(
    "secret-free-no-bounce",
    # Collect host kernel messages so EFAULT / oops evidence is kept even
    # when a test only reports a generic failure.
    [
        "sudo dmesg --clear || true",
        "FC_TEST_FORCE_SECRET_FREE=1 "
        + pipeline.devtool_test(pytest_opts="-n 8 --dist worksteal " + " ".join(TESTS))[0]
        + "; rc=$?; mkdir -p test_results; sudo dmesg --ctime > test_results/host-dmesg.txt || true; exit $rc",
    ],
    instances=["m6i.metal", "m7a.metal-48xl", "m7g.metal"],
    platforms=[("al2023", "secret_hiding")],
)

print(pipeline.to_json())
