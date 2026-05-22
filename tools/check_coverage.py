#!/usr/bin/env python3

from __future__ import print_function

import argparse
import json
import os
import sys


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_MANIFEST = os.path.join(REPO_ROOT, "operator_manifest.json")
LEVELS = ("blas1", "blas2", "blas3")
KNOWN_HARD_EXCLUDED_REASONS = (
    "strided_batched",
    "api_64",
    "ex_api",
)
REQUIRED_DEFERRED_REASONS = (
    "auxiliary_device_malloc",
    "auxiliary_memory_size_query",
    "auxiliary_device_memory_size",
)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Check generated rocBLAS first-scope operator coverage."
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help="Path to operator_manifest.json. Defaults to the repository manifest.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print failures.",
    )
    return parser.parse_args(argv)


def load_manifest(path):
    with open(path, "r") as handle:
        return json.load(handle)


def rel(path):
    return os.path.relpath(path, REPO_ROOT)


def count_by_reason(entries):
    counts = {}
    for entry in entries:
        reason = entry.get("reason", "unknown")
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def source_contains(path, token):
    try:
        with open(path, "r") as handle:
            return token in handle.read()
    except IOError:
        return False


def check_operator_files(manifest):
    failures = []
    seen_dirs = set()

    for operator in manifest.get("operators", []):
        level = operator.get("level")
        name = operator.get("name")
        operator_dir = operator.get("operator_dir")
        source_file = operator.get("source_file")
        if level not in LEVELS:
            failures.append("invalid level for {0}: {1}".format(name, level))
            continue
        if not operator_dir or not source_file:
            failures.append("missing paths in manifest entry: {0}".format(name))
            continue

        seen_dirs.add(operator_dir)
        abs_dir = os.path.join(REPO_ROOT, operator_dir)
        abs_source = os.path.join(REPO_ROOT, source_file)
        required = (
            abs_dir,
            abs_source,
            os.path.join(abs_dir, "CMakeLists.txt"),
            os.path.join(abs_dir, "run.sh"),
        )
        for path in required:
            if not os.path.exists(path):
                failures.append("missing required file: {0}".format(rel(path)))

        if os.path.exists(abs_source):
            if "status=stub_deferred_to_M3_M5" in open(abs_source, "r").read():
                failures.append("source still contains M1 stub marker: {0}".format(source_file))
            if not source_contains(abs_source, name + "("):
                failures.append("source does not call matching API {0}: {1}".format(name, source_file))
            for token in ("elapsed_ms", "gflops", "relative_error", "status"):
                if not source_contains(abs_source, token):
                    failures.append("source missing report token {0}: {1}".format(token, source_file))

    for level in LEVELS:
        level_dir = os.path.join(REPO_ROOT, level)
        if not os.path.isdir(level_dir):
            failures.append("missing level directory: {0}".format(level))
            continue
        for entry in sorted(os.listdir(level_dir)):
            path = os.path.join(level_dir, entry)
            if not os.path.isdir(path) or entry == "common":
                continue
            operator_dir = os.path.join(level, entry)
            if operator_dir not in seen_dirs:
                failures.append("extra operator directory not in manifest: {0}".format(operator_dir))

    return failures


def check_counts(manifest):
    failures = []
    counts = manifest.get("counts", {})
    levels = manifest.get("levels", {})
    operators = manifest.get("operators", [])
    deferred = manifest.get("deferred", [])

    generated_total = len(operators)
    if counts.get("generated_operator_total") != generated_total:
        failures.append(
            "generated_operator_total mismatch: manifest={0} actual={1}".format(
                counts.get("generated_operator_total"), generated_total
            )
        )
    if counts.get("first_scope_total") != generated_total + len(deferred):
        failures.append(
            "first_scope_total mismatch: {0} != generated {1} + deferred {2}".format(
                counts.get("first_scope_total"), generated_total, len(deferred)
            )
        )

    for level in LEVELS:
        level_count = len(levels.get(level, []))
        if counts.get(level) != level_count:
            failures.append(
                "{0} count mismatch: manifest={1} actual={2}".format(
                    level, counts.get(level), level_count
                )
            )

    return failures


def check_deferred_scope(manifest):
    failures = []
    hard_counts = count_by_reason(manifest.get("hard_excluded", []))
    deferred_counts = count_by_reason(manifest.get("deferred", []))
    configured_hard_reasons = set(
        manifest.get("filters", {}).get("hard_excluded_from_first_scope", [])
    )

    for reason in KNOWN_HARD_EXCLUDED_REASONS:
        if reason not in configured_hard_reasons:
            failures.append("missing hard-excluded filter category: {0}".format(reason))
    for reason in ("strided_batched", "ex_api"):
        if hard_counts.get(reason, 0) <= 0:
            failures.append("missing hard-excluded reason coverage: {0}".format(reason))
    for reason in REQUIRED_DEFERRED_REASONS:
        if deferred_counts.get(reason, 0) <= 0:
            failures.append("missing deferred reason coverage: {0}".format(reason))

    if manifest.get("unknown"):
        failures.append("manifest has unknown generated entries: {0}".format(len(manifest["unknown"])))

    return failures


def print_summary(manifest):
    counts = manifest.get("counts", {})
    hard_counts = count_by_reason(manifest.get("hard_excluded", []))
    deferred_counts = count_by_reason(manifest.get("deferred", []))

    print("coverage=pass")
    print("rocblas_version={0}".format(manifest.get("rocblas_version", {}).get("string")))
    print(
        "generated_operator_total={0}".format(
            counts.get("generated_operator_total", len(manifest.get("operators", [])))
        )
    )
    for level in LEVELS:
        print("{0}={1}".format(level, len(manifest.get("levels", {}).get(level, []))))
    print("first_scope_total={0}".format(counts.get("first_scope_total")))
    print("deferred_total={0}".format(len(manifest.get("deferred", []))))
    for reason in sorted(deferred_counts):
        print("deferred.{0}={1}".format(reason, deferred_counts[reason]))
    print("hard_excluded_total={0}".format(len(manifest.get("hard_excluded", []))))
    printed_hard_reasons = set()
    for reason in sorted(KNOWN_HARD_EXCLUDED_REASONS):
        print("hard_excluded.{0}={1}".format(reason, hard_counts.get(reason, 0)))
        printed_hard_reasons.add(reason)
    for reason in sorted(hard_counts):
        if reason not in printed_hard_reasons:
            print("hard_excluded.{0}={1}".format(reason, hard_counts[reason]))


def main(argv):
    args = parse_args(argv)
    manifest_path = os.path.abspath(args.manifest)
    if not os.path.exists(manifest_path):
        print("coverage=fail", file=sys.stderr)
        print("missing manifest: {0}".format(manifest_path), file=sys.stderr)
        return 2

    manifest = load_manifest(manifest_path)
    failures = []
    failures.extend(check_counts(manifest))
    failures.extend(check_operator_files(manifest))
    failures.extend(check_deferred_scope(manifest))

    if failures:
        print("coverage=fail", file=sys.stderr)
        for failure in failures:
            print("ERROR: {0}".format(failure), file=sys.stderr)
        return 1

    if not args.quiet:
        print_summary(manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
