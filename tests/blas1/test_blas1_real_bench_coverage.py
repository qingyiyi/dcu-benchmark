#!/usr/bin/env python3
"""Coverage checks for generated BLAS1 rocBLAS bench sources.

This test is intentionally source-based. It rejects M1 placeholder stubs and
requires each manifest-declared BLAS1 directory to contain a real rocBLAS API
call plus terminal report fields used by the bench programs.
"""

from __future__ import print_function

import json
import os
import re
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MANIFEST_PATH = os.path.join(REPO_ROOT, "operator_manifest.json")
STUB_MARKER = "status=stub_deferred_to_M3_M5"

REPRESENTATIVE_APIS = [
    "rocblas_saxpy",
    "rocblas_saxpy_batched",
    "rocblas_haxpy",
    "rocblas_hdot",
    "rocblas_bfdot",
    "rocblas_isamax",
    "rocblas_srot",
]

REPORT_FIELDS = [
    "elapsed_ms",
    "relative_error",
    "status",
]


def _load_manifest():
    with open(MANIFEST_PATH, "r") as stream:
        return json.load(stream)


def _blas1_operators(manifest):
    operators = manifest.get("operators", [])
    return [op for op in operators if op.get("level") == "blas1"]


def _repo_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(REPO_ROOT, path)


def _read_text(path):
    with open(path, "r") as stream:
        return stream.read()


def _rocblas_call_pattern(api_name):
    return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(api_name) + r"\s*\(")


def _has_terminal_report_path(source):
    if "print_terminal_report" in source:
        return True
    return all(field in source for field in REPORT_FIELDS)


def _format_failures(title, failures):
    limit_text = os.environ.get("BLAS1_COVERAGE_MAX_FAILURES", "20")
    try:
        limit = int(limit_text)
    except ValueError:
        limit = 20

    if os.environ.get("BLAS1_COVERAGE_VERBOSE") == "1":
        limit = len(failures)

    lines = ["{0}: {1} failure(s)".format(title, len(failures))]
    for failure in failures[:limit]:
        lines.append("  - {0}".format(failure))
    remaining = len(failures) - limit
    if remaining > 0:
        lines.append(
            "  ... {0} more; set BLAS1_COVERAGE_VERBOSE=1 to print all".format(remaining)
        )
    return "\n".join(lines)


class Blas1RealBenchCoverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = _load_manifest()
        cls.operators = _blas1_operators(cls.manifest)

    def test_manifest_declares_blas1_operators(self):
        self.assertTrue(
            self.operators,
            "operator_manifest.json should declare at least one BLAS1 operator",
        )

    def test_all_blas1_directories_have_required_files(self):
        failures = []

        for op in self.operators:
            name = op.get("name")
            operator_dir = _repo_path(op.get("operator_dir") or op.get("operator_path") or "")
            source_file = os.path.join(operator_dir, name + "_test.cpp")

            for path in (operator_dir, source_file):
                if not os.path.exists(path):
                    failures.append("{0}: missing {1}".format(name, os.path.relpath(path, REPO_ROOT)))

            for filename in ("CMakeLists.txt", "run.sh"):
                path = os.path.join(operator_dir, filename)
                if not os.path.exists(path):
                    failures.append("{0}: missing {1}".format(name, os.path.relpath(path, REPO_ROOT)))

        if failures:
            self.fail(_format_failures("missing required BLAS1 files", failures))

    def test_no_blas1_source_is_left_as_m1_stub(self):
        failures = []

        for op in self.operators:
            name = op.get("name")
            source_path = _repo_path(op.get("source_file") or op.get("source_path") or "")
            if not os.path.exists(source_path):
                failures.append("{0}: missing source {1}".format(name, os.path.relpath(source_path, REPO_ROOT)))
                continue

            source = _read_text(source_path)
            if STUB_MARKER in source:
                failures.append("{0}: contains {1}".format(name, STUB_MARKER))

        if failures:
            self.fail(_format_failures("BLAS1 sources still using M1 stub marker", failures))

    def test_each_blas1_source_calls_its_rocblas_api(self):
        failures = []

        for op in self.operators:
            name = op.get("name")
            source_path = _repo_path(op.get("source_file") or op.get("source_path") or "")
            if not os.path.exists(source_path):
                failures.append("{0}: missing source {1}".format(name, os.path.relpath(source_path, REPO_ROOT)))
                continue

            source = _read_text(source_path)
            if not _rocblas_call_pattern(name).search(source):
                failures.append("{0}: missing call expression {0}(".format(name))

        if failures:
            self.fail(_format_failures("BLAS1 sources missing rocBLAS calls", failures))

    def test_each_blas1_source_has_terminal_report_fields(self):
        failures = []

        for op in self.operators:
            name = op.get("name")
            source_path = _repo_path(op.get("source_file") or op.get("source_path") or "")
            if not os.path.exists(source_path):
                failures.append("{0}: missing source {1}".format(name, os.path.relpath(source_path, REPO_ROOT)))
                continue

            source = _read_text(source_path)
            if not _has_terminal_report_path(source):
                failures.append(
                    "{0}: missing print_terminal_report or required terminal fields".format(name)
                )
                continue

            if "gflops" not in source and "N/A" not in source:
                failures.append("{0}: missing gflops or N/A output path".format(name))

        if failures:
            self.fail(_format_failures("BLAS1 sources missing terminal report fields", failures))

    def test_representative_blas1_apis_cover_required_families(self):
        by_name = dict((op.get("name"), op) for op in self.operators)
        failures = []

        for api_name in REPRESENTATIVE_APIS:
            op = by_name.get(api_name)
            if op is None:
                failures.append("{0}: missing from BLAS1 manifest".format(api_name))
                continue

            source_path = _repo_path(op.get("source_file") or op.get("source_path") or "")
            if not os.path.exists(source_path):
                failures.append("{0}: missing source {1}".format(api_name, os.path.relpath(source_path, REPO_ROOT)))
                continue

            source = _read_text(source_path)
            if STUB_MARKER in source:
                failures.append("{0}: still uses M1 stub marker".format(api_name))
            if not _rocblas_call_pattern(api_name).search(source):
                failures.append("{0}: missing representative rocBLAS call".format(api_name))
            if not _has_terminal_report_path(source):
                failures.append("{0}: missing terminal report path".format(api_name))

        if failures:
            self.fail(_format_failures("representative BLAS1 API coverage", failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
