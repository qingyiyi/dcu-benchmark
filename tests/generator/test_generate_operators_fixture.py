#!/usr/bin/env python3
"""Fixture-based tests for tools/generate_operators.py.

These tests deliberately feed a tiny rocblas-functions.h replacement to the
generator. A hard-coded manifest for the host header should fail because the
expected functions and counts come only from this fixture.
"""

from __future__ import print_function

import json
import os
import subprocess
import sys
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HEADER_FIXTURE = os.path.join(
    REPO_ROOT, "tests", "generator", "fixtures", "rocblas-functions-mini.h"
)
GENERATOR = os.path.join(REPO_ROOT, "tools", "generate_operators.py")


EXPECTED_BY_LEVEL = {
    "blas1": ["rocblas_saxpy", "rocblas_saxpy_batched"],
    "blas2": ["rocblas_sgemv", "rocblas_sgemv_batched"],
    "blas3": ["rocblas_sgemm", "rocblas_sgemm_batched"],
}

EXPECTED_FIRST_SCOPE = sorted(
    name for names in EXPECTED_BY_LEVEL.values() for name in names
)

EXPECTED_FILTERED = [
    "rocblas_saxpy_strided_batched",
    "rocblas_saxpy_64",
    "rocblas_gemm_ex",
    "rocblas_get_version_string",
    "rocblas_clear_handle",
]

EXPECTED_DEFERRED = EXPECTED_FILTERED + ["rocblas_futuremagic"]


def _run_generator():
    cmd = [
        sys.executable,
        GENERATOR,
        "--header",
        HEADER_FIXTURE,
        "--dry-run",
        "--json",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise AssertionError(
            "generator exited with {0}\ncmd: {1}\nstdout:\n{2}\nstderr:\n{3}".format(
                proc.returncode,
                " ".join(cmd),
                stdout.decode("utf-8", "replace"),
                stderr.decode("utf-8", "replace"),
            )
        )

    text = stdout.decode("utf-8", "replace").strip()
    try:
        return json.loads(text)
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise AssertionError("generator did not emit JSON on stdout:\n{0}".format(text))


def _iter_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            for nested in _iter_dicts(child):
                yield nested
    elif isinstance(value, list):
        for item in value:
            for nested in _iter_dicts(item):
                yield nested


def _string_values(value):
    found = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str):
                found.append(key)
            found.extend(_string_values(child))
    elif isinstance(value, list):
        for item in value:
            found.extend(_string_values(item))
    return found


def _name_from_entry(entry):
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        for key in ("name", "function", "symbol", "api", "rocblas_name"):
            value = entry.get(key)
            if isinstance(value, str):
                return value
    return None


def _names_from_value(value):
    names = set()
    if isinstance(value, list):
        for item in value:
            name = _name_from_entry(item)
            if name:
                names.add(name)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("rocblas_"):
                names.add(key)
            name = _name_from_entry(item)
            if name:
                names.add(name)
            elif isinstance(item, (dict, list)):
                names.update(_names_from_value(item))
    return names


def _find_level_names(payload, level):
    candidates = []
    for obj in _iter_dicts(payload):
        for key, value in obj.items():
            if isinstance(key, str) and key.lower() == level:
                candidates.append(_names_from_value(value))
    for names in candidates:
        if names:
            return names
    return set()


def _all_function_names(payload):
    names = set()
    for text in _string_values(payload):
        if text.startswith("rocblas_"):
            names.add(text)
    return names


def _find_count(payload, keys):
    normalized = set(k.lower() for k in keys)
    for obj in _iter_dicts(payload):
        for key, value in obj.items():
            if isinstance(key, str) and key.lower() in normalized and isinstance(value, int):
                return value
    return None


def _find_count_path(payload):
    for obj in _iter_dicts(payload):
        counts = obj.get("counts") if isinstance(obj, dict) else None
        if isinstance(counts, dict):
            return counts
    return {}


def _find_generated_paths(payload):
    paths = []
    for obj in _iter_dicts(payload):
        for key, value in obj.items():
            if isinstance(key, str) and "path" in key.lower():
                if isinstance(value, str):
                    paths.append(value)
                elif isinstance(value, list):
                    paths.extend(item for item in value if isinstance(item, str))
    return paths


def _find_header_path(payload):
    for obj in _iter_dicts(payload):
        for key, value in obj.items():
            if isinstance(key, str) and "header" in key.lower() and isinstance(value, str):
                return value
    return None


def _resolve_repo_path(path):
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(REPO_ROOT, path))


class GenerateOperatorsFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _run_generator()

    def test_uses_fixture_header_and_classifies_first_scope(self):
        header_path = _find_header_path(self.payload)
        self.assertIsNotNone(header_path, "JSON should include the source header path")
        self.assertEqual(_resolve_repo_path(header_path), HEADER_FIXTURE)

        for level, expected in EXPECTED_BY_LEVEL.items():
            names = _find_level_names(self.payload, level)
            self.assertEqual(
                set(expected),
                names,
                "unexpected {0} classification".format(level),
            )

        all_names = _all_function_names(self.payload)
        for name in EXPECTED_FIRST_SCOPE:
            self.assertIn(name, all_names)

    def test_filters_or_defers_out_of_scope_apis(self):
        all_names = _all_function_names(self.payload)
        for name in EXPECTED_FILTERED:
            for level in ("blas1", "blas2", "blas3"):
                self.assertNotIn(
                    name,
                    _find_level_names(self.payload, level),
                    "{0} should not be classified as first-scope {1}".format(name, level),
                )
            self.assertIn(
                name,
                all_names,
                "{0} should still be reported as filtered/deferred evidence".format(name),
            )

        self.assertIn(
            "rocblas_futuremagic",
            all_names,
            "unknown operators should be visible in deferred/unknown output",
        )

    def test_counts_match_fixture_not_host_manifest(self):
        counts = _find_count_path(self.payload)

        self.assertEqual(6, counts.get("first_scope", _find_count(self.payload, ["first_scope"])))
        self.assertEqual(2, counts.get("blas1", _find_count(self.payload, ["blas1"])))
        self.assertEqual(2, counts.get("blas2", _find_count(self.payload, ["blas2"])))
        self.assertEqual(2, counts.get("blas3", _find_count(self.payload, ["blas3"])))

        deferred_count = counts.get(
            "deferred",
            counts.get("filtered", _find_count(self.payload, ["deferred", "filtered"])),
        )
        self.assertEqual(len(EXPECTED_DEFERRED), deferred_count)

    def test_generated_paths_are_present_for_first_scope(self):
        paths = _find_generated_paths(self.payload)
        self.assertTrue(paths, "JSON should include generated path fields")

        joined = "\n".join(paths)
        for level in ("blas1", "blas2", "blas3"):
            self.assertIn(level + "/", joined)
        for name in EXPECTED_FIRST_SCOPE:
            self.assertIn(name, joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
