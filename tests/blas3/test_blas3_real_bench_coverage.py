#!/usr/bin/env python3

from __future__ import print_function

import json
import os
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MANIFEST = os.path.join(REPO_ROOT, "operator_manifest.json")
STUB_MARKER = "status=stub_deferred_to_M3_M5"


class Blas3RealBenchCoverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(MANIFEST, "r") as handle:
            cls.manifest = json.load(handle)
        cls.operators = cls.manifest["levels"]["blas3"]

    def source_path(self, operator):
        return os.path.join(REPO_ROOT, operator["source_file"])

    def read_source(self, operator):
        with open(self.source_path(operator), "r") as handle:
            return handle.read()

    def test_manifest_declares_blas3_operators(self):
        self.assertEqual(106, len(self.operators))

    def test_all_blas3_directories_have_required_files(self):
        missing = []
        for operator in self.operators:
            operator_dir = os.path.join(REPO_ROOT, operator["operator_dir"])
            required = [
                operator_dir,
                os.path.join(operator_dir, operator["name"] + "_test.cpp"),
                os.path.join(operator_dir, "CMakeLists.txt"),
                os.path.join(operator_dir, "run.sh"),
            ]
            for path in required:
                if not os.path.exists(path):
                    missing.append(path)
        self.assertEqual([], missing)

    def test_no_blas3_source_is_left_as_m1_stub(self):
        offenders = []
        for operator in self.operators:
            if STUB_MARKER in self.read_source(operator):
                offenders.append(operator["source_file"])
        self.assertEqual([], offenders)

    def test_each_blas3_source_calls_its_rocblas_api(self):
        missing = []
        for operator in self.operators:
            source = self.read_source(operator)
            if operator["name"] + "(" not in source:
                missing.append(operator["source_file"])
        self.assertEqual([], missing)

    def test_each_blas3_source_has_terminal_report_fields(self):
        missing = []
        required_tokens = [
            "print_terminal_report",
            "elapsed_ms",
            "gflops",
            "relative_error",
            "status",
        ]
        for operator in self.operators:
            source = self.read_source(operator)
            if any(token not in source for token in required_tokens):
                missing.append(operator["source_file"])
        self.assertEqual([], missing)

    def test_representative_blas3_apis_cover_required_families(self):
        names = set(operator["name"] for operator in self.operators)
        representatives = [
            "rocblas_sgemm",
            "rocblas_hgemm",
            "rocblas_dsymm_batched",
            "rocblas_cherk",
            "rocblas_zher2k_batched",
            "rocblas_ssyrkx",
            "rocblas_strmm",
            "rocblas_ztrmm_outofplace_batched",
            "rocblas_dtrsm",
            "rocblas_ctrtri_batched",
            "rocblas_sdgmm",
            "rocblas_zgeam_batched",
        ]
        missing_manifest = [name for name in representatives if name not in names]
        self.assertEqual([], missing_manifest)

        failures = []
        by_name = dict((operator["name"], operator) for operator in self.operators)
        for name in representatives:
            source = self.read_source(by_name[name])
            if STUB_MARKER in source or name + "(" not in source:
                failures.append(name)
        self.assertEqual([], failures)


if __name__ == "__main__":
    unittest.main(verbosity=2)
