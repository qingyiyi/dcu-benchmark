#!/usr/bin/env python3

from __future__ import print_function

import os
import subprocess
import sys
import unittest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class CoverageAndRunnerTest(unittest.TestCase):
    def run_command(self, args):
        return subprocess.check_output(args, cwd=REPO_ROOT, universal_newlines=True)

    def test_coverage_tool_passes(self):
        output = self.run_command([sys.executable, "tools/check_coverage.py"])
        self.assertIn("coverage=pass", output)
        self.assertIn("generated_operator_total=368", output)
        self.assertIn("blas1=114", output)
        self.assertIn("blas2=148", output)
        self.assertIn("blas3=106", output)
        self.assertIn("hard_excluded.strided_batched=192", output)
        self.assertIn("hard_excluded.ex_api=17", output)
        self.assertIn("deferred.auxiliary_device_malloc=4", output)

    def test_run_all_list_shows_all_first_scope_operators(self):
        output = self.run_command(["./run_all.sh", "--list"])
        self.assertIn("operator_count=368", output)
        self.assertIn("warmup_iters=1", output)
        self.assertIn("timed_iters=9", output)
        self.assertIn("blas1 rocblas_sdot blas1/rocblas_sdot", output)
        self.assertIn("blas2 rocblas_sgemv blas2/rocblas_sgemv", output)
        self.assertIn("blas3 rocblas_sgemm blas3/rocblas_sgemm", output)
        self.assertIn("status=listed", output)

    def test_run_all_level_and_operator_filters(self):
        output = self.run_command(["./run_all.sh", "--list", "--level", "blas3", "--operator", "sgemm"])
        self.assertIn("level_filter=blas3", output)
        self.assertIn("operator_filter=sgemm", output)
        self.assertIn("blas3 rocblas_sgemm blas3/rocblas_sgemm", output)
        self.assertIn("blas3 rocblas_sgemm_batched blas3/rocblas_sgemm_batched", output)
        self.assertIn("operator_count=2", output)
        self.assertIn("status=listed", output)

    def test_run_all_defaults_to_terminal_only(self):
        with open(os.path.join(REPO_ROOT, "run_all.sh"), "r") as handle:
            source = handle.read()
        forbidden = ["> results", "tee results", "ofstream", "fopen", "freopen"]
        self.assertEqual([], [token for token in forbidden if token in source])
        self.assertIn("This script does not write result files.", source)
        self.assertIn("Summary", source)
        self.assertIn("failed_operator_count", source)
        self.assertIn("SUMMARY_ROWS", source)
        self.assertNotIn("mktemp", source)
        self.assertNotIn("tee ", source)

    def test_run_all_real_sgemm_summary(self):
        env = os.environ.copy()
        env.update({
            "ROCBLAS_TEST_M": "8",
            "ROCBLAS_TEST_N": "8",
            "ROCBLAS_TEST_K": "4",
            "ROCBLAS_TEST_BATCH_COUNT": "2",
            "ROCBLAS_TEST_WARMUP_ITERS": "1",
            "ROCBLAS_TEST_ITERS": "1",
            "ROCBLAS_TEST_TOLERANCE": "1e-3",
        })
        output = subprocess.check_output(
            ["./run_all.sh", "--level", "blas3", "--operator", "sgemm"],
            cwd=REPO_ROOT,
            env=env,
            universal_newlines=True,
        )
        self.assertIn("Summary", output)
        self.assertIn("group", output)
        self.assertIn("operator", output)
        self.assertIn("precision", output)
        self.assertIn("variant", output)
        self.assertIn("elapsed_ms", output)
        self.assertIn("gflops", output)
        self.assertIn("relative_error", output)
        self.assertIn("blas3/gemm", output)
        self.assertIn("rocblas_sgemm", output)
        self.assertIn("rocblas_sgemm_batched", output)
        self.assertIn("status=pass", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
