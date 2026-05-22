#!/usr/bin/env python3
#
# Generate the first-scope rocBLAS operator manifest and directory stubs.
#
# M1 intentionally creates readable placeholders only. Later milestones fill in
# real rocBLAS calls, timing, and reference checks per operator family.

from __future__ import print_function

import argparse
import json
import os
import re
import stat
import sys


DEFAULT_HEADER = "/usr/local/include/rocblas/internal/rocblas-functions.h"
DEFAULT_MANIFEST = "operator_manifest.json"
GENERATOR_PATH = "tools/generate_operators.py"


BLAS1_OPS = (
    "scal",
    "copy",
    "dotu",
    "dotc",
    "dot",
    "swap",
    "axpy",
    "asum",
    "nrm2",
    "amax",
    "amin",
    "rotmg",
    "rotm",
    "rotg",
    "rot",
)

BLAS2_OPS = (
    "gbmv",
    "gemv",
    "hbmv",
    "hemv",
    "her2",
    "her",
    "hpmv",
    "hpr2",
    "hpr",
    "sbmv",
    "spmv",
    "spr2",
    "spr",
    "symv",
    "syr2",
    "syr",
    "tbmv",
    "tbsv",
    "tpmv",
    "tpsv",
    "trmv",
    "trsv",
    "geru",
    "gerc",
    "ger",
)

BLAS3_OPS = (
    "trmm_outofplace",
    "her2k",
    "herkx",
    "hemm",
    "herk",
    "symm",
    "syr2k",
    "syrkx",
    "syrk",
    "trmm",
    "trtri",
    "trsm",
    "gemm",
    "dgmm",
    "geam",
)


BASE_OP_LEVEL = {}
for _op in BLAS1_OPS:
    BASE_OP_LEVEL[_op] = "blas1"
for _op in BLAS2_OPS:
    BASE_OP_LEVEL[_op] = "blas2"
for _op in BLAS3_OPS:
    BASE_OP_LEVEL[_op] = "blas3"

BASE_OPS_BY_LENGTH = sorted(BASE_OP_LEVEL.keys(), key=lambda item: (-len(item), item))

DECLARATION_RE = re.compile(
    r"ROCBLAS_EXPORT\s+rocblas_status\s+"
    r"(?P<name>rocblas_[A-Za-z0-9_]+)\s*\("
    r"(?P<params>[^;]*)\)\s*;",
    re.MULTILINE | re.DOTALL,
)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Parse rocblas-functions.h and generate first-scope operator stubs."
    )
    parser.add_argument(
        "--header",
        default=os.environ.get("ROCBLAS_FUNCTIONS_HEADER", DEFAULT_HEADER),
        help="Path to rocblas-functions.h. Defaults to ROCBLAS_FUNCTIONS_HEADER or {0}.".format(
            DEFAULT_HEADER
        ),
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help="Manifest path for --write. Defaults to {0}.".format(DEFAULT_MANIFEST),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print counts and deferred entries without writing files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the manifest JSON to stdout.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write the manifest and per-operator directory stubs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite generated files when their content differs.",
    )
    parser.add_argument(
        "--level",
        choices=("blas1", "blas2", "blas3"),
        default=None,
        help="When writing files, restrict generated operator directories to one BLAS level.",
    )
    args = parser.parse_args(argv)
    if args.dry_run and args.write:
        parser.error("--dry-run and --write cannot be used together")
    return args


def read_text(path):
    with open(path, "r") as handle:
        return handle.read()


def write_text(path, content, force):
    if os.path.exists(path):
        existing = read_text(path)
        if existing == content:
            return "unchanged"
        if not force:
            raise RuntimeError(
                "Refusing to overwrite existing file without --force: {0}".format(path)
            )
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(path, "w") as handle:
        handle.write(content)
    return "written"


def make_executable(path):
    mode = os.stat(path).st_mode
    os.chmod(path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def line_number_for_offset(text, offset):
    return text.count("\n", 0, offset) + 1


def normalize_prototype(prototype):
    return re.sub(r"\s+", " ", prototype).strip()


def parse_declarations(header_path):
    text = read_text(header_path)
    declarations = []
    seen = set()
    duplicates = []

    for match in DECLARATION_RE.finditer(text):
        name = match.group("name")
        prototype = normalize_prototype(match.group(0))
        entry = {
            "name": name,
            "line": line_number_for_offset(text, match.start()),
            "prototype": prototype,
        }
        if name in seen:
            duplicates.append(entry)
            continue
        seen.add(name)
        declarations.append(entry)

    return declarations, duplicates


def hard_exclusion_reason(name):
    if "_strided_batched" in name:
        return "strided_batched"
    if name.endswith("_64") or "_64_" in name:
        return "api_64"
    if name.endswith("_ex") or "_ex_" in name or name.endswith("_ext2") or "_ext_" in name:
        return "ex_api"
    if "kernel_name" in name:
        return "kernel_name_helper"
    if "get_version" in name:
        return "version_helper"
    if "workspace" in name:
        return "workspace_helper"
    return None


def deferred_reason(name):
    if "device_malloc" in name:
        return "auxiliary_device_malloc"
    if "memory_size_query" in name:
        return "auxiliary_memory_size_query"
    if "device_memory_size" in name:
        return "auxiliary_device_memory_size"
    if "optimal_device_memory_size" in name:
        return "auxiliary_device_memory_size"
    return None


def split_variant(core):
    if core.endswith("_batched"):
        return core[:-len("_batched")], "batched"
    return core, "standard"


def classify_function(name):
    core = name[len("rocblas_"):]
    op_core, variant = split_variant(core)

    for base_op in BASE_OPS_BY_LENGTH:
        if op_core.endswith(base_op):
            precision_prefix = op_core[:-len(base_op)]
            level = BASE_OP_LEVEL[base_op]
            operator_dir = os.path.join(level, name)
            source_file = os.path.join(operator_dir, "{0}_test.cpp".format(name))
            return {
                "name": name,
                "level": level,
                "base_op": base_op,
                "precision_prefix": precision_prefix,
                "variant": variant,
                "operator_dir": operator_dir,
                "operator_path": operator_dir,
                "source_file": source_file,
                "source_path": source_file,
            }

    return {
        "name": name,
        "level": "unknown",
        "base_op": op_core,
        "precision_prefix": "",
        "variant": variant,
        "operator_dir": None,
        "source_file": None,
    }


def group_counts(entries, key_name):
    counts = {}
    for entry in entries:
        key = entry[key_name]
        counts[key] = counts.get(key, 0) + 1
    return counts


def read_rocblas_version(header_path):
    directory = os.path.dirname(os.path.abspath(header_path))
    candidates = [
        os.path.join(directory, "rocblas-version.h"),
        os.path.join(os.path.dirname(directory), "rocblas-version.h"),
    ]
    version = {
        "major": None,
        "minor": None,
        "patch": None,
        "tweak": None,
        "commit_id": None,
        "source_file": None,
        "string": None,
    }
    define_names = {
        "ROCBLAS_VERSION_MAJOR": "major",
        "ROCBLAS_VERSION_MINOR": "minor",
        "ROCBLAS_VERSION_PATCH": "patch",
        "ROCBLAS_VERSION_TWEAK": "tweak",
        "ROCBLAS_VERSION_COMMIT_ID": "commit_id",
    }

    for candidate in candidates:
        if not os.path.exists(candidate):
            continue
        text = read_text(candidate)
        for define_name, field_name in define_names.items():
            match = re.search(r"^\s*#define\s+{0}\s*(.*)$".format(define_name), text, re.MULTILINE)
            if match:
                version[field_name] = match.group(1).strip()
        version["source_file"] = candidate
        break

    if version["major"] is not None and version["minor"] is not None and version["patch"] is not None:
        version["string"] = "{0}.{1}.{2}".format(
            version["major"], version["minor"], version["patch"]
        )

    return version


def build_manifest(header_path):
    header_path = os.path.abspath(header_path)
    declarations, duplicates = parse_declarations(header_path)
    hard_excluded = []
    first_scope = []
    deferred = []
    unknown = []
    operators = []

    for declaration in declarations:
        name = declaration["name"]
        hard_reason = hard_exclusion_reason(name)
        if hard_reason:
            excluded_entry = dict(declaration)
            excluded_entry["reason"] = hard_reason
            hard_excluded.append(excluded_entry)
            continue

        first_scope.append(declaration)
        deferred_entry_reason = deferred_reason(name)
        if deferred_entry_reason:
            deferred_entry = dict(declaration)
            deferred_entry["reason"] = deferred_entry_reason
            deferred_entry["status"] = "deferred"
            deferred.append(deferred_entry)
            continue

        metadata = classify_function(name)
        operator_entry = dict(metadata)
        operator_entry["line"] = declaration["line"]
        operator_entry["prototype"] = declaration["prototype"]
        if metadata["level"] == "unknown":
            operator_entry["reason"] = "unclassified_base_op"
            operator_entry["status"] = "unknown"
            unknown.append(operator_entry)
        else:
            operators.append(operator_entry)

    levels = {
        "blas1": [],
        "blas2": [],
        "blas3": [],
    }
    for operator_entry in operators:
        levels[operator_entry["level"]].append(operator_entry)

    for level in levels:
        levels[level] = sorted(levels[level], key=lambda entry: entry["name"])

    operators = sorted(operators, key=lambda entry: entry["name"])
    hard_excluded = sorted(hard_excluded, key=lambda entry: (entry["reason"], entry["name"]))
    deferred = sorted(deferred, key=lambda entry: (entry["reason"], entry["name"]))
    unknown = sorted(unknown, key=lambda entry: entry["name"])

    hard_excluded_by_reason = group_counts(hard_excluded, "reason")
    deferred_by_reason = group_counts(deferred, "reason")
    operator_by_base_op = group_counts(operators, "base_op")
    operator_by_variant = group_counts(operators, "variant")

    manifest = {
        "schema_version": 1,
        "generator": GENERATOR_PATH,
        "generated_at_utc": None,
        "source_header": header_path,
        "rocblas_version": read_rocblas_version(header_path),
        "filters": {
            "hard_excluded_from_first_scope": [
                "strided_batched",
                "api_64",
                "ex_api",
                "kernel_name_helper",
                "version_helper",
                "workspace_helper",
            ],
            "deferred_not_generated": [
                "auxiliary_device_malloc",
                "auxiliary_memory_size_query",
                "auxiliary_device_memory_size",
                "unclassified_base_op",
            ],
            "generated_variants": [
                "standard",
                "batched",
            ],
        },
        "counts": {
            "raw_declaration_total": len(declarations) + len(duplicates),
            "declared_total": len(declarations),
            "duplicate_total": len(duplicates),
            "hard_excluded_total": len(hard_excluded),
            "first_scope_total": len(first_scope),
            "first_scope": len(operators),
            "generated_operator_total": len(operators),
            "generated_operator": len(operators),
            "blas1": len(levels["blas1"]),
            "blas2": len(levels["blas2"]),
            "blas3": len(levels["blas3"]),
            "filtered": len(hard_excluded) + len(unknown),
            "deferred_total": len(deferred),
            "unknown_total": len(unknown),
        },
        "breakdown": {
            "hard_excluded_by_reason": hard_excluded_by_reason,
            "deferred_by_reason": deferred_by_reason,
            "operator_by_base_op": operator_by_base_op,
            "operator_by_variant": operator_by_variant,
        },
        "levels": levels,
        "operators": operators,
        "deferred": deferred,
        "unknown": unknown,
        "hard_excluded": hard_excluded,
        "duplicates": duplicates,
    }
    return manifest


def cmake_content(operator_entry):
    name = operator_entry["name"]
    source = os.path.basename(operator_entry["source_file"])
    level_include = ""
    if operator_entry["level"] == "blas1":
        level_include = '    "${_rocblas_test_root}/blas1/common"\n'
    elif operator_entry["level"] == "blas2":
        level_include = '    "${_rocblas_test_root}/blas2/common"\n'
    elif operator_entry["level"] == "blas3":
        level_include = '    "${_rocblas_test_root}/blas3/common"\n'
    return """cmake_minimum_required(VERSION 3.18)

set(_rocblas_test_root "${{CMAKE_CURRENT_LIST_DIR}}/../..")
set(_rocblas_test_paths "${{_rocblas_test_root}}/cmake/rocblas_test_paths.cmake")

if(NOT EXISTS "${{_rocblas_test_paths}}")
    message(FATAL_ERROR "Missing shared path configuration: ${{_rocblas_test_paths}}")
endif()

include("${{_rocblas_test_paths}}")

if(DEFINED ROCM_PATH AND NOT "${{ROCM_PATH}}" STREQUAL "")
    list(PREPEND CMAKE_PREFIX_PATH
        "${{ROCM_PATH}}"
        "${{ROCM_PATH}}/hip"
        "${{ROCM_PATH}}/lib/cmake"
    )
endif()

project({name}_test LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

if(DEFINED ROCBLAS_LIBRARY AND NOT "${{ROCBLAS_LIBRARY}}" STREQUAL "")
    set(_rocblas_library "${{ROCBLAS_LIBRARY}}")
elseif(DEFINED ROCBLAS_LIBRARY_DIR AND NOT "${{ROCBLAS_LIBRARY_DIR}}" STREQUAL "")
    set(_rocblas_library "${{ROCBLAS_LIBRARY_DIR}}/librocblas.so")
else()
    message(FATAL_ERROR "Shared path configuration must define ROCBLAS_LIBRARY or ROCBLAS_LIBRARY_DIR.")
endif()

add_executable({name}_test {source})

set_source_files_properties({source} PROPERTIES LANGUAGE HIP)

target_include_directories({name}_test PRIVATE
    "${{_rocblas_test_root}}/common"
{level_include}    "${{ROCBLAS_INCLUDE_DIR}}"
)

target_compile_definitions({name}_test PRIVATE
    ROCBLAS_OPERATOR_NAME="{name}"
    ROCBLAS_OPERATOR_LEVEL="{level}"
    ROCBLAS_OPERATOR_BASE_OP="{base_op}"
    ROCBLAS_OPERATOR_VARIANT="{variant}"
    ROCBLAS_OPERATOR_PRECISION_PREFIX="{precision_prefix}"
)

rocblas_test_apply_paths({name}_test)

if(DEFINED ROCBLAS_LIBRARY_DIR AND NOT "${{ROCBLAS_LIBRARY_DIR}}" STREQUAL "")
    set_target_properties({name}_test PROPERTIES
        BUILD_RPATH "${{ROCBLAS_LIBRARY_DIR}}"
        INSTALL_RPATH "${{ROCBLAS_LIBRARY_DIR}}"
    )
endif()
""".format(
        name=name,
        source=source,
        level_include=level_include,
        level=operator_entry["level"],
        base_op=operator_entry["base_op"],
        variant=operator_entry["variant"],
        precision_prefix=operator_entry["precision_prefix"],
    )


def run_sh_content(operator_entry):
    name = operator_entry["name"]
    return """#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
REPO_ROOT="$(cd "${{SCRIPT_DIR}}/../.." && pwd)"

OPERATOR_NAME="{name}"
OPERATOR_LEVEL="{level}"
OPERATOR_BASE_OP="{base_op}"
OPERATOR_VARIANT="{variant}"
OPERATOR_PRECISION_PREFIX="{precision_prefix}"

SIZE_N="${{SIZE_N:-1024}}"
BATCH_COUNT="${{BATCH_COUNT:-8}}"
BUILD_DIR="${{BUILD_DIR:-${{SCRIPT_DIR}}/build}}"

if [ -f "${{REPO_ROOT}}/config/rocblas-test.env" ]; then
    # shellcheck disable=SC1091
    source "${{REPO_ROOT}}/config/rocblas-test.env"
fi

CMAKE_BIN="${{CMAKE_BIN:-cmake}}"

"${{CMAKE_BIN}}" -S "${{SCRIPT_DIR}}" -B "${{BUILD_DIR}}" -DCMAKE_BUILD_TYPE="${{ROCBLAS_TEST_BUILD_TYPE:-Release}}"
"${{CMAKE_BIN}}" --build "${{BUILD_DIR}}"
"${{BUILD_DIR}}/{name}_test"
""".format(
        name=name,
        level=operator_entry["level"],
        base_op=operator_entry["base_op"],
        variant=operator_entry["variant"],
        precision_prefix=operator_entry["precision_prefix"],
    )


TYPE_BY_PREFIX = {
    "s": "float",
    "d": "double",
    "c": "rocblas_float_complex",
    "z": "rocblas_double_complex",
    "h": "rocblas_half",
    "bf": "rocblas_bfloat16",
}


def blas1_precision_label(operator_entry):
    prefix = operator_entry["precision_prefix"]
    base_op = operator_entry["base_op"]
    if base_op in ("amax", "amin"):
        return {
            "is": "float",
            "id": "double",
            "ic": "complex_float",
            "iz": "complex_double",
        }[prefix]
    if base_op in ("asum", "nrm2"):
        return {
            "s": "float",
            "d": "double",
            "sc": "complex_float",
            "dz": "complex_double",
        }[prefix]
    if base_op == "scal":
        return {
            "s": "float",
            "d": "double",
            "c": "complex_float",
            "z": "complex_double",
            "cs": "complex_float_real_alpha",
            "zd": "complex_double_real_alpha",
        }[prefix]
    if base_op == "rot":
        return {
            "s": "float",
            "d": "double",
            "c": "complex_float",
            "cs": "complex_float_real_s",
            "z": "complex_double",
            "zd": "complex_double_real_s",
        }[prefix]
    if base_op in ("rotg", "rotm", "rotmg"):
        return {
            "s": "float",
            "d": "double",
            "c": "complex_float",
            "z": "complex_double",
        }[prefix]
    return {
        "s": "float",
        "d": "double",
        "c": "complex_float",
        "z": "complex_double",
        "h": "half",
        "bf": "bfloat16",
    }[prefix]


def blas1_vector_type(operator_entry):
    prefix = operator_entry["precision_prefix"]
    base_op = operator_entry["base_op"]
    if base_op in ("amax", "amin"):
        return {
            "is": "float",
            "id": "double",
            "ic": "rocblas_float_complex",
            "iz": "rocblas_double_complex",
        }[prefix]
    if base_op in ("asum", "nrm2"):
        return {
            "s": "float",
            "d": "double",
            "sc": "rocblas_float_complex",
            "dz": "rocblas_double_complex",
        }[prefix]
    if base_op == "scal":
        return {
            "s": "float",
            "d": "double",
            "c": "rocblas_float_complex",
            "z": "rocblas_double_complex",
            "cs": "rocblas_float_complex",
            "zd": "rocblas_double_complex",
        }[prefix]
    if base_op == "rot":
        return {
            "s": "float",
            "d": "double",
            "c": "rocblas_float_complex",
            "cs": "rocblas_float_complex",
            "z": "rocblas_double_complex",
            "zd": "rocblas_double_complex",
        }[prefix]
    return TYPE_BY_PREFIX[prefix]


def blas1_alpha_type(operator_entry):
    prefix = operator_entry["precision_prefix"]
    base_op = operator_entry["base_op"]
    if base_op == "scal":
        return {
            "s": "float",
            "d": "double",
            "c": "rocblas_float_complex",
            "z": "rocblas_double_complex",
            "cs": "float",
            "zd": "double",
        }[prefix]
    return blas1_vector_type(operator_entry)


def blas1_result_type(operator_entry):
    prefix = operator_entry["precision_prefix"]
    base_op = operator_entry["base_op"]
    if base_op in ("dot", "dotu", "dotc"):
        return blas1_vector_type(operator_entry)
    if base_op in ("asum", "nrm2"):
        return {
            "s": "float",
            "d": "double",
            "sc": "float",
            "dz": "double",
        }[prefix]
    if base_op in ("amax", "amin"):
        return "rocblas_int"
    raise RuntimeError("No scalar result type for {0}".format(operator_entry["name"]))


def blas1_rot_types(operator_entry):
    prefix = operator_entry["precision_prefix"]
    return {
        "s": ("float", "float", "float"),
        "d": ("double", "double", "double"),
        "c": ("rocblas_float_complex", "float", "rocblas_float_complex"),
        "cs": ("rocblas_float_complex", "float", "float"),
        "z": ("rocblas_double_complex", "double", "rocblas_double_complex"),
        "zd": ("rocblas_double_complex", "double", "double"),
    }[prefix]


def blas1_rotg_types(operator_entry):
    prefix = operator_entry["precision_prefix"]
    return {
        "s": ("float", "float", "float"),
        "d": ("double", "double", "double"),
        "c": ("rocblas_float_complex", "float", "rocblas_float_complex"),
        "z": ("rocblas_double_complex", "double", "rocblas_double_complex"),
    }[prefix]


def blas1_call_expression(operator_entry):
    name = operator_entry["name"]
    base_op = operator_entry["base_op"]
    variant = operator_entry["variant"]

    if base_op == "scal":
        data_type = blas1_vector_type(operator_entry)
        alpha_type = blas1_alpha_type(operator_entry)
        helper = "run_scal_batched" if variant == "batched" else "run_scal"
        return "rocblas_blas1_bench::{helper}<{data_type}, {alpha_type}>".format(
            helper=helper, data_type=data_type, alpha_type=alpha_type
        )
    if base_op == "copy":
        data_type = blas1_vector_type(operator_entry)
        helper = "run_copy_batched" if variant == "batched" else "run_copy"
        return "rocblas_blas1_bench::{helper}<{data_type}>".format(
            helper=helper, data_type=data_type
        )
    if base_op == "axpy":
        data_type = blas1_vector_type(operator_entry)
        alpha_type = blas1_alpha_type(operator_entry)
        helper = "run_axpy_batched" if variant == "batched" else "run_axpy"
        return "rocblas_blas1_bench::{helper}<{data_type}, {alpha_type}>".format(
            helper=helper, data_type=data_type, alpha_type=alpha_type
        )
    if base_op == "swap":
        data_type = blas1_vector_type(operator_entry)
        helper = "run_swap_batched" if variant == "batched" else "run_swap"
        return "rocblas_blas1_bench::{helper}<{data_type}>".format(
            helper=helper, data_type=data_type
        )
    if base_op in ("dot", "dotu", "dotc"):
        data_type = blas1_vector_type(operator_entry)
        result_type = blas1_result_type(operator_entry)
        helper = "run_dot_batched" if variant == "batched" else "run_dot"
        conjugate = "true" if base_op == "dotc" else "false"
        return "rocblas_blas1_bench::{helper}<{data_type}, {result_type}>".format(
            helper=helper, data_type=data_type, result_type=result_type
        ), conjugate
    if base_op in ("asum", "nrm2"):
        data_type = blas1_vector_type(operator_entry)
        result_type = blas1_result_type(operator_entry)
        helper = "run_reduction_batched" if variant == "batched" else "run_reduction"
        return "rocblas_blas1_bench::{helper}<{data_type}, {result_type}>".format(
            helper=helper, data_type=data_type, result_type=result_type
        )
    if base_op in ("amax", "amin"):
        data_type = blas1_vector_type(operator_entry)
        helper = "run_index_reduction_batched" if variant == "batched" else "run_index_reduction"
        return "rocblas_blas1_bench::{helper}<{data_type}>".format(
            helper=helper, data_type=data_type
        )
    if base_op == "rot":
        data_type, c_type, s_type = blas1_rot_types(operator_entry)
        helper = "run_rot_batched" if variant == "batched" else "run_rot"
        return "rocblas_blas1_bench::{helper}<{data_type}, {c_type}, {s_type}>".format(
            helper=helper, data_type=data_type, c_type=c_type, s_type=s_type
        )
    if base_op == "rotg":
        a_type, c_type, s_type = blas1_rotg_types(operator_entry)
        helper = "run_rotg_batched" if variant == "batched" else "run_rotg"
        return "rocblas_blas1_bench::{helper}<{a_type}, {c_type}, {s_type}>".format(
            helper=helper, a_type=a_type, c_type=c_type, s_type=s_type
        )
    if base_op == "rotm":
        data_type = TYPE_BY_PREFIX[operator_entry["precision_prefix"]]
        helper = "run_rotm_batched" if variant == "batched" else "run_rotm"
        return "rocblas_blas1_bench::{helper}<{data_type}>".format(
            helper=helper, data_type=data_type
        )
    if base_op == "rotmg":
        data_type = TYPE_BY_PREFIX[operator_entry["precision_prefix"]]
        helper = "run_rotmg_batched" if variant == "batched" else "run_rotmg"
        return "rocblas_blas1_bench::{helper}<{data_type}>".format(
            helper=helper, data_type=data_type
        )
    raise RuntimeError("Unsupported BLAS1 operator: {0}".format(name))


def blas1_lambda_parameters(operator_entry):
    base_op = operator_entry["base_op"]
    variant = operator_entry["variant"]
    if base_op == "scal":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int n, auto alpha, auto x, rocblas_int incx, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, n, alpha, x, incx, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int n, auto alpha, auto x, rocblas_int incx) "
            "{ return {name}(handle, n, alpha, x, incx); }"
        )
    if base_op == "copy":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, "
                "rocblas_int incy, rocblas_int batch_count) "
                "{ return {name}(handle, n, x, incx, y, incy, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, rocblas_int incy) "
            "{ return {name}(handle, n, x, incx, y, incy); }"
        )
    if base_op in ("axpy",):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int n, auto alpha, auto x, rocblas_int incx, "
                "auto y, rocblas_int incy, rocblas_int batch_count) "
                "{ return {name}(handle, n, alpha, x, incx, y, incy, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int n, auto alpha, auto x, rocblas_int incx, auto y, rocblas_int incy) "
            "{ return {name}(handle, n, alpha, x, incx, y, incy); }"
        )
    if base_op == "swap":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, "
                "rocblas_int incy, rocblas_int batch_count) "
                "{ return {name}(handle, n, x, incx, y, incy, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, rocblas_int incy) "
            "{ return {name}(handle, n, x, incx, y, incy); }"
        )
    if base_op in ("dot", "dotu", "dotc"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, "
                "rocblas_int incy, rocblas_int batch_count, auto result) "
                "{ return {name}(handle, n, x, incx, y, incy, batch_count, result); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, "
            "rocblas_int incy, auto result) "
            "{ return {name}(handle, n, x, incx, y, incy, result); }"
        )
    if base_op in ("asum", "nrm2", "amax", "amin"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, "
                "rocblas_int batch_count, auto result) "
                "{ return {name}(handle, n, x, incx, batch_count, result); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto result) "
            "{ return {name}(handle, n, x, incx, result); }"
        )
    if base_op == "rot":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, "
                "rocblas_int incy, auto c, auto s, rocblas_int batch_count) "
                "{ return {name}(handle, n, x, incx, y, incy, c, s, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, "
            "rocblas_int incy, auto c, auto s) "
            "{ return {name}(handle, n, x, incx, y, incy, c, s); }"
        )
    if base_op == "rotg":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, auto a, auto b, auto c, auto s, rocblas_int batch_count) "
                "{ return {name}(handle, a, b, c, s, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, auto a, auto b, auto c, auto s) "
            "{ return {name}(handle, a, b, c, s); }"
        )
    if base_op == "rotm":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, "
                "rocblas_int incy, auto param, rocblas_int batch_count) "
                "{ return {name}(handle, n, x, incx, y, incy, param, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, "
            "rocblas_int incy, auto param) "
            "{ return {name}(handle, n, x, incx, y, incy, param); }"
        )
    if base_op == "rotmg":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, auto d1, auto d2, auto x1, auto y1, auto param, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, d1, d2, x1, y1, param, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, auto d1, auto d2, auto x1, auto y1, auto param) "
            "{ return {name}(handle, d1, d2, x1, y1, param); }"
        )
    raise RuntimeError("Unsupported BLAS1 operator: {0}".format(operator_entry["name"]))


def blas1_source_content(operator_entry):
    name = operator_entry["name"]
    base_op = operator_entry["base_op"]
    precision = blas1_precision_label(operator_entry)
    variant = operator_entry["variant"]
    call_target = blas1_call_expression(operator_entry)
    extra_arg = ""
    if isinstance(call_target, tuple):
        call_target, conjugate = call_target
        extra_arg = ", {0}".format(conjugate)
    if base_op in ("asum", "nrm2", "amax", "amin"):
        extra_arg = ', "{0}"'.format(base_op)
    lambda_text = blas1_lambda_parameters(operator_entry).replace("{name}", name)

    return """#include "blas1_test_common.hpp"

#include <exception>
#include <iostream>

// Terminal report fields: elapsed_ms, gflops, relative_error, status.

int main()
{{
    try
    {{
        auto call = {lambda_text};
        return {call_target}(ROCBLAS_OPERATOR_NAME,
                             ROCBLAS_OPERATOR_PRECISION_PREFIX,
                             ROCBLAS_OPERATOR_VARIANT{extra_arg},
                             call);
    }}
    catch(const std::exception& ex)
    {{
        std::cerr << ROCBLAS_OPERATOR_NAME << " failed: " << ex.what() << '\\n';
        rocblas_test::TerminalReport report(ROCBLAS_OPERATOR_NAME,
                                            "blas1",
                                            "{precision}",
                                            "{variant}",
                                            "error",
                                            0.0,
                                            0.0,
                                            1.0,
                                            false);
        rocblas_test::print_terminal_report(report);
        return 1;
    }}
}}
""".format(
        lambda_text=lambda_text,
        call_target=call_target,
        extra_arg=extra_arg,
        precision=precision,
        variant=variant,
    )


def blas2_precision_label(operator_entry):
    return {
        "s": "float",
        "d": "double",
        "c": "complex_float",
        "z": "complex_double",
    }[operator_entry["precision_prefix"]]


def blas2_data_type(operator_entry):
    return {
        "s": "float",
        "d": "double",
        "c": "rocblas_float_complex",
        "z": "rocblas_double_complex",
    }[operator_entry["precision_prefix"]]


def blas2_real_type(operator_entry):
    return {
        "s": "float",
        "d": "double",
        "c": "float",
        "z": "double",
    }[operator_entry["precision_prefix"]]


def blas2_scalar_type(operator_entry):
    if operator_entry["base_op"] in ("her", "hpr"):
        return blas2_real_type(operator_entry)
    return blas2_data_type(operator_entry)


def blas2_helper_name(operator_entry):
    base_op = operator_entry["base_op"]
    batched = operator_entry["variant"] == "batched"
    suffix = "_batched" if batched else ""
    if base_op == "gemv":
        return "run_gemv" + suffix
    if base_op == "gbmv":
        return "run_gbmv" + suffix
    if base_op in ("symv", "hemv"):
        return "run_symv" + suffix
    if base_op in ("sbmv", "hbmv"):
        return "run_band_symv" + suffix
    if base_op in ("spmv", "hpmv"):
        return "run_packed_mv" + suffix
    if base_op in ("ger", "geru", "gerc"):
        return "run_ger" + suffix
    if base_op in ("syr", "her"):
        return "run_rank1" + suffix
    if base_op in ("syr2", "her2"):
        return "run_rank2" + suffix
    if base_op in ("spr", "hpr"):
        return "run_packed_rank1" + suffix
    if base_op in ("spr2", "hpr2"):
        return "run_packed_rank2" + suffix
    if base_op in ("trmv", "trsv"):
        return "run_trx" + suffix
    if base_op in ("tbmv", "tbsv"):
        return "run_tbx" + suffix
    if base_op in ("tpmv", "tpsv"):
        return "run_tpx" + suffix
    raise RuntimeError("Unsupported BLAS2 operator: {0}".format(operator_entry["name"]))


def blas2_call_expression(operator_entry):
    helper = blas2_helper_name(operator_entry)
    data_type = blas2_data_type(operator_entry)
    base_op = operator_entry["base_op"]
    if base_op in (
        "gemv",
        "gbmv",
        "symv",
        "hemv",
        "sbmv",
        "hbmv",
        "spmv",
        "hpmv",
        "ger",
        "geru",
        "gerc",
        "syr",
        "her",
        "syr2",
        "her2",
        "spr",
        "hpr",
        "spr2",
        "hpr2",
    ):
        return "rocblas_blas2_bench::{0}<{1}, {2}>".format(
            helper, data_type, blas2_scalar_type(operator_entry)
        )
    return "rocblas_blas2_bench::{0}<{1}>".format(helper, data_type)


def blas2_lambda_parameters(operator_entry):
    base_op = operator_entry["base_op"]
    variant = operator_entry["variant"]
    if base_op == "gemv":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_operation trans, rocblas_int m, rocblas_int n, "
                "auto alpha, auto A, rocblas_int lda, auto x, rocblas_int incx, auto beta, "
                "auto y, rocblas_int incy, rocblas_int batch_count) "
                "{ return {name}(handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_operation trans, rocblas_int m, rocblas_int n, "
            "auto alpha, auto A, rocblas_int lda, auto x, rocblas_int incx, auto beta, "
            "auto y, rocblas_int incy) "
            "{ return {name}(handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy); }"
        )
    if base_op == "gbmv":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_operation trans, rocblas_int m, rocblas_int n, "
                "rocblas_int kl, rocblas_int ku, auto alpha, auto A, rocblas_int lda, auto x, "
                "rocblas_int incx, auto beta, auto y, rocblas_int incy, rocblas_int batch_count) "
                "{ return {name}(handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_operation trans, rocblas_int m, rocblas_int n, "
            "rocblas_int kl, rocblas_int ku, auto alpha, auto A, rocblas_int lda, auto x, "
            "rocblas_int incx, auto beta, auto y, rocblas_int incy) "
            "{ return {name}(handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy); }"
        )
    if base_op in ("symv", "hemv"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto A, "
                "rocblas_int lda, auto x, rocblas_int incx, auto beta, auto y, rocblas_int incy, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto A, "
            "rocblas_int lda, auto x, rocblas_int incx, auto beta, auto y, rocblas_int incy) "
            "{ return {name}(handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy); }"
        )
    if base_op in ("sbmv", "hbmv"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, rocblas_int k, "
                "auto alpha, auto A, rocblas_int lda, auto x, rocblas_int incx, auto beta, "
                "auto y, rocblas_int incy, rocblas_int batch_count) "
                "{ return {name}(handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, rocblas_int k, "
            "auto alpha, auto A, rocblas_int lda, auto x, rocblas_int incx, auto beta, "
            "auto y, rocblas_int incy) "
            "{ return {name}(handle, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy); }"
        )
    if base_op in ("spmv", "hpmv"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto AP, "
                "auto x, rocblas_int incx, auto beta, auto y, rocblas_int incy, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, uplo, n, alpha, AP, x, incx, beta, y, incy, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto AP, "
            "auto x, rocblas_int incx, auto beta, auto y, rocblas_int incy) "
            "{ return {name}(handle, uplo, n, alpha, AP, x, incx, beta, y, incy); }"
        )
    if base_op in ("ger", "geru", "gerc"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_int m, rocblas_int n, auto alpha, auto x, "
                "rocblas_int incx, auto y, rocblas_int incy, auto A, rocblas_int lda, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, m, n, alpha, x, incx, y, incy, A, lda, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_int m, rocblas_int n, auto alpha, auto x, "
            "rocblas_int incx, auto y, rocblas_int incy, auto A, rocblas_int lda) "
            "{ return {name}(handle, m, n, alpha, x, incx, y, incy, A, lda); }"
        )
    if base_op in ("syr", "her"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, "
                "rocblas_int incx, auto A, rocblas_int lda, rocblas_int batch_count) "
                "{ return {name}(handle, uplo, n, alpha, x, incx, A, lda, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, "
            "rocblas_int incx, auto A, rocblas_int lda) "
            "{ return {name}(handle, uplo, n, alpha, x, incx, A, lda); }"
        )
    if base_op in ("spr", "hpr"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, "
                "rocblas_int incx, auto AP, rocblas_int batch_count) "
                "{ return {name}(handle, uplo, n, alpha, x, incx, AP, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, "
            "rocblas_int incx, auto AP) "
            "{ return {name}(handle, uplo, n, alpha, x, incx, AP); }"
        )
    if base_op in ("syr2", "her2"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, "
                "rocblas_int incx, auto y, rocblas_int incy, auto A, rocblas_int lda, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, uplo, n, alpha, x, incx, y, incy, A, lda, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, "
            "rocblas_int incx, auto y, rocblas_int incy, auto A, rocblas_int lda) "
            "{ return {name}(handle, uplo, n, alpha, x, incx, y, incy, A, lda); }"
        )
    if base_op in ("spr2", "hpr2"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, "
                "rocblas_int incx, auto y, rocblas_int incy, auto AP, rocblas_int batch_count) "
                "{ return {name}(handle, uplo, n, alpha, x, incx, y, incy, AP, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, "
            "rocblas_int incx, auto y, rocblas_int incy, auto AP) "
            "{ return {name}(handle, uplo, n, alpha, x, incx, y, incy, AP); }"
        )
    if base_op in ("trmv", "trsv"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, "
                "rocblas_diagonal diag, rocblas_int n, auto A, rocblas_int lda, auto x, "
                "rocblas_int incx, rocblas_int batch_count) "
                "{ return {name}(handle, uplo, trans, diag, n, A, lda, x, incx, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, "
            "rocblas_diagonal diag, rocblas_int n, auto A, rocblas_int lda, auto x, rocblas_int incx) "
            "{ return {name}(handle, uplo, trans, diag, n, A, lda, x, incx); }"
        )
    if base_op in ("tbmv", "tbsv"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, "
                "rocblas_diagonal diag, rocblas_int n, rocblas_int k, auto A, rocblas_int lda, "
                "auto x, rocblas_int incx, rocblas_int batch_count) "
                "{ return {name}(handle, uplo, trans, diag, n, k, A, lda, x, incx, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, "
            "rocblas_diagonal diag, rocblas_int n, rocblas_int k, auto A, rocblas_int lda, "
            "auto x, rocblas_int incx) "
            "{ return {name}(handle, uplo, trans, diag, n, k, A, lda, x, incx); }"
        )
    if base_op in ("tpmv", "tpsv"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, "
                "rocblas_diagonal diag, rocblas_int n, auto AP, auto x, rocblas_int incx, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, uplo, trans, diag, n, AP, x, incx, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, "
            "rocblas_diagonal diag, rocblas_int n, auto AP, auto x, rocblas_int incx) "
            "{ return {name}(handle, uplo, trans, diag, n, AP, x, incx); }"
        )
    raise RuntimeError("Unsupported BLAS2 operator: {0}".format(operator_entry["name"]))


def blas2_source_content(operator_entry):
    name = operator_entry["name"]
    precision = blas2_precision_label(operator_entry)
    variant = operator_entry["variant"]
    call_target = blas2_call_expression(operator_entry)
    lambda_text = blas2_lambda_parameters(operator_entry).replace("{name}", name)

    return """#include "blas2_test_common.hpp"

#include <exception>
#include <iostream>

// Terminal report fields: elapsed_ms, gflops, relative_error, status.

int main()
{{
    try
    {{
        auto call = {lambda_text};
        return {call_target}(ROCBLAS_OPERATOR_NAME,
                             ROCBLAS_OPERATOR_PRECISION_PREFIX,
                             ROCBLAS_OPERATOR_VARIANT,
                             call);
    }}
    catch(const std::exception& ex)
    {{
        std::cerr << ROCBLAS_OPERATOR_NAME << " failed: " << ex.what() << '\\n';
        rocblas_test::TerminalReport report(ROCBLAS_OPERATOR_NAME,
                                            "blas2",
                                            "{precision}",
                                            "{variant}",
                                            "error",
                                            0.0,
                                            0.0,
                                            1.0,
                                            false);
        rocblas_test::print_terminal_report(report);
        return 1;
    }}
}}
""".format(
        lambda_text=lambda_text,
        call_target=call_target,
        precision=precision,
        variant=variant,
    )


def blas3_precision_label(operator_entry):
    return {
        "s": "float",
        "d": "double",
        "c": "complex_float",
        "z": "complex_double",
        "h": "half",
    }[operator_entry["precision_prefix"]]


def blas3_data_type(operator_entry):
    return {
        "s": "float",
        "d": "double",
        "c": "rocblas_float_complex",
        "z": "rocblas_double_complex",
        "h": "rocblas_half",
    }[operator_entry["precision_prefix"]]


def blas3_real_type(operator_entry):
    return {
        "s": "float",
        "d": "double",
        "c": "float",
        "z": "double",
        "h": "rocblas_half",
    }[operator_entry["precision_prefix"]]


def blas3_scalar_type(operator_entry):
    base_op = operator_entry["base_op"]
    if base_op in ("herk",):
        return blas3_real_type(operator_entry)
    return blas3_data_type(operator_entry)


def blas3_beta_type(operator_entry):
    base_op = operator_entry["base_op"]
    if base_op in ("herk", "her2k", "herkx"):
        return blas3_real_type(operator_entry)
    return blas3_data_type(operator_entry)


def blas3_helper_name(operator_entry):
    base_op = operator_entry["base_op"]
    suffix = "_batched" if operator_entry["variant"] == "batched" else ""
    if base_op == "gemm":
        return "run_gemm" + suffix
    if base_op in ("symm", "hemm"):
        return "run_symm" + suffix
    if base_op in ("syrk", "herk"):
        return "run_rankk" + suffix
    if base_op in ("syr2k", "her2k", "syrkx", "herkx"):
        return "run_rank2k" + suffix
    if base_op == "trmm":
        return "run_trmm" + suffix
    if base_op == "trmm_outofplace":
        return "run_trmm_outofplace" + suffix
    if base_op == "trsm":
        return "run_trsm" + suffix
    if base_op == "trtri":
        return "run_trtri" + suffix
    if base_op == "dgmm":
        return "run_dgmm" + suffix
    if base_op == "geam":
        return "run_geam" + suffix
    raise RuntimeError("Unsupported BLAS3 operator: {0}".format(operator_entry["name"]))


def blas3_call_expression(operator_entry):
    helper = blas3_helper_name(operator_entry)
    data_type = blas3_data_type(operator_entry)
    base_op = operator_entry["base_op"]
    if base_op in ("gemm", "symm", "hemm", "trmm", "trmm_outofplace", "trsm", "geam"):
        return "rocblas_blas3_bench::{0}<{1}, {2}>".format(
            helper, data_type, blas3_scalar_type(operator_entry)
        )
    if base_op in ("syrk", "herk", "syr2k", "her2k", "syrkx", "herkx"):
        return "rocblas_blas3_bench::{0}<{1}, {2}, {3}>".format(
            helper,
            data_type,
            blas3_scalar_type(operator_entry),
            blas3_beta_type(operator_entry),
        )
    if base_op in ("trtri", "dgmm"):
        return "rocblas_blas3_bench::{0}<{1}>".format(helper, data_type)
    raise RuntimeError("Unsupported BLAS3 operator: {0}".format(operator_entry["name"]))


def blas3_lambda_parameters(operator_entry):
    base_op = operator_entry["base_op"]
    variant = operator_entry["variant"]
    if base_op == "gemm":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, "
                "rocblas_int m, rocblas_int n, rocblas_int k, auto alpha, auto A, "
                "rocblas_int lda, auto B, rocblas_int ldb, auto beta, auto C, rocblas_int ldc, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, transA, transB, m, n, k, alpha, A, lda, B, ldb, "
                "beta, C, ldc, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, "
            "rocblas_int m, rocblas_int n, rocblas_int k, auto alpha, auto A, rocblas_int lda, "
            "auto B, rocblas_int ldb, auto beta, auto C, rocblas_int ldc) "
            "{ return {name}(handle, transA, transB, m, n, k, alpha, A, lda, B, ldb, "
            "beta, C, ldc); }"
        )
    if base_op in ("symm", "hemm"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_side side, rocblas_fill uplo, rocblas_int m, "
                "rocblas_int n, auto alpha, auto A, rocblas_int lda, auto B, rocblas_int ldb, "
                "auto beta, auto C, rocblas_int ldc, rocblas_int batch_count) "
                "{ return {name}(handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc, "
                "batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_side side, rocblas_fill uplo, rocblas_int m, "
            "rocblas_int n, auto alpha, auto A, rocblas_int lda, auto B, rocblas_int ldb, "
            "auto beta, auto C, rocblas_int ldc) "
            "{ return {name}(handle, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc); }"
        )
    if base_op in ("syrk", "herk"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation transA, "
                "rocblas_int n, rocblas_int k, auto alpha, auto A, rocblas_int lda, auto beta, "
                "auto C, rocblas_int ldc, rocblas_int batch_count) "
                "{ return {name}(handle, uplo, transA, n, k, alpha, A, lda, beta, C, ldc, "
                "batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation transA, "
            "rocblas_int n, rocblas_int k, auto alpha, auto A, rocblas_int lda, auto beta, "
            "auto C, rocblas_int ldc) "
            "{ return {name}(handle, uplo, transA, n, k, alpha, A, lda, beta, C, ldc); }"
        )
    if base_op in ("syr2k", "her2k", "syrkx", "herkx"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, "
                "rocblas_int n, rocblas_int k, auto alpha, auto A, rocblas_int lda, auto B, "
                "rocblas_int ldb, auto beta, auto C, rocblas_int ldc, rocblas_int batch_count) "
                "{ return {name}(handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc, "
                "batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, "
            "rocblas_int n, rocblas_int k, auto alpha, auto A, rocblas_int lda, auto B, "
            "rocblas_int ldb, auto beta, auto C, rocblas_int ldc) "
            "{ return {name}(handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc); }"
        )
    if base_op in ("trmm", "trsm"):
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_side side, rocblas_fill uplo, "
                "rocblas_operation transA, rocblas_diagonal diag, rocblas_int m, rocblas_int n, "
                "auto alpha, auto A, rocblas_int lda, auto B, rocblas_int ldb, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, side, uplo, transA, diag, m, n, alpha, A, lda, B, ldb, "
                "batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_side side, rocblas_fill uplo, "
            "rocblas_operation transA, rocblas_diagonal diag, rocblas_int m, rocblas_int n, "
            "auto alpha, auto A, rocblas_int lda, auto B, rocblas_int ldb) "
            "{ return {name}(handle, side, uplo, transA, diag, m, n, alpha, A, lda, B, ldb); }"
        )
    if base_op == "trmm_outofplace":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_side side, rocblas_fill uplo, "
                "rocblas_operation transA, rocblas_diagonal diag, rocblas_int m, rocblas_int n, "
                "auto alpha, auto A, rocblas_int lda, auto B, rocblas_int ldb, auto C, "
                "rocblas_int ldc, rocblas_int batch_count) "
                "{ return {name}(handle, side, uplo, transA, diag, m, n, alpha, A, lda, B, ldb, "
                "C, ldc, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_side side, rocblas_fill uplo, "
            "rocblas_operation transA, rocblas_diagonal diag, rocblas_int m, rocblas_int n, "
            "auto alpha, auto A, rocblas_int lda, auto B, rocblas_int ldb, auto C, "
            "rocblas_int ldc) "
            "{ return {name}(handle, side, uplo, transA, diag, m, n, alpha, A, lda, B, ldb, "
            "C, ldc); }"
        )
    if base_op == "trtri":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_fill uplo, rocblas_diagonal diag, "
                "rocblas_int n, auto A, rocblas_int lda, auto invA, rocblas_int ldinvA, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, uplo, diag, n, A, lda, invA, ldinvA, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_fill uplo, rocblas_diagonal diag, "
            "rocblas_int n, auto A, rocblas_int lda, auto invA, rocblas_int ldinvA) "
            "{ return {name}(handle, uplo, diag, n, A, lda, invA, ldinvA); }"
        )
    if base_op == "dgmm":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_side side, rocblas_int m, rocblas_int n, "
                "auto A, rocblas_int lda, auto x, rocblas_int incx, auto C, rocblas_int ldc, "
                "rocblas_int batch_count) "
                "{ return {name}(handle, side, m, n, A, lda, x, incx, C, ldc, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_side side, rocblas_int m, rocblas_int n, "
            "auto A, rocblas_int lda, auto x, rocblas_int incx, auto C, rocblas_int ldc) "
            "{ return {name}(handle, side, m, n, A, lda, x, incx, C, ldc); }"
        )
    if base_op == "geam":
        if variant == "batched":
            return (
                "[](rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, "
                "rocblas_int m, rocblas_int n, auto alpha, auto A, rocblas_int lda, auto beta, "
                "auto B, rocblas_int ldb, auto C, rocblas_int ldc, rocblas_int batch_count) "
                "{ return {name}(handle, transA, transB, m, n, alpha, A, lda, beta, B, ldb, "
                "C, ldc, batch_count); }"
            )
        return (
            "[](rocblas_handle handle, rocblas_operation transA, rocblas_operation transB, "
            "rocblas_int m, rocblas_int n, auto alpha, auto A, rocblas_int lda, auto beta, "
            "auto B, rocblas_int ldb, auto C, rocblas_int ldc) "
            "{ return {name}(handle, transA, transB, m, n, alpha, A, lda, beta, B, ldb, "
            "C, ldc); }"
        )
    raise RuntimeError("Unsupported BLAS3 operator: {0}".format(operator_entry["name"]))


def blas3_source_content(operator_entry):
    name = operator_entry["name"]
    precision = blas3_precision_label(operator_entry)
    variant = operator_entry["variant"]
    call_target = blas3_call_expression(operator_entry)
    lambda_text = blas3_lambda_parameters(operator_entry).replace("{name}", name)

    return """#include "blas3_test_common.hpp"

#include <exception>
#include <iostream>

// Terminal report fields: elapsed_ms, gflops, relative_error, status.

int main()
{{
    try
    {{
        auto call = {lambda_text};
        return {call_target}(ROCBLAS_OPERATOR_NAME,
                             ROCBLAS_OPERATOR_PRECISION_PREFIX,
                             ROCBLAS_OPERATOR_VARIANT,
                             call);
    }}
    catch(const std::exception& ex)
    {{
        std::cerr << ROCBLAS_OPERATOR_NAME << " failed: " << ex.what() << '\\n';
        rocblas_test::TerminalReport report(ROCBLAS_OPERATOR_NAME,
                                            "blas3",
                                            "{precision}",
                                            "{variant}",
                                            "error",
                                            0.0,
                                            0.0,
                                            1.0,
                                            false);
        rocblas_test::print_terminal_report(report);
        return 1;
    }}
}}
""".format(
        lambda_text=lambda_text,
        call_target=call_target,
        precision=precision,
        variant=variant,
    )


def source_content(operator_entry):
    if operator_entry["level"] == "blas1":
        return blas1_source_content(operator_entry)
    if operator_entry["level"] == "blas2":
        return blas2_source_content(operator_entry)
    if operator_entry["level"] == "blas3":
        return blas3_source_content(operator_entry)

    name = operator_entry["name"]
    return """#include <rocblas/rocblas.h>

#include <iostream>

#ifndef ROCBLAS_OPERATOR_NAME
#define ROCBLAS_OPERATOR_NAME "{name}"
#endif

#ifndef ROCBLAS_OPERATOR_LEVEL
#define ROCBLAS_OPERATOR_LEVEL "{level}"
#endif

#ifndef ROCBLAS_OPERATOR_BASE_OP
#define ROCBLAS_OPERATOR_BASE_OP "{base_op}"
#endif

#ifndef ROCBLAS_OPERATOR_VARIANT
#define ROCBLAS_OPERATOR_VARIANT "{variant}"
#endif

#ifndef ROCBLAS_OPERATOR_PRECISION_PREFIX
#define ROCBLAS_OPERATOR_PRECISION_PREFIX "{precision_prefix}"
#endif

int main()
{{
    std::cout << "operator=" << ROCBLAS_OPERATOR_NAME << '\\n';
    std::cout << "level=" << ROCBLAS_OPERATOR_LEVEL << '\\n';
    std::cout << "base_op=" << ROCBLAS_OPERATOR_BASE_OP << '\\n';
    std::cout << "variant=" << ROCBLAS_OPERATOR_VARIANT << '\\n';
    std::cout << "precision_prefix=" << ROCBLAS_OPERATOR_PRECISION_PREFIX << '\\n';
    std::cout << "status=stub_deferred_to_M3_M5" << '\\n';
    std::cout
        << "note=M1 generated a compileable placeholder only; "
        << "M3-M5 will add the real rocBLAS call, timing, and reference checks."
        << '\\n';
    return 0;
}}
""".format(
        name=name,
        level=operator_entry["level"],
        base_op=operator_entry["base_op"],
        variant=operator_entry["variant"],
        precision_prefix=operator_entry["precision_prefix"],
    )


def write_outputs(manifest, manifest_path, force, level=None):
    written = []
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    status = write_text(manifest_path, manifest_json, force)
    written.append((manifest_path, status))

    for operator_entry in manifest["operators"]:
        if level is not None and operator_entry["level"] != level:
            continue
        operator_dir = operator_entry["operator_dir"]
        if not os.path.isdir(operator_dir):
            os.makedirs(operator_dir)

        files = [
            (os.path.join(operator_dir, "CMakeLists.txt"), cmake_content(operator_entry), False),
            (os.path.join(operator_dir, "run.sh"), run_sh_content(operator_entry), True),
            (operator_entry["source_file"], source_content(operator_entry), False),
        ]
        for path, content, executable in files:
            status = write_text(path, content, force)
            if executable:
                make_executable(path)
            written.append((path, status))

    return written


def print_dry_run(manifest):
    counts = manifest["counts"]
    print("rocBLAS operator generator dry run")
    print("source_header: {0}".format(manifest["source_header"]))
    if manifest["rocblas_version"].get("string"):
        print("rocblas_version: {0}".format(manifest["rocblas_version"]["string"]))
    print("declared_total: {0}".format(counts["declared_total"]))
    print("raw_declaration_total: {0}".format(counts["raw_declaration_total"]))
    print("duplicate_total: {0}".format(counts["duplicate_total"]))
    print("hard_excluded_total: {0}".format(counts["hard_excluded_total"]))
    print("first_scope_total: {0}".format(counts["first_scope_total"]))
    print("generated_operator_total: {0}".format(counts["generated_operator_total"]))
    print("BLAS1: {0}".format(counts["blas1"]))
    print("BLAS2: {0}".format(counts["blas2"]))
    print("BLAS3: {0}".format(counts["blas3"]))
    print("deferred_total: {0}".format(counts["deferred_total"]))
    print("unknown_total: {0}".format(counts["unknown_total"]))

    print("")
    print("hard_excluded_by_reason:")
    for reason in sorted(manifest["breakdown"]["hard_excluded_by_reason"]):
        print("  {0}: {1}".format(reason, manifest["breakdown"]["hard_excluded_by_reason"][reason]))

    print("")
    print("deferred_not_generated:")
    if manifest["deferred"]:
        for entry in manifest["deferred"]:
            print("  {0}: {1}".format(entry["name"], entry["reason"]))
    else:
        print("  <none>")

    print("")
    print("unknown:")
    if manifest["unknown"]:
        for entry in manifest["unknown"]:
            print("  {0}: {1}".format(entry["name"], entry["reason"]))
    else:
        print("  <none>")


def main(argv):
    args = parse_args(argv)
    if not os.path.exists(args.header):
        sys.stderr.write("Header not found: {0}\n".format(args.header))
        return 2

    manifest = build_manifest(args.header)

    if args.write:
        written = write_outputs(manifest, args.manifest, args.force, args.level)
        sys.stderr.write(
            "Wrote {0} files/directories for {1} operators.\n".format(
                len(written),
                manifest["counts"]["generated_operator_total"]
                if args.level is None
                else manifest["counts"][args.level],
            )
        )

    if args.json:
        sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True))
        sys.stdout.write("\n")
    elif args.dry_run or not args.write:
        print_dry_run(manifest)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
