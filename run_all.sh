#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${ROCBLAS_TEST_MANIFEST:-${SCRIPT_DIR}/operator_manifest.json}"

export ROCBLAS_TEST_WARMUP_ITERS="${ROCBLAS_TEST_WARMUP_ITERS:-1}"
export ROCBLAS_TEST_ITERS="${ROCBLAS_TEST_ITERS:-9}"

LEVEL_FILTER=""
OPERATOR_FILTER=""
LIST_ONLY=0

usage() {
    cat <<'EOF'
Usage: ./run_all.sh [--list] [--level blas1|blas2|blas3] [--operator PATTERN]

Options:
  --list              Print matching operators without running them.
  --level LEVEL       Restrict to blas1, blas2, or blas3.
  --operator PATTERN  Restrict to operator names containing PATTERN.
  -h, --help          Show this help.

Bench output and the final grouped summary table are printed to the terminal.
This script does not write result files.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --list)
            LIST_ONLY=1
            shift
            ;;
        --level)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --level requires blas1, blas2, or blas3" >&2
                exit 2
            fi
            LEVEL_FILTER="$2"
            case "${LEVEL_FILTER}" in
                blas1|blas2|blas3) ;;
                *)
                    echo "ERROR: invalid --level: ${LEVEL_FILTER}" >&2
                    exit 2
                    ;;
            esac
            shift 2
            ;;
        --operator)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --operator requires a pattern" >&2
                exit 2
            fi
            OPERATOR_FILTER="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ ! -f "${MANIFEST}" ]; then
    echo "ERROR: missing manifest: ${MANIFEST}" >&2
    exit 2
fi

mapfile -t OPERATORS < <(
    python3 - "${MANIFEST}" "${LEVEL_FILTER}" "${OPERATOR_FILTER}" <<'PY'
from __future__ import print_function

import json
import sys

manifest_path, level_filter, operator_filter = sys.argv[1:4]
with open(manifest_path, "r") as handle:
    manifest = json.load(handle)

level_order = {"blas1": 0, "blas2": 1, "blas3": 2}
operators = []
for level in ("blas1", "blas2", "blas3"):
    if level_filter and level != level_filter:
        continue
    for operator in manifest["levels"].get(level, []):
        name = operator["name"]
        if operator_filter and operator_filter not in name:
            continue
        operators.append(
            (
                level_order.get(level, 99),
                operator.get("base_op", "unknown"),
                name,
                level,
                operator.get("operator_dir", ""),
                operator.get("precision_prefix", ""),
                operator.get("variant", ""),
            )
        )

for _, base_op, name, level, operator_dir, precision_prefix, variant in sorted(operators):
    print(
        "{0}\t{1}\t{2}\t{3}\t{4}\t{5}".format(
            level, name, operator_dir, base_op, precision_prefix, variant
        )
    )
PY
)

echo "rocblas-test run_all"
echo "manifest=${MANIFEST}"
echo "level_filter=${LEVEL_FILTER:-all}"
echo "operator_filter=${OPERATOR_FILTER:-all}"
echo "warmup_iters=${ROCBLAS_TEST_WARMUP_ITERS}"
echo "timed_iters=${ROCBLAS_TEST_ITERS}"
echo "operator_count=${#OPERATORS[@]}"

if [ "${#OPERATORS[@]}" -eq 0 ]; then
    echo "status=no_matches"
    exit 1
fi

if [ "${LIST_ONLY}" -eq 1 ]; then
    for row in "${OPERATORS[@]}"; do
        IFS=$'\t' read -r level name operator_dir base_op precision_prefix variant <<<"${row}"
        echo "${level} ${name} ${operator_dir}"
    done
    echo "status=listed"
    exit 0
fi

SUMMARY_ROWS=()

summary_row_from_output() {
    local output="$1"
    local exit_status="$2"
    local level="$3"
    local name="$4"
    local base_op="$5"
    local precision_prefix="$6"
    local variant="$7"
    local operator="${name}"
    local precision="${precision_prefix:-n/a}"
    local reported_variant="${variant:-n/a}"
    local size="n/a"
    local elapsed_ms="n/a"
    local gflops="n/a"
    local relative_error="n/a"
    local status="pass"
    local line key value

    if [ "${exit_status}" -ne 0 ]; then
        status="fail"
    fi

    while IFS= read -r line; do
        case "${line}" in
            *=*)
                key="${line%%=*}"
                value="${line#*=}"
                case "${key}" in
                    operator) operator="${value}" ;;
                    precision) precision="${value}" ;;
                    variant) reported_variant="${value}" ;;
                    size) size="${value}" ;;
                    elapsed_ms) elapsed_ms="${value}" ;;
                    gflops) gflops="${value}" ;;
                    relative_error) relative_error="${value}" ;;
                    status)
                        if [ "${value}" != "pass" ]; then
                            status="fail"
                        fi
                        ;;
                esac
                ;;
        esac
    done <<< "${output}"

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${level}/${base_op:-unknown}" \
        "${operator//$'\t'/ }" \
        "${precision//$'\t'/ }" \
        "${reported_variant//$'\t'/ }" \
        "${size//$'\t'/ }" \
        "${elapsed_ms//$'\t'/ }" \
        "${gflops//$'\t'/ }" \
        "${relative_error//$'\t'/ }" \
        "${status//$'\t'/ }"
}

print_summary_table() {
    printf '%s\n' "${SUMMARY_ROWS[@]}" | python3 -c '
from __future__ import print_function

import sys

headers = [
    "group",
    "operator",
    "precision",
    "variant",
    "size",
    "elapsed_ms",
    "gflops",
    "relative_error",
    "status",
]
rows = []
for raw_line in sys.stdin:
    line = raw_line.rstrip("\n")
    if not line:
        continue
    cells = line.split("\t")
    rows.append(cells + [""] * (len(headers) - len(cells)))

print("")
print("Summary")
if not rows:
    print("no operator runs")
    return_code = 0
else:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row[: len(headers)]):
            widths[index] = max(widths[index], len(value))

    def fmt(values):
        return "  ".join(
            values[index].ljust(widths[index]) for index in range(len(headers))
        )

    print(fmt(headers))
    print(fmt(["-" * width for width in widths]))
    previous_group = None
    for row in rows:
        row = row[: len(headers)]
        if previous_group is not None and row[0] != previous_group:
            print("")
        print(fmt(row))
        previous_group = row[0]
'
}

index=0
failed_count=0
for row in "${OPERATORS[@]}"; do
    index=$((index + 1))
    IFS=$'\t' read -r level name operator_dir base_op precision_prefix variant <<<"${row}"
    echo "== [${index}/${#OPERATORS[@]}] ${level}/${name} =="
    if [[ "${operator_dir}" = /* ]]; then
        run_dir="${operator_dir}"
    else
        run_dir="${SCRIPT_DIR}/${operator_dir}"
    fi
    output="$((cd "${run_dir}" && ./run.sh) 2>&1)"
    run_status=$?
    printf '%s\n' "${output}"
    SUMMARY_ROWS+=("$(summary_row_from_output "${output}" "${run_status}" "${level}" "${name}" "${base_op}" "${precision_prefix}" "${variant}")")
    if [ "${run_status}" -ne 0 ]; then
        failed_count=$((failed_count + 1))
    fi
done

print_summary_table

if [ "${failed_count}" -ne 0 ]; then
    echo "failed_operator_count=${failed_count}"
    echo "status=fail"
    exit 1
fi

echo "status=pass"
