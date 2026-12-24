#!/usr/bin/env bash
# Run the BEHAV3D-Explorer tests.
#
#   test/run_tests.sh                     full end-to-end tier (all e2e cases, incl. heavy models)
#   test/run_tests.sh --quick             e2e without the heavy model backends
#   test/run_tests.sh --smoke             fast e2e tier: every non-heavy segmentation step and
#                                         every tracker's stage checks, plus the app chain
#   test/run_tests.sh --all               the whole suite (unit tests + full e2e)
#   test/run_tests.sh --update-manifest   full e2e tier, then refresh test/e2e_manifest.json
#                                         (not with --all/--smoke/--quick or -k)
#   test/run_tests.sh --allow-skips ...   report a missing backend as a skip instead of a failure
#
# Any other argument goes to pytest (for example -k apoc, -x). The Python interpreter is
# $BEHAV3D_PYTHON, else `python` (use the behav3d environment). Without CUDA or the DINOv2
# reg4 weights, the full tier needs --allow-skips (those cases are then reported as skipped).
#
# Importing the plugin writes logs/napari_<time>.log in every test process; the logs this run
# created are removed afterwards (only files that were new and that no process still has open).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${BEHAV3D_PYTHON:-python}"
tier=""
all=0
update=0
extra=()
for arg in "$@"; do
    case "$arg" in
        --smoke|--quick) tier="$arg" ;;
        --all) all=1 ;;
        --update-manifest) update=1 ;;
        *) extra+=("$arg") ;;
    esac
done

if [[ $update -eq 1 && ( $all -eq 1 || -n "$tier" ) ]]; then
    echo "--update-manifest runs the full e2e tier on its own; drop --all/--smoke/--quick." >&2
    exit 2
fi
if [[ $update -eq 1 ]]; then
    for arg in "${extra[@]+"${extra[@]}"}"; do
        case "$arg" in
            -k|-k*|--lf|--last-failed|--deselect|--deselect=*|--ff|--sw|--stepwise)
                echo "--update-manifest needs the full e2e tier; drop $arg." >&2
                exit 2 ;;
        esac
    done
fi

if [[ $all -eq 1 ]]; then
    cmd=("$PY" -m pytest test -q -rs --durations=20)
else
    # Only the e2e files are collected: the sync recording then sees all module-level code the
    # e2e path runs, independent of what other test files import.
    cmd=("$PY" -m pytest test/test_e2e_pipeline.py test/test_e2e_app_chain.py -q -rs -rx
         --durations=20 -m e2e)
fi
[[ -n "$tier" ]] && cmd+=("$tier")
[[ $update -eq 1 ]] && cmd+=(--update-manifest)
cmd+=("${extra[@]+"${extra[@]}"}")

logs_before="$(mktemp)"
trap 'rm -f "$logs_before"' EXIT
ls logs 2>/dev/null | sort > "$logs_before" || true

echo "+ ${cmd[*]}"
status=0
"${cmd[@]}" || status=$?

# Remove the napari_*.log files this run created and nobody has open any more.
removed=0
while IFS= read -r f; do
    [[ "$f" == napari_*.log ]] || continue
    if ! lsof -- "logs/$f" >/dev/null 2>&1; then
        rm -f -- "logs/$f" && removed=$((removed + 1))
    fi
done < <(ls logs 2>/dev/null | sort | comm -13 "$logs_before" -)
[[ $removed -gt 0 ]] && echo "removed $removed log file(s) this run wrote to logs/"
exit $status
