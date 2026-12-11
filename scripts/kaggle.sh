#!/usr/bin/env bash
# Shared Kaggle operations. Source from the repository root.

die() { echo "ERROR: $*" >&2; exit 1; }

load_kaggle_metadata() {
    local sources
    sources=$(python3 - <<'PY'
import json
m = json.load(open('kaggle/kernel-metadata.json'))
for value in [m['id'], *m['dataset_sources'][1:]]:
    if 'YOUR_KAGGLE_USERNAME' in value:
        raise SystemExit('Set your Kaggle username in kaggle/kernel-metadata.json first')
    print(value)
PY
    )
    mapfile -t kaggle_ids <<< "$sources"
    KERNEL=${kaggle_ids[0]}
    BATCH_DATASET=${kaggle_ids[1]}
    CHECKPOINT_DATASET=${kaggle_ids[2]}
}

version_dataset() {
    local dataset=$1 folder=$2 note=$3 before status state revision output end
    before=$(timeout 60 kaggle datasets status "$dataset" --format 'json(current_version_number)' |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["current_version_number"])')
    output=$(timeout 360 kaggle datasets version -p "$folder" -m "$note" -t -q)
    echo "$output"
    [[ $output == *'Dataset version is being created'* ]] || die "Dataset version upload failed"
    end=$((SECONDS + 300))
    while (( SECONDS < end )); do
        status=$(timeout 30 kaggle datasets status "$dataset" --format json)
        echo "$dataset $status"
        read -r state revision < <(python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["status"],d["current_version_number"])' <<< "$status")
        [[ $state != *error* && $state != *fail* ]] || die "Dataset processing failed: $dataset"
        if [[ $state == ready ]] && (( revision > before )); then return; fi
        sleep 10
    done
    die "Dataset did not reach ready on a new version: $dataset"
}

run_kaggle() {
    local seconds=$1 destination=$2 help output version ref status state previous= end remaining nap
    help=$(kaggle kernels push --help)
    [[ $help == *--accelerator* ]] || die "Kaggle CLI does not support --accelerator"
    output=$(timeout 120 kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4 --timeout "$seconds")
    echo "$output"
    [[ $output =~ Kernel\ version\ ([0-9]+)\ successfully\ pushed ]] || die "Kaggle push failed"
    version=${BASH_REMATCH[1]}
    ref="$KERNEL/$version"
    end=$((SECONDS + seconds))
    while (( SECONDS < end )); do
        remaining=$((end - SECONDS))
        (( remaining <= 30 )) && nap=$remaining || nap=30
        status=$(timeout "$nap" kaggle kernels status "$ref")
        [[ $status =~ status\ \"([^\"]+)\" ]] || die "Unrecognized Kaggle status: $status"
        state=${BASH_REMATCH[1],,}
        if [[ $status != "$previous" ]]; then echo "$status"; previous=$status; fi
        case "$state" in
            *complete*)
                timeout 300 kaggle kernels output "$ref" -p "$destination" -q
                [[ -s $destination/model.pt && -s $destination/metrics.json ]] || die "Missing Kaggle output"
                return
                ;;
            *error*|*failed*|*cancel*|*timeout*|*timed_out*) die "Kaggle run failed: $ref" ;;
        esac
        remaining=$((end - SECONDS))
        if (( remaining > 0 )); then
            (( remaining <= 20 )) && nap=$remaining || nap=20
            sleep "$nap"
        fi
    done
    die "Kaggle polling timed out after $seconds seconds: $ref"
}
