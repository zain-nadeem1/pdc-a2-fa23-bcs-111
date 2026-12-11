#!/usr/bin/env bash
# Run on a trusted terminal after installing and authenticating the Kaggle CLI.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/kaggle.sh
load_kaggle_metadata
mkdir -p .pdc-local

case "${1:-}" in
    setup)
        python3 scripts/pipeline.py stage batch .pdc-local/first-batch "$BATCH_DATASET" --version build-0
        python3 scripts/pipeline.py stage checkpoint .pdc-local/empty-checkpoint "$CHECKPOINT_DATASET" --version build-0
        kaggle datasets create -p .pdc-local/first-batch -t
        kaggle datasets create -p .pdc-local/empty-checkpoint -t
        echo "Confirm both datasets are private and ready:"
        echo "  kaggle datasets status $BATCH_DATASET --format json"
        echo "  kaggle datasets status $CHECKPOINT_DATASET --format json"
        ;;
    train)
        output=".pdc-local/initial-$(date +%Y%m%d-%H%M%S)"
        run_kaggle 7200 "$output"
        python3 scripts/pipeline.py compare "$output/metrics.json" "$output/no-baseline.json" build-0 none
        mkdir -p artifacts
        cp "$output/"{model.pt,metrics.json} artifacts/
        cp "$output/"{train.txt,test.txt} data/
        cat "$output/metrics.json" "$output/run_summary.json"
        echo "Initial run output: $output"
        ;;
    checkpoint)
        [[ -s artifacts/model.pt && -s artifacts/metrics.json ]] || die "Get initial artifacts first"
        temp=$(mktemp -d)
        trap 'rm -rf "$temp"' EXIT
        python3 scripts/pipeline.py stage checkpoint "$temp/checkpoint" "$CHECKPOINT_DATASET" \
            --version build-0 --model artifacts/model.pt
        version_dataset "$CHECKPOINT_DATASET" "$temp/checkpoint" "Initial accepted model build-0"
        ;;
    *)
        die "Usage: bash scripts/initial.sh {setup|train|checkpoint}"
        ;;
esac
