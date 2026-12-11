#!/usr/bin/env bash
# Jenkins Freestyle Execute shell command: bash scripts/jenkins.sh
set +x
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/kaggle.sh

if ! git rev-parse --verify HEAD~1 >/dev/null 2>&1; then
    [[ $(git rev-parse --is-shallow-repository) == false ]] || die "Disable shallow clone in Jenkins"
    echo "No previous commit; nothing to train."
    exit 0
fi
paths=$(git diff --name-only --diff-filter=ACMR HEAD~1 HEAD -- data/)
mapfile -t batches < <(sed -nE '/^data\/batch_[A-Za-z0-9_-]+\.csv$/p' <<< "$paths")
if (( ${#batches[@]} == 0 )); then
    echo "No new or modified data batch; nothing to train."
    exit 0
fi
(( ${#batches[@]} == 1 )) || die "Push exactly one new or modified batch per commit"
batch=${batches[0]}
name=$(basename "$batch" .csv)
: "${BUILD_NUMBER:?Build number required}" "${APP_URL:?App URL required}"
: "${DOCKERHUB_USERNAME:?Docker Hub username required}"
[[ $BUILD_NUMBER =~ ^[1-9][0-9]*$ ]] || die "Unexpected Jenkins build number"
export APP_PORT=${APP_PORT:-8000}
container=food101-fa23-bcs-111
image="$DOCKERHUB_USERNAME/fa23-bcs-111-food101"
version="build-$BUILD_NUMBER"

temp=$(mktemp -d)
old_image=
replacing=0
cleanup() {
    local result=$?
    if (( result != 0 && replacing )) && [[ -n $old_image ]]; then
        docker rm -f "$container" >/dev/null 2>&1 || true
        docker run -d --restart always --name "$container" -p "$APP_PORT:8000" "$old_image" ||
            echo "Could not restore the previous container" >&2
    fi
    rm -rf "$temp"
}
trap cleanup EXIT
export DOCKER_CONFIG="$temp/docker"
mkdir "$DOCKER_CONFIG"

load_kaggle_metadata
echo "Commit $(git rev-parse --short HEAD), batch $batch, candidate $version"
python3 scripts/pipeline.py stage batch "$temp/batch" "$BATCH_DATASET" --version "$version" --batch "$batch"
version_dataset "$BATCH_DATASET" "$temp/batch" "$version: $name"
run_kaggle 2400 "$temp/output"
cat "$temp/output/metrics.json"
cat "$temp/output/run_summary.json"

if ! curl -fsS --max-time 15 "${APP_URL%/}/accuracy" > "$temp/current.json"; then
    rm -f "$temp/current.json"
    echo "Serving endpoint unavailable; using baseline accuracy 0."
fi
decision=$(python3 scripts/pipeline.py compare "$temp/output/metrics.json" "$temp/current.json" "$version" "$name")
echo "$decision"
if [[ ${decision##*$'\n'} == reject ]]; then
    echo "model rejected"
    exit 0
fi

: "${DOCKERHUB_TOKEN:?Bind the Docker Hub token in Jenkins Credentials}"
python3 scripts/pipeline.py stage checkpoint "$temp/checkpoint" "$CHECKPOINT_DATASET" \
    --version "$version" --model "$temp/output/model.pt"
version_dataset "$CHECKPOINT_DATASET" "$temp/checkpoint" "Accepted $version: $name"
old_image=$(docker inspect --format '{{.Image}}' "$container" 2>/dev/null || true)
printf '%s\n' "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USERNAME" --password-stdin
mkdir -p "$temp/context/artifacts"
cp -r Dockerfile .dockerignore app "$temp/context/"
cp "$temp/output/"{model.pt,metrics.json} "$temp/context/artifacts/"
docker build --quiet -t "$image:$version" -t "$image:latest" "$temp/context"
docker push --quiet "$image:$version"
docker push --quiet "$image:latest"
replacing=1
if [[ -n $old_image ]]; then docker rm -f "$container"; fi
docker run -d --restart always --name "$container" -p "$APP_PORT:8000" "$image:$version"

for attempt in {1..25}; do
    if curl -fsS --max-time 5 "${APP_URL%/}/accuracy" > "$temp/live.json"; then
        python3 scripts/pipeline.py verify "$temp/output/metrics.json" "$temp/live.json"
        replacing=0
        echo "model deployed"
        exit 0
    fi
    sleep 2
done
die "New container did not pass its /accuracy check"
