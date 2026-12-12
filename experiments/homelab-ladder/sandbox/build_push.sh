#!/usr/bin/env bash
# Build the ladder's sandbox image for linux/amd64 and, with --push, publish it and print the digest-pinned reference
# that eval_ladder.py takes as --sandbox-image (and as SANDBOX_IMAGE_PINNED once it is published).
#
#   bash experiments/homelab-ladder/sandbox/build_push.sh <registry>/<name>            # build and tag only
#   bash experiments/homelab-ladder/sandbox/build_push.sh <registry>/<name> --push     # also push; prints name@sha256:...
#
# e.g. <registry>/<name> = ghcr.io/<github user>/ladder-sandbox. Log in to the registry first (docker login), and make
# the package public so the rerun pulls it without credentials. The image is also tagged ladder-sandbox:1, the name
# eval_ladder.py builds when no pinned image is given.
set -euo pipefail
repo="${1:?usage: build_push.sh <registry>/<name> [--push]}"
tag="${LADDER_SANDBOX_TAG:-1}"
here="$(cd "$(dirname "$0")" && pwd)"
docker build --platform linux/amd64 -t ladder-sandbox:1 -t "$repo:$tag" "$here"
if [ "${2:-}" = "--push" ]; then
    docker push "$repo:$tag"
    docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$repo:$tag" | grep "^$repo@sha256:"
else
    echo "built $repo:$tag and ladder-sandbox:1 (not pushed)"
fi
