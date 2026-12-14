#!/bin/bash
# Idempotent. Builds halo-image/patches/{reasoning.py,reward_shuffle.py} = the image's own reasoning.py + reward_shuffle.patch (halo-private change, opt-in placebo reward_mode 'shuffle').
# Refuses (exit 2) if the image's reasoning.py is not the expected base (sha256 prefix below) or if the result differs from a previous build.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); IMAGE=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
BASE_SHA=${BASE_SHA:-13f6de5c9c63}  # same sha on blackwell-1.3.0rc1 and v1.3.0 (git blob checked)
PATCHED_SHA=${PATCHED_SHA:-}; D=halo/trainers/grpo/environmental
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; mkdir -p "$W/a/$D" "$W/b/$D"
if [ -n "${HALO_SRC_GIT:-}" ]; then   # dry base check from a git tag, no image pull: HALO_SRC_GIT=/path/halo-private@v1.3.0 (read-only git show)
  git -C "${HALO_SRC_GIT%@*}" show "${HALO_SRC_GIT##*@}:$D/reasoning.py" > "$W/a/$D/reasoning.py"; IMAGE="git:$HALO_SRC_GIT"
else
  docker run --rm --entrypoint cat "$IMAGE" /workspace/$D/reasoning.py > "$W/a/$D/reasoning.py"
fi
got=$(sha256sum "$W/a/$D/reasoning.py" | cut -c1-12)
[ "$got" = "$BASE_SHA" ] || { echo "REFUSE: image reasoning.py sha $got != expected base $BASE_SHA (image $IMAGE)"; exit 2; }
cp "$W/a/$D/reasoning.py" "$W/b/$D/reasoning.py"; : > "$W/b/$D/reward_shuffle.py"
(cd "$W/b" && patch -p1 --no-backup-if-mismatch < "$H/patches/reward_shuffle.patch" >/dev/null) || { echo "REFUSE: patch does not apply"; exit 2; }
mkdir -p "$H/patches"
for f in reasoning.py reward_shuffle.py; do
  if [ -f "$H/patches/$f" ] && ! cmp -s "$W/b/$D/$f" "$H/patches/$f"; then echo "REFUSE: existing patches/$f differs from a fresh build (remove it deliberately to rebuild)"; exit 2; fi
  cp -n "$W/b/$D/$f" "$H/patches/$f" 2>/dev/null || true
done
echo "PATCH_OK reasoning.py $(sha256sum $H/patches/reasoning.py | cut -c1-12) reward_shuffle.py $(sha256sum $H/patches/reward_shuffle.py | cut -c1-12)" | tee "$H/patches/MARKER"
