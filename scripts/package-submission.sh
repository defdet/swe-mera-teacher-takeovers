#!/bin/bash
# Build the Stage II submission zip from submission/ plus the agent code in harness/.
#   scripts/package-submission.sh <label> <variant> [adapter-dir] [mtp-safetensors] -> dist/swemera-stage2-<label>.zip
# <variant> selects Dockerfile/YAML. The LoRA variants require adapter-dir.
# Supply checkpoint.json separately for a Hub-based recipe. See submission/README.md.
# custom_agent/ gets copies of the harness/swemera_agents modules with sibling imports made relative, so the
# shipped agent code is otherwise byte-for-byte what ran in our experiments.
# Zip root = submission root (submission.yaml, inference/, custom_agent/), as in upstream example_stage2/.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
if [ $# -lt 2 ] || [ $# -gt 4 ]; then sed -n 2,7p "$0" >&2; exit 1; fi
label="$1"; variant="$2"
[[ "$label" =~ ^[A-Za-z0-9._-]+$ && "$variant" =~ ^[A-Za-z0-9._-]+$ ]] || {
    echo "Label and variant must use letters, digits, dots, underscores or hyphens" >&2
    exit 2
}
adapter="${3:-}"
mtp="${4:-}"
if [ -n "$mtp" ] && { [ "$variant" != step121-hf-lora-blackwell ] || [ ! -f "$mtp" ]; }; then
    echo "MTP argument requires step121-hf-lora-blackwell and an existing safetensors file" >&2; exit 1
fi
if [[ "$variant" = fp8-lora || "$variant" = step121-hf-lora || "$variant" = step121-hf-lora-blackwell ]]; then
    [ -f "$adapter/adapter_config.json" ] && [ -f "$adapter/adapter_model.safetensors" ] || {
        echo "$variant requires a PEFT adapter directory as argument 3" >&2; exit 1;
    }
elif [ -n "$adapter" ]; then
    echo "adapter argument requires a LoRA variant" >&2; exit 1
fi
out="$root/dist/swemera-stage2-$label.zip"
[ -f "$root/submission/inference/Dockerfile.$variant" ] && [ -f "$root/submission/submission.$variant.yaml" ] \
    || { echo "unknown variant: $variant" >&2; exit 1; }
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
py=python3; "$py" -c '' 2>/dev/null || py=python

# Stage source files explicitly so local build inputs cannot enter the ZIP.
mkdir -p "$stage/custom_agent" "$stage/inference"
cp "$root/submission/submission.$variant.yaml" "$stage/submission.yaml"
cp "$root/submission/inference/Dockerfile.$variant" "$stage/inference/Dockerfile"
cp "$root/submission/custom_agent/"{__init__,react_bash_agent}.py "$stage/custom_agent/"
case "$variant" in
    flashnext) cp "$root/submission/inference/serve-gated.sh" "$stage/inference/" ;;
    step121-hf*) cp "$root/submission/inference/hf_fetch.py" "$stage/inference/" ;;
esac
if [ "$variant" = step121-hf-lora-blackwell ]; then
    mkdir -p "$stage/inference/mtp"
    cp "$root/submission/inference/apply_mtp.py" "$stage/inference/"
    if [ -n "$mtp" ]; then
        "$py" - "$mtp" "$stage/inference/mtp" <<'PY'
import hashlib, os, sys
source, dest = sys.argv[1:]
digest = hashlib.sha256()
with open(source, 'rb') as f:
    index = 0
    while True:
        chunk = f.read(96 * 1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
        with open(os.path.join(dest, f'mtp.part{index:04d}'), 'wb') as out:
            out.write(chunk)
        index += 1
if not index:
    raise SystemExit('empty MTP file')
with open(os.path.join(dest, 'mtp.sha256'), 'w', newline='\n') as out:
    out.write(digest.hexdigest() + '  mtp.safetensors\n')
PY
    else
        touch "$stage/inference/mtp/stock"
    fi
fi
if [ -n "$adapter" ]; then
    mkdir -p "$stage/inference/adapter"
    cp "$adapter/adapter_config.json" "$stage/inference/adapter/"
    "$py" - "$adapter/adapter_model.safetensors" "$stage/inference/adapter" <<'PY'
import hashlib, os, sys
source, dest = sys.argv[1:]
digest = hashlib.sha256()
with open(source, 'rb') as f:
    index = 0
    while True:
        chunk = f.read(96 * 1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
        with open(os.path.join(dest, f'adapter.part{index:04d}'), 'wb') as out:
            out.write(chunk)
        index += 1
if not index:
    raise SystemExit('empty adapter')
with open(os.path.join(dest, 'adapter.sha256'), 'w', newline='\n') as out:
    out.write(digest.hexdigest() + '  adapter_model.safetensors\n')
PY
fi
if grep -n '@[A-Z0-9_]*@' "$stage/inference/Dockerfile"; then
    echo "unfilled placeholder in Dockerfile.$variant" >&2; exit 1
fi
cp "$root/harness/swemera_agents/basic.py" "$stage/custom_agent/basic.py"
for f in native.py reviewed.py gated.py editor.py; do
    sed -e 's/^from swemera_agents\.\([a-z_]*\) import /from .\1 import /' -e 's/^from swemera_agents import /from . import /' \
        "$root/harness/swemera_agents/$f" > "$stage/custom_agent/$f"
done
if grep -nE '^\s*(from|import)\s+swemera_agents' "$stage"/custom_agent/*.py; then
    echo "absolute swemera_agents import left in custom_agent/" >&2; exit 1
fi
# the virtual clock (training-rollout speed normalization) must stay off in what the organizers run
if ! grep -qE '^\s+vclock=False,' "$stage/custom_agent/gated.py"; then
    echo "gated.py: the vclock default is not False (grpo rollouts only; the submission must run on real time)" >&2; exit 1
fi

mkdir -p "$root/dist"
rm -f "$out"
"$py" - "$stage" "$out" <<'PY'
import os, sys, zipfile
stage, out = sys.argv[1:]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(stage):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(d, f)
            rel = os.path.relpath(p, stage).replace(os.sep, "/")
            info = zipfile.ZipInfo(rel, (2026, 1, 1, 0, 0, 0))
            info.external_attr = (0o100755 if rel in ("run.sh", "inference/test.sh") else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            # LF only: a Windows checkout (core.autocrlf) gives CRLF copies, and bash fails on "$'\r'"
            with open(p, "rb") as fh:
                if rel.startswith(("inference/adapter/", "inference/mtp/")):
                    # Keep the PEFT configuration and weights byte-identical.
                    import shutil
                    with z.open(info, "w") as dest:
                        shutil.copyfileobj(fh, dest)
                else:
                    z.writestr(info, fh.read().replace(b"\r\n", b"\n"))
    for i in z.infolist():
        if i.file_size > 104857600:
            raise SystemExit(f"ZIP entry exceeds 100 MiB: {i.filename}: {i.file_size}")
        print(f"{i.external_attr >> 16:o} {i.file_size:>7} {i.filename}")
PY
sha256sum "$out"
