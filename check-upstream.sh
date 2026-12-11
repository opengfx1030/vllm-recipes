#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Compare every local recipe with the fork launcher's own plan.
#
# ./check-upstream.sh [REF]          fetch REF from opengfx1030/vllm-rdna
# ./check-upstream.sh --tree PATH    use a local vllm-rdna checkout
#
# For every pair in upstream.map the fork's serve_rdna.sh and this repo's
# serve.sh resolve the recipe with PRINT=1; the argv and the environment the
# recipe sets must be identical. Unmapped upstream recipes, stale map entries
# and plan drift exit non-zero.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAP=$REPO/upstream.map
REF=rdna_extras
TREE=

usage() {
    sed -n '3,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}
while (($#)); do
    case $1 in
        --tree)
            TREE=${2:?--tree needs a path}
            shift 2
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        -*)
            printf 'unknown option: %s\n' "$1" >&2
            exit 2
            ;;
        *)
            REF=$1
            shift
            ;;
    esac
done
[[ -f $MAP ]] || {
    printf 'missing %s\n' "$MAP" >&2
    exit 2
}
command -v python3 >/dev/null || {
    printf 'python3 is required\n' >&2
    exit 2
}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [[ -n $TREE ]]; then
    [[ -f $TREE/tools/rdna/serve_rdna.sh && -d $TREE/tools/rdna/recipes ]] || {
        printf '%s does not look like a vllm-rdna checkout\n' "$TREE" >&2
        exit 2
    }
    up_launcher=$TREE/tools/rdna/serve_rdna.sh
    up_recipes=$TREE/tools/rdna/recipes
    helper=$TREE
    label=$TREE
else
    base="https://raw.githubusercontent.com/opengfx1030/vllm-rdna/$REF"
    root=$work/tree
    mkdir -p "$root/tools/rdna/recipes" "$root/tools/rdna2_028" "$root/tunableop" "$root/tuned-moe"
    fetch() {
        curl -fsSL "$base/$1" -o "$2" || {
            printf 'fetch failed: %s\n' "$1" >&2
            exit 2
        }
    }
    fetch tools/rdna/serve_rdna.sh "$root/tools/rdna/serve_rdna.sh"
    fetch tools/rdna/rdna_launcher_common.sh "$root/tools/rdna/rdna_launcher_common.sh"
    fetch tools/rdna2_028/tunableop_env.sh "$root/tools/rdna2_028/tunableop_env.sh"
    fetch tunableop/profiles.json "$root/tunableop/profiles.json"
    if command -v gh >/dev/null; then
        names=$(gh api "repos/opengfx1030/vllm-rdna/contents/tools/rdna/recipes?ref=$REF" \
            --jq '.[] | select(.name | endswith(".env")) | .name' | sort)
    else
        names=$(curl -fsSL "https://api.github.com/repos/opengfx1030/vllm-rdna/contents/tools/rdna/recipes?ref=$REF" |
            python3 -c 'import json,sys; print("\n".join(sorted(x["name"] for x in json.load(sys.stdin) if x["name"].endswith(".env"))))')
    fi
    [[ -n $names ]] || {
        printf 'no recipes listed for %s\n' "$REF" >&2
        exit 2
    }
    while read -r name; do
        [[ -n $name ]] && fetch "tools/rdna/recipes/$name" "$root/tools/rdna/recipes/$name"
    done <<<"$names"
    sha=$(gh api "repos/opengfx1030/vllm-rdna/commits/$REF" --jq '.sha[0:10]' 2>/dev/null || true)
    up_launcher=$root/tools/rdna/serve_rdna.sh
    up_recipes=$root/tools/rdna/recipes
    helper=$root
    label="$REF${sha:+@$sha}"
fi

python3 - "$up_launcher" "$up_recipes" "$helper" "$MAP" "$REPO" "$label" <<'PY'
import difflib
import os
import re
import shlex
import subprocess
import sys

up_launcher, up_recipes, helper, map_path, repo, label = sys.argv[1:7]

SKIP = {
    'LD_LIBRARY_PATH', 'PYTHONPATH', 'VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR',
    'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR',
    'PYTORCH_TUNABLEOP_FILENAME', 'VLLM_TUNED_CONFIG_FOLDER', 'HF_TOKEN',
    'VLLM_RUST_FRONTEND_PATH', 'VLLM_USE_AOT_COMPILE',
}

mapping = {}
with open(map_path) as fh:
    for line in fh:
        line = line.rstrip('\n')
        if not line or line.startswith('#'):
            continue
        name, rel = line.split('\t')
        mapping[name] = rel

upstream = sorted(n[:-4] for n in os.listdir(up_recipes) if n.endswith('.env'))


def plan(launcher, recipe):
    env = {k: os.environ[k] for k in ('PATH', 'HOME') if k in os.environ}
    env.update(MODEL='/model', GGUF_DIR='/gguf', PRINT='1', VENV='/opt/venv',
               VLLM_TREE=helper)
    proc = subprocess.run(['bash', launcher, f'RECIPE={recipe}'],
                          capture_output=True, text=True, env=env, timeout=300)
    if proc.returncode:
        return None, proc.stderr.strip().splitlines()[-1:] or ['failed']
    lines = proc.stdout.splitlines()
    try:
        start = lines.index('# --- command ---')
    except ValueError:
        return None, ['no plan printed']
    exports = {}
    for line in lines:
        m = (re.match(r"export ([A-Za-z_][A-Za-z0-9_]*)='(.*)'$", line) or
             re.match(r'export ([A-Za-z_][A-Za-z0-9_]*)=(.*)$', line))
        if m:
            exports[m.group(1)] = m.group(2)
    return (shlex.split(' '.join(lines[start + 1:])), exports), []


fail = 0
checked = 0
missing_local = [name for name, rel in mapping.items()
                 if not os.path.isfile(os.path.join(repo, 'recipes', rel + '.env'))]
for name in missing_local:
    print(f'STALE map entry {name} -> recipes/{mapping[name]}.env')
    fail = 1

unmapped = [n for n in upstream if n not in mapping]
for name in unmapped:
    print(f'UNMAPPED upstream recipe {name}')
    fail = 1

stale_upstream = [n for n in mapping if n not in upstream]
for name in stale_upstream:
    print(f'MISSING upstream recipe {name} (mapped)')
    fail = 1

for name in upstream:
    rel = mapping.get(name)
    if rel is None:
        continue
    up, up_err = plan(up_launcher, name)
    ours, our_err = plan(os.path.join(repo, 'serve.sh'), rel)
    if up is None or ours is None:
        print(f'FAIL {rel}')
        for line in (up_err if up is None else []) + (our_err if ours is None else []):
            print(f'  {line}')
        fail = 1
        continue
    checked += 1
    if up[0] != ours[0]:
        print(f'ARGV {rel}')
        print('\n'.join('  ' + x for x in difflib.ndiff(up[0], ours[0]) if x[0] in '+-'))
        fail = 1
    env_diff = [f'  {k}: fork={v!r} ours={ours[1].get(k)!r}'
                for k, v in up[1].items()
                if k not in SKIP and ours[1].get(k) != v]
    if env_diff:
        print(f'ENV {rel}')
        print('\n'.join(env_diff))
        fail = 1

print(f'{label}: {checked}/{len(upstream)} mapped recipes, '
      f'{len(upstream) - len(unmapped)} upstream names covered')
if fail:
    print('DRIFT')
    sys.exit(1)
print('PLANS MATCH')
PY
