#!/usr/bin/env bash
# Offline gate: every recipe resolves its layer chain and prints a command.
# No GPU, venv or checkpoint needed (PRINT=1).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail=0
count=0

shopt -s nullglob
files=("$REPO"/recipes/*/*/*.env)
shopt -u nullglob
((${#files[@]})) || { echo 'FAIL: no recipes found'; exit 1; }

declare -A names=()
for file in "${files[@]}"; do
    rel=${file#"$REPO"/}
    base=$(basename "$file" .env)
    count=$((count + 1))

    case $base in
        [a-z0-9]*)
            [[ $base =~ ^[a-z0-9]+([._-][a-z0-9]+)*$ ]] ||
                { printf 'FAIL %s: name must be lowercase [a-z0-9._-]\n' "$rel"; fail=1; }
            ;;
        *)
            printf 'FAIL %s: name must start with a lowercase letter or digit\n' "$rel"
            fail=1
            ;;
    esac
    if [[ -n ${names[$base]:-} ]]; then
        printf 'FAIL %s: bare name collides with %s\n' "$rel" "${names[$base]}"
        fail=1
    fi
    names[$base]=$rel

    if ! GGUF_DIR=/gguf MODEL=/model PRINT=1 \
        "$REPO/serve.sh" RECIPE="$rel" >"$tmp/$count.out" 2>"$tmp/$count.err"; then
        printf 'FAIL %s: %s\n' "$rel" "$(tr '\n' ' ' <"$tmp/$count.err")"
        fail=1
        continue
    fi
    grep -q -- "--model' '/model'" "$tmp/$count.out" ||
        { printf 'FAIL %s: plan has no --model\n' "$rel"; fail=1; }

    # A docker plan must not carry the host-only bare-mode paths.
    if ! GGUF_DIR=/gguf MODEL=/model PRINT=1 "$REPO/serve.sh" RECIPE="$rel" MODE=docker \
        >"$tmp/$count.docker" 2>&1; then
        printf 'FAIL %s (docker): %s\n' "$rel" "$(tr '\n' ' ' <"$tmp/$count.docker")"
        fail=1
    elif grep -qE "^export (LD_LIBRARY_PATH|PYTHONPATH)=" "$tmp/$count.docker"; then
        printf 'FAIL %s (docker): host paths leaked into the plan\n' "$rel"
        fail=1
    fi
done

# Precedence: caller environment < trailing KEY=value.
probe=qwen4exp/Qwen3.8-Flash-Next/awq-w4a16_tp4_mtp0
for want in 1999 2000; do
    if [[ $want == 1999 ]]; then
        plan=$(MODEL=/model PORT=1999 PRINT=1 "$REPO/serve.sh" RECIPE="$probe" 2>&1) || plan=""
    else
        plan=$(MODEL=/model PORT=1999 PRINT=1 "$REPO/serve.sh" RECIPE="$probe" PORT=2000 2>&1) || plan=""
    fi
    grep -q -- "'--port' '$want'" <<<"$plan" ||
        { printf 'FAIL precedence: expected --port %s\n' "$want"; fail=1; }
done

# README index must list exactly the recipes on disk.
mapfile -t indexed < <(awk '{ if (substr($0,1,2) != "| ") next
    n = index($0, "\140"); if (!n) next
    rest = substr($0, n + 1); m = index(rest, "\140"); if (!m) next
    p = substr(rest, 1, m - 1); if (p ~ /\//) print p }' "$REPO/README.md")
if ((${#indexed[@]} != count)); then
    printf 'FAIL README index lists %d recipes, %d on disk\n' "${#indexed[@]}" "$count"
    fail=1
fi
for rel in "${indexed[@]}"; do
    [[ -f $REPO/recipes/$rel.env ]] || { printf 'FAIL README index cites missing %s\n' "$rel"; fail=1; }
done

printf '%d recipes checked, %s\n' "$count" "$([[ $fail == 0 ]] && echo PASS || echo FAIL)"
exit "$fail"
