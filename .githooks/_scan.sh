#!/usr/bin/env bash
# Shared checks for pre-commit and pre-push.
#   1. gitleaks: secret-shaped strings (keys, tokens, passwords)
#   2. a PRIVATE block list kept outside the repo (real IDs, domains, names) -- the terms
#      themselves must never be committed, so they live in ~/.config/git-denylist/<repo>.txt
set -uo pipefail
MODE="$1"   # staged | push
RANGE="${2:-}"
GITLEAKS="${GITLEAKS_BIN:-$HOME/bin/gitleaks}"
[ -x "$GITLEAKS" ] || GITLEAKS="$(command -v gitleaks || true)"
REPO="$(basename "$(git rev-parse --show-toplevel)")"
DENY="${GIT_DENYLIST:-$HOME/.config/git-denylist/$REPO.txt}"
fail=0

if [ -z "$GITLEAKS" ] || [ ! -x "$GITLEAKS" ]; then
  echo "BLOCKED: gitleaks not found (expected at ~/bin/gitleaks). Install: https://github.com/gitleaks/gitleaks/releases"
  exit 1
fi
if [ "$MODE" = staged ]; then
  "$GITLEAKS" git --pre-commit --staged --redact --no-banner . || fail=1
else
  "$GITLEAKS" git --redact --no-banner ${RANGE:+--log-opts="$RANGE"} . || fail=1
fi

if [ -f "$DENY" ]; then
  if [ "$MODE" = staged ]; then
    content="$(git diff --cached -U0 --diff-filter=ACMR | grep '^+' ; git diff --cached --name-only --diff-filter=ACMR)"
  else
    content="$(git log -p --format='%an %ae %s %b' ${RANGE:-HEAD})"
  fi
  hits=0
  while IFS= read -r term; do
    { [ -z "$term" ] || [ "${term:0:1}" = "#" ]; } && continue
    if printf '%s' "$content" | grep -qiF -- "$term"; then
      hits=$((hits + 1))
      echo "BLOCKED: private block-list term on line $(grep -nxF -- "$term" "$DENY" | cut -d: -f1) of $DENY appears in the $MODE changes"
    fi
  done < "$DENY"
  [ "$hits" -gt 0 ] && fail=1
else
  echo "warning: no private block list at $DENY (only gitleaks ran)"
fi

[ "$fail" -eq 0 ] && echo "secret scan ($MODE): clean" || echo "secret scan ($MODE): FAILED -- fix the findings above; do not skip this hook"
exit "$fail"
