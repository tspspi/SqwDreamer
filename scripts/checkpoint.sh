#!/bin/sh
# Inspect/stage explicitly first; any failed check prevents the commit.
set -eu
if [ "$#" -ne 1 ]; then
    echo 'Usage: sh scripts/checkpoint.sh "Commit message"' >&2
    exit 2
fi
python3.11 scripts/check_public.py
git diff --cached --check
git -c commit.gpgsign=false commit --no-gpg-sign -m "$1"
