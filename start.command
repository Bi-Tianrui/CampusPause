#!/bin/sh
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
  printf '%s\n' '需要 Python 3.9 或更新版本。安装后请重新打开本文件。'
  exit 1
fi
exec python3 -X utf8 run.py "$@"
