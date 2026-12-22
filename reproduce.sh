#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
shasum -a 256 -c inputs.sha256
python3 main.py
shasum -a 256 -c output.sha256
