#!/usr/bin/env sh
set -eu
python -m ruff check --fix .
python -m ruff format .
