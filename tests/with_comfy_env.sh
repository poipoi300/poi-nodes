#!/bin/sh
# Linux port of with_comfy_env.bat: run a command (default: an interactive
# shell) inside the ComfyUI virtualenv, starting in the poi-nodes folder.
#
# ComfyUI root: $COMFYUI_DIR, else the folder holding custom_nodes/ when this
# checkout lives in ComfyUI/custom_nodes/ (the layout used on Windows), else
# ~/src/ComfyUI.
# The venv is <root>/.venv (uv) or <root>/venv.
#
# Usage: tests/with_comfy_env.sh [command [args...]]
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
nodes_dir=$(dirname -- "$here")
nodes_parent=$(dirname -- "$nodes_dir")

if [ -n "${COMFYUI_DIR:-}" ]; then
    root=$COMFYUI_DIR
elif [ "$(basename -- "$nodes_parent")" = custom_nodes ]; then
    root=$(dirname -- "$nodes_parent")
else
    root=$HOME/src/ComfyUI
fi

if [ -f "$root/.venv/bin/activate" ]; then
    venv=$root/.venv
elif [ -f "$root/venv/bin/activate" ]; then
    venv=$root/venv
else
    echo "Error: no virtualenv under $root (set COMFYUI_DIR, create it with: uv venv)" >&2
    exit 1
fi

echo "Activating ComfyUI virtual environment: $venv" >&2
# shellcheck disable=SC1091
. "$venv/bin/activate"
cd "$nodes_dir"
if [ "$#" -eq 0 ]; then
    echo "Starting a shell in $nodes_dir" >&2
    exec "${SHELL:-/bin/sh}"
fi
exec "$@"
