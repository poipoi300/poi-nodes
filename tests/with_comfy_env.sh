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
    echo "Error: no virtualenv under $root (set COMFYUI_DIR or run: uv venv \"$root/.venv\")" >&2
    exit 1
fi

venv=$(CDPATH='' cd -P -- "$venv" && pwd -P)
echo "Activating ComfyUI virtual environment: $venv" >&2

activate_here() {
    # Real activate scripts (e.g. uv's $OSTYPE check) are not written for set -u.
    set +u
    # shellcheck disable=SC1091
    . "$venv/bin/activate"
    set -u
}

make_init_dir() {
    tmp_base=${TMPDIR:-/tmp}
    tmp_base=$(CDPATH='' cd -P -- "$tmp_base" && pwd -P)
    init_dir=$(mktemp -d "${tmp_base%/}/poi-comfy-env.XXXXXX")
    trap 'rm -rf -- "$init_dir"' EXIT
    trap 'exit 1' HUP INT TERM
}

append_activate_snippet() {
    cat >> "$1" <<'EOF'
_poi_comfy_nounset=0
case $- in
    *u*) _poi_comfy_nounset=1; set +u ;;
esac
. "$_poi_comfy_venv/bin/activate"
if [ "$_poi_comfy_nounset" = 1 ]; then
    set -u
fi
unset _poi_comfy_venv _poi_comfy_nounset
EOF
}

if [ "$#" -gt 0 ]; then
    activate_here
    cd -- "$nodes_dir"
    exec "$@"
fi

user_shell=${SHELL:-/bin/sh}
shell_name=$(basename -- "$user_shell")

if [ -t 0 ] && command -v -- "$user_shell" >/dev/null 2>&1; then
    case "$shell_name" in
        bash)
            # Exported POSIXLY_CORRECT makes bash ignore --rcfile; bash-as-/bin/sh
            # sets it unexported, so check ENVIRON rather than ${POSIXLY_CORRECT+x}.
            if ! awk 'BEGIN { exit !("POSIXLY_CORRECT" in ENVIRON) }'; then
                make_init_dir
                # Delete the temp dir immediately (bash has already read the rcfile)
                # so an early exit/exec in ~/.bashrc cannot leak it.
                cat > "$init_dir/bashrc" <<'EOF'
command rm -rf -- "$_POI_COMFY_INIT_DIR"
_poi_comfy_venv=$_POI_COMFY_VENV
unset _POI_COMFY_INIT_DIR _POI_COMFY_VENV
if [ -n "${HOME:-}" ] && [ -f "$HOME/.bashrc" ] && [ -r "$HOME/.bashrc" ]; then
    . "$HOME/.bashrc"
fi
EOF
                append_activate_snippet "$init_dir/bashrc"
                echo "Starting a shell in $nodes_dir" >&2
                cd -- "$nodes_dir"
                export _POI_COMFY_INIT_DIR="$init_dir"
                export _POI_COMFY_VENV="$venv"
                exec "$user_shell" --rcfile "$init_dir/bashrc" -i
            fi
            ;;
        zsh)
            make_init_dir
            # Chain the user's .zshenv with their real ZDOTDIR, then point ZDOTDIR
            # (unexported) at $init_dir so zsh runs our .zshrc next.
            cat > "$init_dir/.zshenv" <<'EOF'
_poi_comfy_init_dir=$_POI_COMFY_INIT_DIR
_poi_comfy_venv=$_POI_COMFY_VENV
if [ "${_POI_COMFY_ORIG_ZDOTDIR_SET:-0}" = 1 ]; then
    export ZDOTDIR="$_POI_COMFY_ORIG_ZDOTDIR"
else
    unset ZDOTDIR
fi
unset _POI_COMFY_INIT_DIR _POI_COMFY_VENV _POI_COMFY_ORIG_ZDOTDIR _POI_COMFY_ORIG_ZDOTDIR_SET
_poi_comfy_rc_dir=${ZDOTDIR:-${HOME:-}}
if [ -n "$_poi_comfy_rc_dir" ] && [ -f "$_poi_comfy_rc_dir/.zshenv" ] && [ -r "$_poi_comfy_rc_dir/.zshenv" ]; then
    . "$_poi_comfy_rc_dir/.zshenv"
fi
unset _poi_comfy_rc_dir
if [ -n "${ZDOTDIR+x}" ]; then
    _poi_comfy_zdotdir_set=1
    _poi_comfy_zdotdir=$ZDOTDIR
    case ${(t)ZDOTDIR} in
        *export*) _poi_comfy_zdotdir_export=1 ;;
        *) _poi_comfy_zdotdir_export=0 ;;
    esac
else
    _poi_comfy_zdotdir_set=0
    _poi_comfy_zdotdir_export=0
fi
if [[ -o interactive && -o rcs ]]; then
    ZDOTDIR=$_poi_comfy_init_dir
    typeset +x ZDOTDIR
    return 0
fi
command rm -rf -- "$_poi_comfy_init_dir"
unset _poi_comfy_init_dir _poi_comfy_zdotdir_set _poi_comfy_zdotdir _poi_comfy_zdotdir_export
EOF
            append_activate_snippet "$init_dir/.zshenv"
            # Delete the temp dir before sourcing the user's .zshrc, restore their
            # ZDOTDIR (and export flag), then activate the venv last.
            cat > "$init_dir/.zshrc" <<'EOF'
command rm -rf -- "$_poi_comfy_init_dir"
if [ "${_poi_comfy_zdotdir_set:-0}" = 1 ]; then
    ZDOTDIR=$_poi_comfy_zdotdir
    if [ "${_poi_comfy_zdotdir_export:-0}" = 1 ]; then
        export ZDOTDIR
    else
        typeset +x ZDOTDIR
    fi
else
    unset ZDOTDIR
fi
unset _poi_comfy_init_dir _poi_comfy_zdotdir_set _poi_comfy_zdotdir _poi_comfy_zdotdir_export
_poi_comfy_rc_dir=${ZDOTDIR:-${HOME:-}}
if [ -n "$_poi_comfy_rc_dir" ] && [ -f "$_poi_comfy_rc_dir/.zshrc" ] && [ -r "$_poi_comfy_rc_dir/.zshrc" ]; then
    . "$_poi_comfy_rc_dir/.zshrc"
fi
unset _poi_comfy_rc_dir
EOF
            append_activate_snippet "$init_dir/.zshrc"
            echo "Starting a shell in $nodes_dir" >&2
            cd -- "$nodes_dir"
            if [ -n "${ZDOTDIR+x}" ]; then
                export _POI_COMFY_ORIG_ZDOTDIR_SET=1
                export _POI_COMFY_ORIG_ZDOTDIR="$ZDOTDIR"
            else
                export _POI_COMFY_ORIG_ZDOTDIR_SET=0
                unset _POI_COMFY_ORIG_ZDOTDIR
            fi
            export _POI_COMFY_INIT_DIR="$init_dir"
            export _POI_COMFY_VENV="$venv"
            export ZDOTDIR="$init_dir"
            exec "$user_shell"
            ;;
    esac
fi

activate_here
cd -- "$nodes_dir"
echo "Starting a shell in $nodes_dir (if your shell rc resets PATH, run: . \"$venv/bin/activate\")" >&2
exec "$user_shell"
