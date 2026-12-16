#!/usr/bin/env bash
# visage-hpc.sh — ViSAGE on an HPC cluster: one script for everything.
#
#   ./visage-hpc.sh                 set up (the first time), then choose what
#                                   to do: a SAGE26 box, a lightcone with its
#                                   photometry and validation report, ViSAGE on
#                                   a compute node, the halo index, ...  It
#                                   writes the Slurm scripts and submits them.
#   ./visage-hpc.sh watch           the jobs it submitted, and how to open
#                                   ViSAGE running on a compute node
#   ./visage-hpc.sh install [VENV]  only set up (or update) ViSAGE's Python
#                                   environment, asking nothing
#
# Needs no display.  Setting up: finds Python 3.11+ (loading the site's
# Python module where it knows it; PYTHON=/path/to/python3 to choose one),
# makes a venv and installs ViSAGE into it, editable, so `git pull` updates
# it.  Settings are kept in ~/.config/visage/hpc.json.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF="${XDG_CONFIG_HOME:-$HOME/.config}/visage/hpc.json"

setting() {  # a value kept in the settings file ("" if none)
  [ -f "$CONF" ] || { echo ""; return; }
  sed -n "s/.*\"$1\": *\"\([^\"]*\)\".*/\1/p" "$CONF" | head -1
}

site_modules() {  # ViSAGE's modules on a site we know ("" elsewhere)
  case "$(hostname)" in
    tooarrana*|farnarkle*|dave*|gina*) echo "gcc/14.2.0 python/3.13.1" ;;  # OzSTAR
  esac
}

load_python() {  # ViSAGE's own modules, alone, where we know the site
  command -v module >/dev/null 2>&1 || return 0
  local mods
  mods="$(site_modules)"
  if [ -n "$mods" ]; then
    # Alone: the user's own modules can clash (another Python's numpy on
    # PYTHONPATH, another compiler's libraries).
    module purge >/dev/null 2>&1 || true
    # shellcheck disable=SC2086
    module load $mods >/dev/null 2>&1 || {
      echo "Couldn't load the modules ViSAGE needs here: $mods" >&2
      echo "(module avail; then tell ViSAGE's developers)" >&2
      exit 1
    }
    echo "Modules: $mods (others unloaded)"
    return 0
  fi
  local mod
  mod="$(setting python_module)"
  [ -n "$mod" ] && { module load "$mod" >/dev/null 2>&1 || true; }
}

install_env() {  # make (or reuse) the venv at $1 and install ViSAGE into it
  local venv="$1" python="${PYTHON:-python3}"
  if ! command -v "$python" >/dev/null 2>&1; then
    echo "No '$python' found.  Load your cluster's Python module (e.g."
    echo "  module load python/3.12) or set PYTHON=/path/to/python3, then"
    echo "run this again."
    exit 1
  fi
  if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo "ViSAGE needs Python 3.11 or newer; '$python' is" \
      "$("$python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')."
    exit 1
  fi
  echo "Python $("$python" -c 'import sys; print("%d.%d" % sys.version_info[:2], sys.executable)')"
  if [ -d "$venv" ]; then
    echo "Using the environment at $venv"
  else
    echo "Making an environment at $venv ..."
    "$python" -m venv "$venv"
  fi
  # shellcheck source=/dev/null
  source "$venv/bin/activate"
  # No pip cache: it would fill the small home quota (~/.cache/pip).
  pip install --quiet --no-cache-dir --upgrade pip
  echo "Installing ViSAGE from $HERE (editable: git pull updates it) ..."
  # [sed]: fsps + astropy, for photometry (astropy also writes the cones'
  # FITS files and gives their cosmology).
  pip install --quiet --no-cache-dir -e "$HERE[sed]"
  # The stellar libraries FSPS reads (about 1 GB): $SPS_HOME, or a copy in
  # the venv (on the project disk, not the small home quota), which ViSAGE
  # finds by itself.  Not downloaded from here: a login node isn't for big
  # transfers, the cluster's data-mover nodes are.
  if [ ! -d "${SPS_HOME:-$venv/fsps}/SPECTRA" ]; then
    echo ""
    echo "Photometry needs the FSPS stellar libraries (~1 GB), once.  On a"
    echo "data-mover node (OzSTAR: ssh data-mover01.hpc.swin.edu.au), run:"
    if [ -d "$HOME/.visage/fsps/SPECTRA" ]; then
      echo "  mv $HOME/.visage/fsps $venv/fsps"
    else
      echo "  git clone --depth 1 https://github.com/cconroy20/fsps $venv/fsps"
    fi
    echo ""
  fi
  # CuPy (photometry on a GPU) where the cluster has GPUs.
  if command -v sinfo >/dev/null 2>&1 && sinfo -h -o %G 2>/dev/null | grep -q gpu; then
    echo "GPUs here: installing CuPy for photometry on a GPU ..."
    pip install --quiet --no-cache-dir cupy-cuda12x
  fi
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "(ffmpeg not found: recordings as MOV need it; e.g. module load ffmpeg)"
  fi
}

load_python
VENV="$(setting venv)"

if [ "${1:-}" = "install" ]; then
  VENV="${2:-${VENV:-$(dirname "$HERE")/visage-env}}"
  install_env "$VENV"
  echo "Done.  Run ./visage-hpc.sh to choose what to do."
  exit 0
fi

if [ -z "$VENV" ] || [ ! -x "$VENV/bin/python" ]; then
  echo "ViSAGE on HPC: first-time setup"
  DEFAULT_VENV="$(dirname "$HERE")/visage-env"
  read -r -p "Where should ViSAGE's Python environment go? [$DEFAULT_VENV]: " VENV
  VENV="${VENV:-$DEFAULT_VENV}"
  install_env "$VENV"
fi

# shellcheck source=/dev/null
source "$VENV/bin/activate"
export VISAGE_HPC_VENV="$VENV"
exec python -m visage.hpc "$@"
