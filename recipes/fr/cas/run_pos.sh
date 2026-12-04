#!/usr/bin/env bash
# Apache 2.0

# The launcher can be run from any directory: it finds its files from its own location
recipe_dir="$(dirname -- "$0")"

model="$1"
shift
python "$recipe_dir/scripts/pos.py" --config="$recipe_dir/yaml/pos.yaml" --model="$model" "$@"
