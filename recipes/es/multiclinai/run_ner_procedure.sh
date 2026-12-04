#!/usr/bin/env bash
# Apache 2.0

# The launcher can be run from any directory: it finds its files from its own location
recipe_dir="$(dirname -- "$0")"

model="$1"
shift
python "$recipe_dir/scripts/ner.py" --config="$recipe_dir/yaml/ner_procedure.yaml" --model="$model" "$@"
