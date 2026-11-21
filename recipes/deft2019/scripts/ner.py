#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Status     Validated 15/06/2023 Yanis LABRAK
# Apache 2.0

import sys
from pathlib import Path

# The package `drbenchmark` is at the root of the repository, which is added to the search path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from drbenchmark.train import arguments  # noqa: E402

if __name__ == '__main__':
    # A run whose results exist stops here, before the libraries that train are loaded: it takes seconds
    arguments.stop_if_already_computed()

from drbenchmark.task import token_classification  # noqa: E402

# What is specific to the task: the code that the recipes share does the rest
TASK = token_classification.Task(dataset="../../../drbenchmark/corpus/converters/deft2019.py", metric_for_best_model="accuracy", needs_data_dir=True)

if __name__ == '__main__':
    TASK.train()
