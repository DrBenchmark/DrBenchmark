#!/usr/bin/env python3

# Apache 2.0

import sys
from pathlib import Path

# The package `drbenchmark` is at the root of the repository, which is added to the search path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from drbenchmark.train import arguments  # noqa: E402

if __name__ == '__main__':
    # A run whose results exist stops here, before the libraries that train are loaded: it takes seconds
    arguments.stop_if_already_computed()

from drbenchmark.task import multi_label_classification  # noqa: E402

# What is specific to the task: the code that the recipes share does the rest
TASK = multi_label_classification.Task(dataset="DrBenchmark/CLEFeHealth2019", text_column="text")

if __name__ == '__main__':
    TASK.train()
