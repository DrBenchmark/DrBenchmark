#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Status     To validate 12/06/2023 Yanis LABRAK
# Apache 2.0

import sys
from pathlib import Path

# The package `drbenchmark` is at the root of the repository, which is added to the search path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from drbenchmark.train import arguments  # noqa: E402

if __name__ == '__main__':
    # A run whose results exist stops here, before the libraries that train are loaded: it takes seconds
    arguments.stop_if_already_computed()

from drbenchmark.task import sequence_classification  # noqa: E402


def build_text(e, tokenizer):
    return f"{' '.join(e['tokens'])}"


# What is specific to the task: the code that the recipes share does the rest
TASK = sequence_classification.Task(dataset="DrBenchmark/PxCorpus", build_text=build_text, inputs={"tokens": "words"})


if __name__ == '__main__':
    TASK.train()
