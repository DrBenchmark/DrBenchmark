"""Where the files of the repository are: the recipes, the corpora, the runs, the models and the reports.

They are found from the location of this file: the commands can be run from any directory.
"""

import os

# The directory of the package: this file is in it
PACKAGE_DIR = os.path.dirname(os.path.realpath(__file__))
# The root of the repository, which has the package
REPO_DIR = os.path.dirname(PACKAGE_DIR)

# The recipes: the scripts and the YAML files of the tasks, and what describes their corpora. They are in the directory of the
# language of the benchmark, which is in French: `recipes/fr/<recipe>/`
RECIPES_DIR = os.path.join(REPO_DIR, "recipes")
# The corpora, in the format that the runs read: `corpora/<corpus>/<subset>/`
CORPORA_DIR = os.path.join(REPO_DIR, "corpora")
# The results of the runs: `runs/<task>/<run>.json`
RUNS_DIR = os.path.join(REPO_DIR, "runs")
# The models: the copies of the ones that are fine-tuned, and the ones that the runs keep
MODELS_DIR = os.path.join(REPO_DIR, "models")
PRETRAINED_DIR = os.path.join(MODELS_DIR, "pretrained")
FINE_TUNED_DIR = os.path.join(MODELS_DIR, "fine_tuned")
# Where the tools write the scores, the tables and the figures
REPORTS_DIR = os.path.join(REPO_DIR, "reports")
# The profiles of the SLURM clusters, and the logs of the jobs and of the runs that are done at the same time
SLURM_DIR = os.path.join(REPO_DIR, "slurm")
LOGS_DIR = os.path.join(REPO_DIR, "logs")
# The models to evaluate, with their short names
MODELS_FILE = os.path.join(REPO_DIR, "models.yaml")
# The values of the options that are the same for every task
CONFIG_FILE = os.path.join(REPO_DIR, "config.yaml")
