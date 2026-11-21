"""Where the files of the repository are: the recipes, the models and the reports.

They are found from the location of this file: the commands can be run from any directory.
"""

import os

# The directory of the package: this file is in it
PACKAGE_DIR = os.path.dirname(os.path.realpath(__file__))
# The root of the repository, which has the package
REPO_DIR = os.path.dirname(PACKAGE_DIR)

# The recipes: the scripts and the YAML files of the tasks, the results of the runs and the models that they keep
RECIPES_DIR = os.path.join(REPO_DIR, "recipes")
# The copies of the models, for the offline mode
MODELS_DIR = os.path.join(REPO_DIR, "models")
# Where the tools write the scores, the tables and the figures
REPORTS_DIR = os.path.join(REPO_DIR, "reports")
# The models to evaluate, one per line
MODELS_FILE = os.path.join(REPO_DIR, "models.txt")
# The values of the options that are the same for every task
CONFIG_FILE = os.path.join(REPO_DIR, "config.yaml")
