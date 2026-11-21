"""The tasks of the benchmark, and what is started for each of them.

A task is named `<recipe>-<task>`: its script is in `recipes/<recipe>/scripts/` and its YAML
file in `recipes/<recipe>/yaml/`.
"""

import collections
import os
import sys

from .. import paths


# What is started for a task: the script of its recipe, with its YAML file and, for a script that
# reads several subsets of its dataset, the subset
Script = collections.namedtuple('Script', 'name config subset', defaults=[None])


# The tasks. `<recipe>-<task>`: the script is in recipes/<recipe>/scripts/ and the YAML file in recipes/<recipe>/yaml/
TASKS = {
    'cas-pos': Script('pos.py', 'pos.yaml'),
    'cas-cls': Script('cls.py', 'cls.yaml'),
    'cas-ner_neg': Script('ner.py', 'ner_neg.yaml'),
    'cas-ner_spec': Script('ner.py', 'ner_spec.yaml'),

    'clister-regr': Script('regr.py', 'regr.yaml'),

    'diamed-cls': Script('cls.py', 'cls.yaml'),

    'e3c-ner_clinical': Script('ner.py', 'ner.yaml', 'French_clinical'),
    'e3c-ner_temporal': Script('ner.py', 'ner.yaml', 'French_temporal'),

    'essai-pos': Script('pos.py', 'pos.yaml'),
    'essai-cls': Script('cls.py', 'cls.yaml'),
    'essai-ner_neg': Script('ner.py', 'ner_neg.yaml'),
    'essai-ner_spec': Script('ner.py', 'ner_spec.yaml'),

    'frenchmedmcqa-mcqa': Script('mcqa.py', 'mcqa.yaml'),
    'frenchmedmcqa-cls': Script('cls.py', 'cls.yaml'),

    'mantragsc-ner_emea': Script('ner.py', 'ner.yaml', 'fr_emea'),
    'mantragsc-ner_medline': Script('ner.py', 'ner.yaml', 'fr_medline'),
    'mantragsc-ner_patents': Script('ner.py', 'ner.yaml', 'fr_patents'),

    'morfitt-cls': Script('cls.py', 'cls.yaml'),

    'deft2019-ner': Script('ner.py', 'ner.yaml'),

    'deft2020-regr': Script('regr.py', 'regr.yaml'),
    'deft2020-cls': Script('cls.py', 'cls.yaml'),

    'deft2021-ner': Script('ner.py', 'ner.yaml'),
    'deft2021-cls': Script('cls.py', 'cls.yaml'),

    'pxcorpus-ner': Script('ner.py', 'ner.yaml'),
    'pxcorpus-cls': Script('cls.py', 'cls.yaml'),

    'quaero-ner_emea': Script('ner.py', 'ner.yaml', 'emea'),
    'quaero-ner_medline': Script('ner.py', 'ner.yaml', 'medline'),
}


def scripts_dir(task):
    """Directory of the scripts of the recipe of a task: a run is started there."""
    return os.path.join(paths.RECIPES_DIR, task.split('-')[0].lower(), 'scripts')


def command(task, model, options=()):
    """The command of a run of a task for a model, to start in `scripts_dir(task)`: its program and its arguments.

    The script is started by the Python that runs the command, without a shell: nothing else
    is needed, neither bash nor the launcher of the task. `options` are given to the script as they are.
    """
    script = TASKS[task]
    arguments = [sys.executable, script.name, '--config', os.path.join('..', 'yaml', script.config), '--model_name', model]
    if script.subset is not None:
        arguments += ['--subset', script.subset]
    return arguments + list(options)


def script_of(task):
    """Path of the script of a task."""
    return os.path.join(scripts_dir(task), TASKS[task].name)
