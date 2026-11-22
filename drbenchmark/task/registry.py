"""The tasks of the benchmark, and what is started for each of them.

A task is named `<recipe>-<task>`: its script is in `recipes/<recipe>/scripts/` and its YAML
file in `recipes/<recipe>/yaml/`.
"""

import collections
import importlib.util
import os
import re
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

    'mediqal-mcqa_mcqu': Script('mcqu.py', 'mcqu.yaml'),
    'mediqal-mcqa_mcqm': Script('mcqm.py', 'mcqm.yaml'),

    'medexpqa-mcqa': Script('mcqa.py', 'mcqa.yaml'),

    'parhaf-cls': Script('cls.py', 'cls.yaml'),

    'fracco-ner': Script('ner.py', 'ner.yaml'),

    'frasimed-ner': Script('ner.py', 'ner.yaml'),

    'frbmedqa-mcqa': Script('mcqa.py', 'mcqa.yaml'),
}


def recipe_dir(task):
    """Directory of the recipe of a task."""
    return os.path.join(paths.RECIPES_DIR, task.split('-')[0].lower())


def scripts_dir(task):
    """Directory of the scripts of the recipe of a task."""
    return os.path.join(recipe_dir(task), 'scripts')


def script_of(task):
    """Path of the script of a task."""
    return os.path.join(scripts_dir(task), TASKS[task].name)


def config_of(task):
    """Path of the YAML file of a task."""
    return os.path.join(recipe_dir(task), 'yaml', TASKS[task].config)


def command(task, model, options=()):
    """The command of a run of a task for a model: its program and its arguments.

    The script is started by the Python that runs the command, without a shell: nothing else
    is needed, neither bash nor the launcher of the task. The script and its YAML file are given
    by their paths: the command is started from any directory, which is the one a model that
    is given by a relative path is looked for in. `options` are given to the script as they are.
    """
    script = TASKS[task]
    arguments = [sys.executable, script_of(task), '--config', config_of(task), '--model_name', model]
    if script.subset is not None:
        arguments += ['--subset', script.subset]
    return arguments + list(options)


def load_script(script):
    """The task that a script of a recipe defines, in a line `TASK = ...`: what is specific to it, to train and to predict.

    The script loads the libraries that train. A script without such a line gives an `AttributeError`.
    """
    name = "drbenchmark_task_" + re.sub(r"\W", "_", os.path.relpath(script, paths.RECIPES_DIR))
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TASK


def load(task):
    """The task of the benchmark that has this name, as its script defines it."""
    return load_script(script_of(task))
