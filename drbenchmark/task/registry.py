"""The tasks of the benchmark, and what is started for each of them.

A task is named `<recipe>-<task>`: its script is in `recipes/fr/<recipe>/scripts/` and its YAML
file in `recipes/fr/<recipe>/yaml/`. The recipes are in the directory of the language of the
benchmark, which is in French.

The benchmark is in French. Some of its corpora have the same annotations in other languages:
a task of such a corpus is also a task in each of them, named with the language after the name
of the task of the benchmark, `e3c-ner_clinical@en`. It has the script, the YAML file and the
prompts of the task of the benchmark, and reads another subset of the corpus. The class of a
corpus says its languages, in `drbenchmark.corpus.catalogue`: the tasks follow from it.
"""

import collections
import importlib.util
import os
import re
import sys

from .. import paths
from ..corpus import registry as corpora


# What is started for a task: the script of its recipe, with its YAML file and, for a script that
# reads several subsets of its dataset, the subset
Script = collections.namedtuple('Script', 'name config subset', defaults=[None])


# The tasks. `<recipe>-<task>`: the script is in recipes/fr/<recipe>/scripts/ and the YAML file in recipes/fr/<recipe>/yaml/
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


# The language of the tasks of the benchmark, and what is between the name of a task and another language
FRENCH, IN = 'fr', '@'


def in_the_other_languages(of_the_corpora):
    """The subset that each task reads in each of the other languages of its corpus: {task: {language: subset}}.

    The class of a corpus says the subsets that it has in other languages, by the subsets of the
    benchmark: `of_the_corpora` has the corpora by the names of their recipes. A task whose
    script is given its subset in the table of the tasks is a task in each language that has
    this subset, and the task of a corpus that has one subset reads the one of each language.
    The table has to give the subset of a task whose corpus has several subsets and other
    languages: the YAML file of the task, which gives it too, is not read here.

    The tasks of the table are in French, as the benchmark: the task of a corpus that is in
    another language has no name yet, and is refused.
    """
    found = {}
    for task, script in TASKS.items():
        corpus = of_the_corpora.get(task.split('-')[0])
        if corpus is None:
            continue
        if corpus.language != FRENCH:
            raise ValueError(f"{task}: the tasks of the table are the ones of the benchmark, which is in {FRENCH}, and the corpus {corpus.name} is in {corpus.language}")
        if not corpus.others:
            continue
        if script.subset is None and len(corpus.subsets) != 1:
            raise ValueError(f"{task}: the corpus {corpus.name} has subsets in other languages, and the table of the tasks does not give the subset that this task reads")
        subset = corpus.subsets[0] if script.subset is None else script.subset
        languages = {language: corpus.in_language(subset, language) for language in corpus.others}
        languages = {language: of_the_language for language, of_the_language in languages.items() if of_the_language is not None}
        if languages:
            found[task] = languages
    return found


# The other languages of the corpora that have several, and the subset that a task reads in each of them: {task: {language: subset}}
OTHER_LANGUAGES = in_the_other_languages(corpora.CORPORA)


def named(task, language):
    """The name of a task of the benchmark in a language: its own name in French, `e3c-ner_clinical@en` in English."""
    return task if language == FRENCH else f'{task}{IN}{language}'


def of_the_benchmark(name):
    """The task of the benchmark that a task is, whatever its language: `e3c-ner_clinical` for `e3c-ner_clinical@en`."""
    return name.partition(IN)[0]


def language_of(name):
    """The language of a task, from its name: French for a task of the benchmark."""
    return name.partition(IN)[2] or FRENCH


def started_for(name):
    """What is started for a task, from its name: the script of the task of the benchmark, which reads the subset of its language. `KeyError` for a name that is not one of a task."""
    if name in TASKS:
        return TASKS[name]
    task, language = of_the_benchmark(name), language_of(name)
    return TASKS[task]._replace(subset=OTHER_LANGUAGES[task][language])


def is_task(name):
    """Whether a name is the one of a task: one of the table of the tasks, or the same one in another language of its corpus."""
    return name in TASKS or (of_the_benchmark(name) in TASKS and language_of(name) in OTHER_LANGUAGES.get(of_the_benchmark(name), {}))


def languages_of(task):
    """The languages of a task of the benchmark: French, then the other ones of its corpus."""
    return [FRENCH, *OTHER_LANGUAGES.get(task, {})]


def about_languages(names):
    """What is added to what is said of names that are not the ones of tasks, for the tasks of the benchmark that they name in a language that their corpus does not have: their languages, or nothing."""
    asked = [of_the_benchmark(name) for name in dict.fromkeys(names) if IN in name and of_the_benchmark(name) in TASKS]
    if not asked:
        return ""
    languages = "; ".join(f"{task} is in {', '.join(languages_of(task))}" for task in dict.fromkeys(asked))
    return f". A task in another language than French is named with its language, as e3c-ner_clinical{IN}en: {languages}"


def its_tasks(names=()):
    """What follows a name that is not the one of a task: the tasks of the benchmark, and the languages of the ones that are named with a language that their corpus does not have."""
    return f"Its tasks are: {', '.join(sorted(TASKS))}" + about_languages(names)


def in_other_languages():
    """The names of the tasks of the benchmark in the other languages of their corpus, in the order of the tasks."""
    return [named(task, language) for task in TASKS for language in OTHER_LANGUAGES.get(task, {})]


def recipe_dir(task):
    """Directory of the recipe of a task: the one of its corpus, in the directory of the language of the tasks of the table, which is French.

    A task in another language of its corpus has the recipe of the task of the benchmark.
    """
    return os.path.join(paths.RECIPES_DIR, FRENCH, task.split('-')[0].lower())


def scripts_dir(task):
    """Directory of the scripts of the recipe of a task."""
    return os.path.join(recipe_dir(task), 'scripts')


def file_of(task, *names):
    """Path of a file of the recipe of a task, by its name in the recipe: `scripts/<script>`, `yaml/<file>`.

    The recipes were in `recipes/<recipe>/` before they were in the directory of their
    language. A file that is still there, and not in the recipe, is read where it is: the
    one of a recipe of one's own, or a file of one's own in a recipe of the benchmark, which
    Git does not track and nothing moved. It names what is around it from that place: the
    package in a script, the prompts next to a YAML file. A file that is in neither place is
    one of the recipe: what is said of it names where the recipes are.
    """
    of_the_recipe = os.path.join(recipe_dir(task), *names)
    earlier = os.path.join(paths.RECIPES_DIR, task.split('-')[0].lower(), *names)
    return earlier if os.path.isfile(earlier) and not os.path.isfile(of_the_recipe) else of_the_recipe


def script_of(task):
    """Path of the script of a task."""
    return file_of(task, 'scripts', started_for(task).name)


def config_of(task):
    """Path of the YAML file of a task."""
    return file_of(task, 'yaml', started_for(task).config)


def command(task, model, options=()):
    """The command of a run of a task for a model: its program and its arguments.

    The script is started by the Python that runs the command, without a shell: nothing else
    is needed, neither bash nor the launcher of the task. The script and its YAML file are given
    by their paths: the command is started from any directory, which is the one a model that
    is given by a relative path is looked for in. `options` are given to the script as they are.
    """
    script = started_for(task)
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
