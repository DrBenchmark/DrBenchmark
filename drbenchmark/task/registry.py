"""The tasks of the benchmark and of the corpora of the other languages, and what is started for each of them.

A task is named `<recipe>-<task>`: its script is in `recipes/<language>/<recipe>/scripts/` and
its YAML file in `recipes/<language>/<recipe>/yaml/`. The recipe of a corpus is in the directory
of the language of the corpus. The benchmark is in French: its recipes are in `recipes/fr/`.

The catalogue also has corpora in other languages, as PharmaCoNER, which is in Spanish. Their
tasks are named in the same way, `pharmaconer-ner`, and their recipes are in the directory of
their language, `recipes/es/pharmaconer/`. They are not tasks of the benchmark: the table has
them by language, after its tasks.

Some corpora have the same annotations in several languages: a task of such a corpus is also a
task in each of its other languages, named with the language after its name,
`e3c-ner_clinical@en`. It reads another subset of the corpus. Its script and its YAML file are
the ones of the recipe that the corpus has in the directory of this language, as
`recipes/it/multicardioner/`, and the ones of the task itself when this directory does not have
them. Its prompts are the ones that are next to the YAML file that is read: a recipe that has
prompts in its language has its YAML file. The class of a corpus says its languages, in
`drbenchmark.corpus.catalogue`: the tasks follow from it.
"""

import collections
import importlib.util
import os
import re
import sys

from .. import paths
from ..corpus import registry as corpora
from ..corpus.base import is_language_code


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


# The tasks of the corpora of the catalogue that are in another language than the benchmark, by this language. They are named as the
# tasks of the benchmark, `<recipe>-<task>`: the script is in recipes/<language>/<recipe>/scripts/ and the YAML file in
# recipes/<language>/<recipe>/yaml/. They are not tasks of the benchmark: `--tasks all` does not start them
IN_LANGUAGES = {
    'de': {
        'grascco-ner': Script('ner.py', 'ner.yaml'),

        'gptnermed-ner': Script('ner.py', 'ner.yaml'),

        'clefehealth2019-cls': Script('cls.py', 'cls.yaml'),
    },
    'es': {
        'pharmaconer-ner': Script('ner.py', 'ner.yaml'),

        'cantemist-ner': Script('ner.py', 'ner.yaml'),

        'distemist-ner': Script('ner.py', 'ner.yaml'),

        'medprocner-ner': Script('ner.py', 'ner.yaml'),

        'meddocan-ner': Script('ner.py', 'ner.yaml'),

        'meddoprof-ner': Script('ner.py', 'ner.yaml'),
        'meddoprof-ner_class': Script('ner.py', 'ner_class.yaml'),

        'meddoplace-ner': Script('ner.py', 'ner.yaml'),

        'ctebmsp-ner_umls': Script('ner.py', 'ner_umls.yaml'),
        'ctebmsp-ner_cues': Script('ner.py', 'ner_cues.yaml'),

        'symptemist-ner': Script('ner.py', 'ner.yaml'),

        'livingner-ner': Script('ner.py', 'ner.yaml'),

        'multicardioner-ner_disease': Script('ner.py', 'ner_disease.yaml', 'disease'),
        'multicardioner-ner_drug': Script('ner.py', 'ner_drug.yaml', 'drug'),

        'wl-ner': Script('ner.py', 'ner.yaml'),

        'codiesp-cls_diagnoses': Script('cls.py', 'cls_diagnoses.yaml'),
        'codiesp-cls_procedures': Script('cls.py', 'cls_procedures.yaml'),

        'multiclinai-ner_disease': Script('ner.py', 'ner_disease.yaml', 'disease'),
        'multiclinai-ner_symptom': Script('ner.py', 'ner_symptom.yaml', 'symptom'),
        'multiclinai-ner_procedure': Script('ner.py', 'ner_procedure.yaml', 'procedure'),

        'headqa-mcqa': Script('mcqa.py', 'mcqa.yaml'),

        'headqav2-mcqa': Script('mcqa.py', 'mcqa.yaml'),
    },
    'it': {
        'psynit-ner': Script('ner.py', 'ner.yaml'),

        'medqait-mcqa': Script('mcqa.py', 'mcqa.yaml'),

        'medmcqait-mcqa': Script('mcqa.py', 'mcqa.yaml'),
    },
    'nl': {
        'medqadutch-mcqa': Script('mcqa.py', 'mcqa.yaml'),
    },
}


# The language of the tasks of the benchmark, and what is between the name of a task and another language of its corpus
FRENCH, IN = 'fr', '@'


def by_language():
    """The tasks of the table by the language of their corpus: the ones of the benchmark, which is in French, then the ones of the other languages, in the order of their codes."""
    if FRENCH in IN_LANGUAGES:
        raise ValueError(f"The tasks of the corpora in {FRENCH} are the ones of the benchmark, in `TASKS`: the table of the other languages has none")
    return {FRENCH: TASKS, **dict(sorted(IN_LANGUAGES.items()))}


def in_the_table(task):
    """What the table has for a task, with the language of its corpus: (language, what is started). None for a name that the table does not have."""
    return next(((language, tasks[task]) for language, tasks in by_language().items() if task in tasks), None)


def in_the_other_languages(of_the_corpora):
    """The subset that each task reads in each of the other languages of its corpus: {task: {language: subset}}.

    The class of a corpus says the subsets that it has in other languages, by its own subsets:
    `of_the_corpora` has the corpora by the names of their recipes. A task whose script is
    given its subset in the table of the tasks is a task in each language that has this
    subset, and the task of a corpus that has one subset reads the one of each language. The
    table has to give the subset of a task whose corpus has several subsets and other
    languages: the YAML file of the task, which gives it too, is not read here.

    A task is in the table once, with the tasks of the language of its corpus: the ones of
    the benchmark for a French corpus. A task that is elsewhere is refused, and so is a name
    that says a language: it is the name of a task in another language of its corpus.
    """
    found, placed = {}, {}
    for of_the_table, tasks in by_language().items():
        for task, script in tasks.items():
            if task in placed:
                raise ValueError(f"{task} is in the table of the tasks twice: with the tasks of the corpora in {placed[task]}, and with the ones in {of_the_table}")
            placed[task] = of_the_table
            if IN in task:
                raise ValueError(f"{task}: a task of the table is named without a language, which is the one of its corpus. A task in another language of its corpus is not in the table")
            corpus = of_the_corpora.get(task.split('-')[0])
            if corpus is None:
                continue
            if corpus.language != of_the_table:
                raise ValueError(f"{task}: the table has it with the tasks of the corpora in {of_the_table}, and the corpus {corpus.name} is in {corpus.language}")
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


def of_the_benchmark(name):
    """The task of the table that a task is, whatever its language: `e3c-ner_clinical` for `e3c-ner_clinical@en`."""
    return name.partition(IN)[0]


def language_of(name):
    """The language of a task, from its name: the one that the name says, or the one of the corpus of the task.

    The corpus of a task of the benchmark is French, and so is taken the one of a name that the
    table does not have: a task of one's own, which the table of the benchmark is given.
    """
    task, _, language = name.partition(IN)
    return language or (in_the_table(task) or (FRENCH,))[0]


def named(task, language):
    """The name of a task of the table in a language: its own name in the language of its corpus, `e3c-ner_clinical@en` in English for a French corpus."""
    return task if language == language_of(task) else f'{task}{IN}{language}'


def started_for(name):
    """What is started for a task, from its name: the script of the task of the table, which reads the subset of the language. `KeyError` for a name that is not one of a task."""
    found = in_the_table(name)
    if found is not None:
        return found[1]
    task, _, language = name.partition(IN)
    subset = OTHER_LANGUAGES[task][language]
    return in_the_table(task)[1]._replace(subset=subset)


def is_task(name):
    """Whether a name is the one of a task: one of the table of the tasks, or the same one in another language of its corpus."""
    task, _, language = name.partition(IN)
    return in_the_table(name) is not None or (in_the_table(task) is not None and language in OTHER_LANGUAGES.get(task, {}))


def languages_of(task):
    """The languages of a task of the table: the one of its corpus, then the other ones of this corpus."""
    return [language_of(task), *OTHER_LANGUAGES.get(task, {})]


def about_languages(names):
    """What is added to what is said of names that are not the ones of tasks, for the tasks of the table that they name in a language that their corpus does not have: their languages, or nothing."""
    asked = [of_the_benchmark(name) for name in dict.fromkeys(names) if IN in name and in_the_table(of_the_benchmark(name)) is not None]
    if not asked:
        return ""
    languages = "; ".join(f"{task} is in {', '.join(languages_of(task))}" for task in dict.fromkeys(asked))
    return f". A task in another language than the one of its corpus is named with this language, as e3c-ner_clinical{IN}en: {languages}"


def of_other_corpora():
    """The names of the tasks of the corpora that are in another language than the benchmark, in the order of their languages, then of the table."""
    return [task for language, tasks in by_language().items() if language != FRENCH for task in tasks]


def its_tasks(names=()):
    """What follows a name that is not the one of a task: the tasks of the benchmark, the ones of the corpora of the other languages, and the languages of the ones that are named with a language that their corpus does not have."""
    others = "; ".join(f"in {language}: {', '.join(sorted(tasks))}" for language, tasks in by_language().items() if language != FRENCH and tasks)
    return f"Its tasks are: {', '.join(sorted(TASKS))}" + (f". The tasks of the corpora of other languages are, {others}" if others else "") + about_languages(names)


def in_other_languages():
    """The names of the tasks of the table in the other languages of their corpus, in the order of the tasks."""
    return [named(task, language) for tasks in by_language().values() for task in tasks for language in OTHER_LANGUAGES.get(task, {})]


# What `subset_of` gives for a task whose subset is said by its YAML file alone
NOT_SAID = object()


def subset_of(name):
    """The subset of its corpus that a task reads, as the table or the catalogue says it: `NOT_SAID` when only the YAML file of the task does.

    The one that the table gives to its script, or the one of its language for a task in
    another language of its corpus, or the only subset of a corpus that has one.
    """
    script = started_for(name)
    if script.subset is not None:
        return script.subset
    corpus = corpora.CORPORA.get(of_the_benchmark(name).split('-')[0])
    return corpus.subsets[0] if corpus is not None and len(corpus.subsets) == 1 else NOT_SAID


def named_by(task, subset):
    """The task that a YAML file names, for the subset that its script is given: None when the table has no such task.

    The YAML file of a recipe names its task, `cas-ner_neg`, or what the tasks of its script
    share when the subset says the rest: `e3c-ner` is `e3c-ner_clinical` for the subset
    `French_clinical`, and `e3c-ner_clinical@en` for `English_clinical`. The task is the one
    of the table, in one of its languages, whose name is this one, alone or followed by what
    the subset says, and that reads this subset. A name that is the one of a task is this
    task for a subset that the table says nothing of, and whatever its subset when its YAML
    file alone says it: the tasks that are named after it do not take its runs.
    """
    if in_the_table(task) is not None and subset_of(task) is NOT_SAID:
        return task
    extended = [name for name in (*(name for tasks in by_language().values() for name in tasks), *in_other_languages())
                if name == task or name.startswith((task + '_', task + IN))]
    # A task whose subset is said by its YAML file alone reads none that is known here: `NOT_SAID` is no subset
    reading = [name for name in extended if subset_of(name) == subset]
    if len(reading) == 1 or task in reading:
        return task if task in reading else reading[0]
    return task if not reading and in_the_table(task) is not None else None


def language_directory(name):
    """The language whose directory has the recipe of a task in another language of its corpus, from its name: None for a task of the table, and for what is not the code of a language."""
    language = name.partition(IN)[2]
    return language if is_language_code(language) else None


def recipe_dir(task):
    """Directory of the recipe of the corpus of a task, in the directory of the language of this corpus: `recipes/es/pharmaconer/`.

    The recipe of a task of the benchmark is in `recipes/fr/`, and so is looked for the one
    of a name that the table does not have. A task in another language of its corpus has the
    recipe of the task of the table, and the one that this corpus has in the directory of its
    own language: see `file_of`.
    """
    task = of_the_benchmark(task)
    return os.path.join(paths.RECIPES_DIR, language_of(task), task.split('-')[0].lower())


def scripts_dir(task):
    """Directory of the scripts of the recipe of the corpus of a task."""
    return os.path.join(recipe_dir(task), 'scripts')


def file_of(task, *names):
    """Path of a file of the recipe of a task, by its name in the recipe: `scripts/<script>`, `yaml/<file>`.

    A task in another language of its corpus, `multicardioner-ner_drug@it`, has the script
    and the YAML file of the recipe that the corpus has in the directory of this language,
    `recipes/it/multicardioner/`. A file that this directory does not have is the one of the
    task of the table. The prompts of a task are not asked for here: they are the ones next
    to its YAML file, in the language of the recipe that has this file.

    The recipes were in `recipes/<recipe>/` before they were in the directory of their
    language. A file that is still there, and not in the recipe, is read where it is: the
    one of a recipe of one's own, or a file of one's own in a recipe of the benchmark, which
    Git does not track and nothing moved. It names what is around it from that place: the
    package in a script, the prompts next to a YAML file. A file that is in none of these
    places is one of the recipe of the corpus: what is said of it names where this recipe is.
    """
    recipe, language = of_the_benchmark(task).split('-')[0].lower(), language_directory(task)
    of_the_recipe = os.path.join(recipe_dir(task), *names)
    in_its_language = [os.path.join(paths.RECIPES_DIR, language, recipe, *names)] if language is not None else []
    earlier = os.path.join(paths.RECIPES_DIR, recipe, *names)
    return next((place for place in (*in_its_language, of_the_recipe, earlier) if os.path.isfile(place)), of_the_recipe)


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
