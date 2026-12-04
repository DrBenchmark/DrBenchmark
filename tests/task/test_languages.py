"""Tests of the tasks in other languages than French: a task of a corpus that has several languages is a task in each of them, `e3c-ner_clinical@en`."""

import os

import pytest

from helpers import ALL_TASKS, IN_OTHER_LANGUAGES, TASKS, Task

from drbenchmark.metrics import registry as scores
from drbenchmark.task import registry


def test_names_of_the_tasks_in_other_languages():
    names = registry.in_other_languages()
    assert set(names) == {
        *(f"e3c-ner_{task}@{language}" for task in ("clinical", "temporal") for language in ("eu", "en", "it", "es")),
        *(f"mantragsc-ner_emea@{language}" for language in ("de", "en", "es", "nl")),
        *(f"mantragsc-ner_medline@{language}" for language in ("de", "es", "nl")),
        "mantragsc-ner_patents@de", "mantragsc-ner_patents@en",
    }
    assert len(names) == 17 and not set(names) & set(TASKS) and [task.name for task in IN_OTHER_LANGUAGES] == names
    # In the order of the tasks of the benchmark, and of the languages of a task
    order = list(TASKS)
    assert [order.index(registry.of_the_benchmark(name)) for name in names] == sorted(order.index(registry.of_the_benchmark(name)) for name in names)
    assert names[:4] == [f"{registry.of_the_benchmark(names[0])}@{language}" for language in registry.OTHER_LANGUAGES[registry.of_the_benchmark(names[0])]]
    # The benchmark has its 34 tasks, in French
    assert len(TASKS) == 34 and all(registry.language_of(name) == "fr" and registry.of_the_benchmark(name) == name for name in TASKS)


def test_languages_of_the_tasks_follow_from_the_classes_of_the_corpora(monkeypatch):
    """A task is a task in each other language of its corpus that has the subset which it reads."""
    from drbenchmark.corpus import registry as corpora

    class Several(corpora.Corpus):
        subsets = ("a", "b")
        others = {"en": ("a_en", None), "it": ("a_it", "b_it")}

    class Alone(corpora.Corpus):
        subsets = ("only",)
        others = {"es": ("solo",)}

    class Bare(corpora.Corpus):
        others = {"de": ("german",)}

    script = registry.Script("ner.py", "ner.yaml")
    monkeypatch.setattr(registry, "TASKS", {
        # The subset that a task reads is the one that the table gives to its script
        "several-ner_b": script._replace(subset="b"), "several-ner_a": script._replace(subset="a"), "several-ner_c": script._replace(subset="c"),
        # A script that is given none reads the only subset of its corpus, and a subset that its corpus does not have is in no other language
        "alone-cls": script, "bare-mcqa": script, "alone-ner": script._replace(subset="another"),
        # A corpus that the catalogue does not have
        "elsewhere-cls": script,
    })
    found = registry.in_the_other_languages({"several": Several(), "alone": Alone(), "bare": Bare()})
    assert found == {"several-ner_b": {"it": "b_it"}, "several-ner_a": {"en": "a_en", "it": "a_it"}, "alone-cls": {"es": "solo"}, "bare-mcqa": {"de": "german"}}
    # In the order of the tasks, and of the languages of their corpus
    assert list(found) == ["several-ner_b", "several-ner_a", "alone-cls", "bare-mcqa"] and list(found["several-ner_a"]) == ["en", "it"]
    assert registry.in_the_other_languages({}) == {}

    # The table gives the subset of a task whose corpus has several subsets and other languages: the YAML file of the task is not read here
    monkeypatch.setitem(registry.TASKS, "several-cls", script)
    with pytest.raises(ValueError) as error:
        registry.in_the_other_languages({"several": Several()})
    assert str(error.value) == "several-cls: the corpus Several has subsets in other languages, and the table of the tasks does not give the subset that this task reads"
    # A corpus that has several subsets and no other language says nothing of its tasks
    assert registry.in_the_other_languages({"several": type("Several", (corpora.Corpus,), {"subsets": ("a", "b")})()}) == {}

    # The tasks of the table are in French: the task of a corpus that is in another language is refused, whatever its other languages
    class Spanish(corpora.Corpus):
        language = "es"

    for others in ({}, {"fr": ("french",)}):
        with pytest.raises(ValueError) as error:
            registry.in_the_other_languages({"alone": type("Spanish", (Spanish,), {"others": others})()})
        assert str(error.value) == "alone-cls: the tasks of the table are the ones of the benchmark, which is in fr, and the corpus Spanish is in es"


def test_name_of_a_task_says_its_language():
    assert registry.named("e3c-ner_clinical", "en") == "e3c-ner_clinical@en" and registry.named("e3c-ner_clinical", "fr") == "e3c-ner_clinical"
    assert (registry.of_the_benchmark("e3c-ner_clinical@en"), registry.language_of("e3c-ner_clinical@en")) == ("e3c-ner_clinical", "en")
    assert (registry.of_the_benchmark("cas-pos"), registry.language_of("cas-pos")) == ("cas-pos", "fr")
    for task in IN_OTHER_LANGUAGES:
        assert registry.named(registry.of_the_benchmark(task.name), registry.language_of(task.name)) == task.name
        assert registry.language_of(task.name) != "fr" and registry.of_the_benchmark(task.name) in TASKS

    # A name is the one of a task when the corpus of the task has this language
    assert all(registry.is_task(task.name) for task in ALL_TASKS + IN_OTHER_LANGUAGES)
    for name in ("mantragsc-ner_medline@en", "cas-pos@en", "e3c-ner_clinical@fr", "e3c-ner_clinical@", "e3c-ner_clinical@EN", "e3c-ner_clinical@en@it",
                 "nothing", "nothing@en", "@en", ""):
        assert not registry.is_task(name), name
        with pytest.raises(KeyError):
            registry.started_for(name)


def test_name_that_is_not_one_of_a_task_is_told_the_languages_of_the_task():
    """What the commands say after a name that is not the one of a task: the tasks of the benchmark, and the languages of a task that is asked in one that its corpus does not have."""
    tasks = "Its tasks are: " + ", ".join(sorted(TASKS))
    assert registry.its_tasks() == registry.its_tasks(["nothing", "nothing@en", "cas-pos"]) == tasks and tasks.startswith("Its tasks are: cas-cls, cas-ner_neg, ")
    assert registry.its_tasks(["e3c-ner_clinical@de", "nothing", "cas-pos@en", "e3c-ner_clinical@de", "e3c-ner_clinical@fr"]) == (
        tasks + ". A task in another language than French is named with its language, as e3c-ner_clinical@en: e3c-ner_clinical is in fr, eu, en, it, es; cas-pos is in fr")
    assert registry.languages_of("mantragsc-ner_patents") == ["fr", "de", "en"] and registry.languages_of("cas-pos") == ["fr"]
    # The languages alone, for a message that says something else of the names
    assert registry.about_languages(["nothing", "nothing@en", "cas-pos"]) == "" == registry.about_languages([])
    assert registry.about_languages(["mantragsc-ner_medline@en"]) == (
        ". A task in another language than French is named with its language, as e3c-ner_clinical@en: mantragsc-ner_medline is in fr, de, es, nl")
    for task in ALL_TASKS:
        assert [registry.named(task.name, language) for language in registry.languages_of(task.name)][1:] == [name for name in registry.in_other_languages() if registry.of_the_benchmark(name) == task.name]


@pytest.mark.parametrize("task", IN_OTHER_LANGUAGES, ids=lambda task: task.name)
def test_task_in_another_language_is_started_as_the_one_of_the_benchmark(task):
    """The script, the YAML file and the launcher of the task of the benchmark, with the subset of the language."""
    french = Task(registry.of_the_benchmark(task.name))
    started, of_the_benchmark = registry.started_for(task.name), TASKS[french.name]
    assert (started.name, started.config) == (of_the_benchmark.name, of_the_benchmark.config)
    assert started.subset == task.subset == registry.OTHER_LANGUAGES[french.name][registry.language_of(task.name)] != french.subset
    assert registry.script_of(task.name) == registry.script_of(french.name) and registry.config_of(task.name) == registry.config_of(french.name)
    assert registry.recipe_dir(task.name) == registry.recipe_dir(french.name) and task.launcher == french.launcher

    command, of_french = registry.command(task.name, "some/model", ["--seed", "0"]), registry.command(french.name, "some/model", ["--seed", "0"])
    assert command == [task.subset if argument == french.subset else argument for argument in of_french]
    assert command[command.index("--subset") + 1] == task.subset and command.count(task.subset) == 1
    # The table of the tasks is the one of the benchmark: what is started for another language does not change it
    assert TASKS[french.name].subset == french.subset and task.name not in TASKS


def test_task_in_another_language_is_tested_on_its_subset(tmp_path):
    """`--test e3c-ner_clinical@it`: the test set is the one of the Italian subset, and the results of the evaluation are with the runs of this task."""
    from drbenchmark.predict import evaluation

    assert evaluation.corpus_of("e3c-ner_clinical@it") == ("DrBenchmark/E3C", "Italian_clinical") and evaluation.corpus_of("e3c-ner_clinical") == ("DrBenchmark/E3C", "French_clinical")
    for task in IN_OTHER_LANGUAGES:
        assert evaluation.corpus_of(task.name) == (task.config["dataset"], task.subset)
    # The same task in another language is another task to test a model on, and the task of the model is not one
    asked = ["e3c-ner_clinical@en", "e3c-ner_clinical", "e3c-ner_clinical@it", "e3c-ner_clinical@en"]
    assert evaluation.tested(asked, "e3c-ner_clinical") == ["e3c-ner_clinical@en", "e3c-ner_clinical@it"]
    assert evaluation.tested(asked, "e3c-ner_clinical@en") == ["e3c-ner_clinical", "e3c-ner_clinical@it"]
    with pytest.raises(evaluation.NotTested) as refused:
        evaluation.tested(["e3c-ner_clinical@de", "e3c-ner_clinical@it", "cas-pos@en"], "e3c-ner_clinical")
    assert str(refused.value) == "e3c-ner_clinical@de, cas-pos@en: not a task of the benchmark. " + registry.its_tasks(["e3c-ner_clinical@de", "cas-pos@en"])
    assert str(refused.value).endswith("as e3c-ner_clinical@en: e3c-ner_clinical is in fr, eu, en, it, es; cas-pos is in fr")

    of_the_run = {"task": "e3c-ner_clinical", "dataset": "DrBenchmark/E3C", "subset": "French_clinical", "model": "some/model", "seed": 0, "test": ["e3c-ner_clinical@it"]}
    assert evaluation.hyperparameters_of(of_the_run, "e3c-ner_clinical@it") == {
        "task": "e3c-ner_clinical@it", "dataset": "DrBenchmark/E3C", "subset": "Italian_clinical", "model": "some/model", "seed": 0, "test": None,
        "trained_on": "e3c-ner_clinical", "trained_on_subset": "French_clinical"}
    results = tmp_path / "runs" / "e3c-ner_clinical" / "DrBenchmark-e3c-ner_clinical-0123456789abcdef.json"
    path = evaluation.path_of(str(results), of_the_run, "e3c-ner_clinical@it")
    assert os.path.dirname(path) == str(tmp_path / "runs" / "e3c-ner_clinical@it") and os.path.basename(path).startswith("DrBenchmark-e3c-ner_clinical@it-")
    # The model of the English run on the French test set: with the runs of the task of the benchmark
    english = {**of_the_run, "task": "e3c-ner_clinical@en", "subset": "English_clinical"}
    back = evaluation.path_of(str(tmp_path / "runs" / "e3c-ner_clinical@en" / "DrBenchmark-e3c-ner_clinical@en-0123456789abcdef.json"), english, "e3c-ner_clinical")
    assert os.path.dirname(back) == str(tmp_path / "runs" / "e3c-ner_clinical") and evaluation.hyperparameters_of(english, "e3c-ner_clinical")["trained_on"] == "e3c-ner_clinical@en"


def test_scores_of_a_task_do_not_depend_on_its_language():
    """What is said of the scores of a task of the benchmark is said of the same task in another language."""
    for name in TASKS:
        assert scores.of_the_benchmark(f"{name}@en") == name == scores.of_the_benchmark(name) == scores.of_the_benchmark(registry.named(name, "it"))
        for said in (scores.kind_of, scores.kind_for, scores.kept_epoch_of, scores.checkpoint_of, scores.selections_of):
            assert said(f"{name}@en") == said(name), (said.__name__, name)
    for task in IN_OTHER_LANGUAGES:
        assert scores.kind_for(task.name) is scores.kind_for(registry.of_the_benchmark(task.name)) is not None
    # The ones that are said by the name of the task, and not by its kind alone
    assert scores.kind_for("morfitt-cls@en") is scores.MULTI_LABEL_CLASSIFICATION is not scores.kind_of("morfitt-cls@en")
    assert scores.checkpoint_of("e3c-ner_clinical@it") == scores.CHECKPOINTS["e3c-ner_clinical"] and "e3c-ner_clinical@it" not in scores.CHECKPOINTS
    assert scores.kept_epoch_of("medexpqa-mcqa@en") is None is scores.kept_epoch_of("medexpqa-mcqa") and scores.kept_epoch_of("mine-mcqa@en") == "highest hamming_score"
    assert scores.selections_of("cas-cls@en") == scores.selections_of("cas-cls") != scores.selections_of("mine-cls")
