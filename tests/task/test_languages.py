"""Tests of the tasks in other languages than French: a task of a corpus that has several languages is a task in each of them, `e3c-ner_clinical@en`."""

import os
import sys

import pytest

from helpers import ALL_TASKS, IN_OTHER_LANGUAGES, IN_THEIR_LANGUAGE, OF_OTHER_CORPORA, TASKS, Task, use_repository

from drbenchmark import paths
from drbenchmark.corpus import registry as corpora
from drbenchmark.metrics import registry as scores
from drbenchmark.task import registry


def test_names_of_the_tasks_in_other_languages():
    names = registry.in_other_languages()
    assert {name for name in names if name.split("-")[0] in ("e3c", "mantragsc")} == {
        *(f"e3c-ner_{task}@{language}" for task in ("clinical", "temporal") for language in ("eu", "en", "it", "es")),
        *(f"mantragsc-ner_emea@{language}" for language in ("de", "en", "es", "nl")),
        *(f"mantragsc-ner_medline@{language}" for language in ("de", "es", "nl")),
        "mantragsc-ner_patents@de", "mantragsc-ner_patents@en",
    }
    assert len(names) == len(set(names)) and not set(names) & set(TASKS) and [task.name for task in IN_OTHER_LANGUAGES] == names
    # In the order of the tasks of the table, the ones of the benchmark first, and of the languages of a task
    order = list(TASKS) + registry.of_other_corpora()
    assert [order.index(registry.of_the_benchmark(name)) for name in names] == sorted(order.index(registry.of_the_benchmark(name)) for name in names)
    assert names[:4] == [f"{registry.of_the_benchmark(names[0])}@{language}" for language in registry.OTHER_LANGUAGES[registry.of_the_benchmark(names[0])]]
    # The benchmark has its 34 tasks, in French
    assert len(TASKS) == 34 and all(registry.language_of(name) == "fr" and registry.of_the_benchmark(name) == name for name in TASKS)


def test_tasks_of_the_corpora_of_other_languages():
    """The catalogue has corpora in other languages than the benchmark: the table has their tasks by language, named as the ones of the benchmark."""
    by_language = registry.by_language()
    assert list(by_language) == ["fr", *sorted(registry.IN_LANGUAGES)] and by_language["fr"] is TASKS and "fr" not in registry.IN_LANGUAGES
    names = registry.of_other_corpora()
    assert names == [task for language in sorted(registry.IN_LANGUAGES) for task in registry.IN_LANGUAGES[language]] == [task.name for task in OF_OTHER_CORPORA]
    assert "pharmaconer-ner" in names and len(set(names)) == len(names) and not set(names) & set(TASKS)
    for language, tasks in registry.IN_LANGUAGES.items():
        for name, script in tasks.items():
            # The name of such a task says no language: it is in the one of its corpus, which the directory of its module and of its recipe says
            assert registry.is_task(name) and "@" not in name and registry.started_for(name) is script and registry.in_the_table(name) == (language, script)
            assert registry.language_of(name) == language == corpora.CORPORA[name.split("-")[0]].language != "fr", name
            assert registry.of_the_benchmark(name) == name == registry.named(name, language) and registry.languages_of(name)[0] == language
            assert registry.recipe_dir(name) == os.path.join(paths.RECIPES_DIR, language, name.split("-")[0])
            assert registry.script_of(name) == os.path.join(paths.RECIPES_DIR, language, name.split("-")[0], "scripts", script.name) and os.path.isfile(registry.script_of(name))
            assert registry.config_of(name) == os.path.join(paths.RECIPES_DIR, language, name.split("-")[0], "yaml", script.config) and os.path.isfile(registry.config_of(name))
            assert registry.command(name, "some/model")[:5] == [sys.executable, registry.script_of(name), "--config", registry.config_of(name), "--model_name"]
            # In another language of its corpus, it is named with this language, as a task of the benchmark
            assert all(registry.named(name, other) == f"{name}@{other}" and registry.is_task(f"{name}@{other}") for other in registry.OTHER_LANGUAGES.get(name, {}))
            assert not registry.is_task(f"{name}@{language}") and not registry.is_task(f"{name}@fr") or "fr" in registry.OTHER_LANGUAGES.get(name, {})
    # Neither tasks of the benchmark, nor what `--tasks all` starts
    assert registry.in_the_table("cas-pos") == ("fr", TASKS["cas-pos"]) and registry.in_the_table("nothing-ner") is None and registry.in_the_table("e3c-ner_clinical@en") is None
    assert registry.language_of("nothing-ner") == "fr" and registry.language_of("nothing-ner@de") == "de" and registry.named("nothing-ner", "fr") == "nothing-ner"


def test_table_of_the_tasks_refuses_what_is_not_in_its_place(monkeypatch):
    """A task is in the table once, with the tasks of the language of its corpus, and is named without a language."""
    script = registry.Script("ner.py", "ner.yaml")

    class Spanish(corpora.Corpus):
        language = "es"

    def refused(of_the_corpora=None):
        with pytest.raises(ValueError) as error:
            registry.in_the_other_languages(of_the_corpora or {})
        return str(error.value)

    monkeypatch.setattr(registry, "TASKS", {"alone-cls": script})
    monkeypatch.setattr(registry, "IN_LANGUAGES", {"es": {"historias-ner": script}, "de": {"briefe-ner": script}})
    assert registry.in_the_other_languages({"historias": Spanish()}) == {} and list(registry.by_language()) == ["fr", "de", "es"]
    assert registry.of_other_corpora() == ["briefe-ner", "historias-ner"] and registry.language_of("historias-ner") == "es" and registry.language_of("briefe-ner@nl") == "nl"
    # The corpus of a task is in the language that the table has the task for
    assert refused({"alone": Spanish()}) == "alone-cls: the table has it with the tasks of the corpora in fr, and the corpus Spanish is in es"
    assert refused({"briefe": Spanish()}) == "briefe-ner: the table has it with the tasks of the corpora in de, and the corpus Spanish is in es"
    assert refused({"historias": type("Historias", (corpora.Corpus,), {})()}) == "historias-ner: the table has it with the tasks of the corpora in es, and the corpus Historias is in fr"
    # A name is the one of one task
    monkeypatch.setitem(registry.IN_LANGUAGES, "it", {"historias-ner": script})
    assert refused() == "historias-ner is in the table of the tasks twice: with the tasks of the corpora in es, and with the ones in it"
    monkeypatch.setitem(registry.IN_LANGUAGES, "it", {"alone-cls": script})
    assert refused() == "alone-cls is in the table of the tasks twice: with the tasks of the corpora in fr, and with the ones in it"
    # The name of a task in another language of its corpus follows from its corpus: it is not written in the table
    monkeypatch.setitem(registry.IN_LANGUAGES, "it", {"storie-ner@it": script})
    assert refused() == ("storie-ner@it: a task of the table is named without a language, which is the one of its corpus. "
                         "A task in another language of its corpus is not in the table")
    # The tasks of the French corpora are the ones of the benchmark
    monkeypatch.setattr(registry, "IN_LANGUAGES", {"fr": {"more-cls": script}})
    assert refused() == "The tasks of the corpora in fr are the ones of the benchmark, in `TASKS`: the table of the other languages has none"


def test_languages_of_the_tasks_follow_from_the_classes_of_the_corpora(monkeypatch):
    """A task is a task in each other language of its corpus that has the subset which it reads."""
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

    # The tasks of the benchmark are the ones of French corpora: the task of a corpus that is in another language is refused there, whatever its other languages
    class Spanish(corpora.Corpus):
        language = "es"

    for others in ({}, {"fr": ("french",)}):
        with pytest.raises(ValueError) as error:
            registry.in_the_other_languages({"alone": type("Spanish", (Spanish,), {"others": others})()})
        assert str(error.value) == "alone-cls: the table has it with the tasks of the corpora in fr, and the corpus Spanish is in es"


def test_name_of_a_task_says_its_language():
    assert registry.named("e3c-ner_clinical", "en") == "e3c-ner_clinical@en" and registry.named("e3c-ner_clinical", "fr") == "e3c-ner_clinical"
    assert (registry.of_the_benchmark("e3c-ner_clinical@en"), registry.language_of("e3c-ner_clinical@en")) == ("e3c-ner_clinical", "en")
    assert (registry.of_the_benchmark("cas-pos"), registry.language_of("cas-pos")) == ("cas-pos", "fr")
    for task in IN_OTHER_LANGUAGES:
        of_the_table = registry.of_the_benchmark(task.name)
        assert registry.named(of_the_table, registry.language_of(task.name)) == task.name
        # Another language than the one of its corpus, which is French for a task of the benchmark
        assert registry.language_of(task.name) != registry.language_of(of_the_table) and registry.in_the_table(of_the_table) is not None
        assert (registry.language_of(of_the_table) == "fr") == (of_the_table in TASKS)
    assert registry.language_of("multicardioner-ner_drug") == "es" and registry.named("multicardioner-ner_drug", "it") == "multicardioner-ner_drug@it"
    assert registry.named("multicardioner-ner_drug", "es") == "multicardioner-ner_drug" and not registry.is_task("multicardioner-ner_drug@es") and not registry.is_task("multicardioner-ner_disease@it")

    # A name is the one of a task when the corpus of the task has this language
    assert all(registry.is_task(task.name) for task in ALL_TASKS + IN_OTHER_LANGUAGES)
    for name in ("mantragsc-ner_medline@en", "cas-pos@en", "e3c-ner_clinical@fr", "e3c-ner_clinical@", "e3c-ner_clinical@EN", "e3c-ner_clinical@en@it",
                 "nothing", "nothing@en", "@en", ""):
        assert not registry.is_task(name), name
        with pytest.raises(KeyError):
            registry.started_for(name)


def test_name_that_is_not_one_of_a_task_is_told_the_languages_of_the_task():
    """What the commands say after a name that is not the one of a task: the tasks of the benchmark, and the languages of a task that is asked in one that its corpus does not have."""
    others = "; ".join(f"in {language}: {', '.join(sorted(of_the_language))}" for language, of_the_language in sorted(registry.IN_LANGUAGES.items()))
    tasks = "Its tasks are: " + ", ".join(sorted(TASKS)) + ". The tasks of the corpora of other languages are, " + others
    assert registry.its_tasks() == registry.its_tasks(["nothing", "nothing@en", "cas-pos"]) == tasks and tasks.startswith("Its tasks are: cas-cls, cas-ner_neg, ")
    assert "quaero-ner_medline. The tasks of the corpora of other languages are, in " in tasks and "pharmaconer-ner" in tasks.partition("in es: ")[2].split("; ")[0].split(", ")
    assert registry.its_tasks(["e3c-ner_clinical@de", "nothing", "cas-pos@en", "e3c-ner_clinical@de", "e3c-ner_clinical@fr", "pharmaconer-ner@fr"]) == (
        tasks + ". A task in another language than the one of its corpus is named with this language, as e3c-ner_clinical@en: "
        "e3c-ner_clinical is in fr, eu, en, it, es; cas-pos is in fr; pharmaconer-ner is in " + ", ".join(registry.languages_of("pharmaconer-ner")))
    # Without a corpus of another language, the tasks are the ones of the benchmark
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(registry, "IN_LANGUAGES", {})
        assert registry.its_tasks(["nothing"]) == "Its tasks are: " + ", ".join(sorted(TASKS)) and registry.of_other_corpora() == []
    assert registry.languages_of("mantragsc-ner_patents") == ["fr", "de", "en"] and registry.languages_of("cas-pos") == ["fr"]
    # The languages alone, for a message that says something else of the names
    assert registry.about_languages(["nothing", "nothing@en", "cas-pos"]) == "" == registry.about_languages([])
    assert registry.about_languages(["mantragsc-ner_medline@en"]) == (
        ". A task in another language than the one of its corpus is named with this language, as e3c-ner_clinical@en: mantragsc-ner_medline is in fr, de, es, nl")
    for task in ALL_TASKS + OF_OTHER_CORPORA:
        assert [registry.named(task.name, language) for language in registry.languages_of(task.name)][1:] == [name for name in registry.in_other_languages() if registry.of_the_benchmark(name) == task.name]


@pytest.mark.parametrize("task", IN_OTHER_LANGUAGES, ids=lambda task: task.name)
def test_task_in_another_language_is_started_as_the_one_of_the_benchmark(task):
    """The script, the YAML file and the launcher of the task of the table, with the subset of the language: the ones of the recipe that its corpus has in this language, or else its own."""
    of_the_table = Task(registry.of_the_benchmark(task.name))
    started, in_the_table = registry.started_for(task.name), registry.in_the_table(of_the_table.name)[1]
    assert (started.name, started.config) == (in_the_table.name, in_the_table.config)
    assert started.subset == task.subset == registry.OTHER_LANGUAGES[of_the_table.name][registry.language_of(task.name)] != of_the_table.subset
    # The recipe of the corpus is the one of the task of the table
    assert registry.recipe_dir(task.name) == registry.recipe_dir(of_the_table.name) == str(of_the_table.recipe_dir)
    script, config = registry.script_of(task.name), registry.config_of(task.name)
    if task in IN_THEIR_LANGUAGE:
        # The corpus has a recipe in the directory of this language: its files are the ones that are started, with the prompts that are next to them
        assert task.recipe_dir == of_the_table.recipe_dir.parents[1] / task.language / task.recipe != of_the_table.recipe_dir
        assert (script, config) == (str(task.recipe_dir / "scripts" / started.name), str(task.recipe_dir / "yaml" / started.config))
    else:
        assert (script, config) == (registry.script_of(of_the_table.name), registry.config_of(of_the_table.name))
        assert task.recipe_dir == of_the_table.recipe_dir and task.launcher == of_the_table.launcher

    command = registry.command(task.name, "some/model", ["--seed", "0"])
    assert command == [sys.executable, script, "--config", config, "--model_name", "some/model", "--subset", task.subset, "--seed", "0"]
    assert command.count(task.subset) == 1 and registry.command(of_the_table.name, "some/model")[:5] == [sys.executable, registry.script_of(of_the_table.name), "--config", registry.config_of(of_the_table.name), "--model_name"]
    # What is started for another language does not change the table of the tasks
    assert registry.in_the_table(of_the_table.name)[1].subset == in_the_table.subset and registry.in_the_table(task.name) is None and task.name not in TASKS


def test_task_in_another_language_has_the_files_of_the_recipe_of_its_language(tmp_path, monkeypatch):
    """A corpus may have a recipe in the directory of another of its languages: a task in this language has its files, and the ones of the recipe of the corpus for what it does not have."""
    use_repository(monkeypatch, tmp_path)
    recipes = tmp_path / "recipes"

    def written(*names):
        recipes.joinpath(*names).parent.mkdir(parents=True, exist_ok=True)
        recipes.joinpath(*names).write_text("")
        return str(recipes.joinpath(*names))

    script_of, config_of = registry.script_of, registry.config_of
    of_the_corpus = (str(recipes / "fr" / "medexpqa" / "scripts" / "mcqa.py"), str(recipes / "fr" / "medexpqa" / "yaml" / "mcqa.yaml"))
    # No recipe in Italian: the files of the task of the table, where the recipe of the corpus is, whether they are there or not
    assert (script_of("medexpqa-mcqa@it"), config_of("medexpqa-mcqa@it")) == of_the_corpus == (script_of("medexpqa-mcqa"), config_of("medexpqa-mcqa"))
    assert registry.recipe_dir("medexpqa-mcqa@it") == registry.recipe_dir("medexpqa-mcqa") == str(recipes / "fr" / "medexpqa")
    # The recipe in Italian has a YAML file, with its prompts next to it: the script is still the one of the recipe of the corpus
    config = written("it", "medexpqa", "yaml", "mcqa.yaml")
    assert (script_of("medexpqa-mcqa@it"), config_of("medexpqa-mcqa@it")) == (of_the_corpus[0], config)
    script = written("it", "medexpqa", "scripts", "mcqa.py")
    assert registry.command("medexpqa-mcqa@it", "some/model") == [sys.executable, script, "--config", config, "--model_name", "some/model", "--subset", "it"]
    # It is the recipe of this language alone: the task of the table and the same task in another language do not have its files
    assert (script_of("medexpqa-mcqa"), config_of("medexpqa-mcqa")) == of_the_corpus == (script_of("medexpqa-mcqa@es"), config_of("medexpqa-mcqa@es"))
    # What has the name of a file and is not one is not read there
    (recipes / "es" / "medexpqa" / "yaml" / "mcqa.yaml").mkdir(parents=True)
    assert config_of("medexpqa-mcqa@es") == of_the_corpus[1]
    # The recipe of a Spanish corpus is in `recipes/es/`, and the one that it has in Italian in `recipes/it/`
    spanish = str(recipes / "es" / "multicardioner" / "scripts" / "ner.py")
    assert script_of("multicardioner-ner_drug") == spanish == script_of("multicardioner-ner_drug@it") and registry.recipe_dir("multicardioner-ner_drug@it") == str(recipes / "es" / "multicardioner")
    italian = written("it", "multicardioner", "scripts", "ner.py")
    assert script_of("multicardioner-ner_drug@it") == italian and script_of("multicardioner-ner_drug@en") == spanish == script_of("multicardioner-ner_drug")
    # A file of the recipe of a corpus that is still where the recipes were is read there, for the task in another language too
    earlier = written("multicardioner", "yaml", "ner_drug.yaml")
    assert config_of("multicardioner-ner_drug@it") == earlier == config_of("multicardioner-ner_drug")
    # What follows the name of a task is the directory of a language only when it is the code of one
    assert [registry.language_directory(name) for name in ("x-ner@it", "x-ner", "x-ner@", "x-ner@IT", "x-ner@../..", "x-ner@fr/cas", "x-ner@deu")] == ["it", None, None, None, None, None, "deu"]
    assert registry.file_of("medexpqa-mcqa@../../elsewhere", "yaml", "mcqa.yaml") == of_the_corpus[1]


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
