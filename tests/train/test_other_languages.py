"""End-to-end tests of the tasks in other languages than French: a run of `e3c-ner_clinical@en`, and the model of a French run that is tested in other languages.

Tiny models are trained on the synthetic corpora, whose subsets in other languages have other
sentences than the French ones. Their weights are drawn: what a run or an evaluation wrote is
compared with what the model that the run kept predicts on the CPU, where the run is computed too.
"""

import os
import shutil

import pytest

import synthetic
from helpers import RECIPES, REPO, copy_package, python_m, read_json, run_tool

pytestmark = pytest.mark.e2e

N_TEST = synthetic.SPLIT_SIZES["test"]


def expected_of(test):
    """What a test set of labelled words expects, as results have it: the names of the labels of each sentence."""
    names = test.features["ner_tags"].feature.names
    return [[names[tag] for tag in tags] for tags in test["ner_tags"]]


def test_run_of_a_task_in_another_language_reads_the_subset_of_this_language(run_recipe, tiny_bert, synthetic_data):
    """`e3c-ner_clinical@en`: the script and the values of `e3c-ner_clinical`, the English subset of the corpus, and results under its own name."""
    from drbenchmark import predict

    run = run_recipe("e3c-ner_clinical@en", tiny_bert, "--devices", "cpu")
    result, french = run.result, run_recipe("e3c-ner_clinical", tiny_bert, "--devices", "cpu").result
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["task"], hyperparameters["dataset"], hyperparameters["subset"]) == ("e3c-ner_clinical@en", "DrBenchmark/E3C", "English_clinical")
    assert hyperparameters["config"] == french["hyperparameters"]["config"] == "recipes/fr/e3c/yaml/ner.yaml"
    # What differs is its name, its subset and where the two runs of this test write
    its_own = ("task", "subset", "run_dir", "output_dir")
    assert {key: value for key, value in hyperparameters.items() if key not in its_own} == {key: value for key, value in french["hyperparameters"].items() if key not in its_own}
    assert run.run_files[0].name.startswith("DrBenchmark-e3c-ner_clinical@en-") and run.model_dir.name == run.run_files[0].stem
    assert set(result["metrics"]) == set(french["metrics"]) and result["validation"]["metric"] == french["validation"]["metric"]

    # The corpus that the run read is the English one, and its results say its language
    manifest = read_json(synthetic.corpus_dir(synthetic_data, "e3c", "English_clinical") / "corpus.json")
    assert result["sources"]["corpus"] == {
        "corpus": "e3c", "subset": "English_clinical", "language": "en", "source": {"type": "synthetic"}, "fingerprint": manifest["fingerprint"], "saved": manifest["saved"]}
    assert french["sources"]["corpus"]["language"] == "fr" and french["sources"]["corpus"]["fingerprint"] != manifest["fingerprint"]
    test, of_the_french_one = synthetic.test_set(synthetic_data, "e3c", "English_clinical"), synthetic.test_set(synthetic_data, "e3c", "French_clinical")
    assert result["predictions"]["identifiers"] == test["id"] and result["predictions"]["real_labels"] == expected_of(test) != expected_of(of_the_french_one)
    assert french["predictions"]["real_labels"] == expected_of(of_the_french_one)

    # The model that the run kept is read by the name of its task, and predicts what the run wrote
    kept = predict.load(model_dir=str(run.model_dir))
    assert result["predictions"]["system_predictions"] == kept.predict(list(test))
    assert read_json(run.model_dir / "drbenchmark.json")["task"] == "e3c-ner_clinical@en"
    # Its card says the language of what it was trained on
    of_the_card = {path: (path / "README.md").read_text(encoding="utf-8").split("---\n")[1].splitlines() for path in (run.model_dir, run_recipe("e3c-ner_clinical", tiny_bert, "--devices", "cpu").model_dir)}
    assert [header[0] for header in of_the_card.values()] == ["language: en", "language: fr"] and len({tuple(header[1:]) for header in of_the_card.values()}) == 1
    said = "`e3c-ner_clinical@en` is the task `e3c-ner_clinical` of the benchmark in another language of its corpus: `en`."
    assert [said in (path / "README.md").read_text(encoding="utf-8") for path in of_the_card] == [True, False]


# Tasks of the corpora of the other languages, of each kind that they have, and such a task in another language of its corpus, with and without a
# recipe in this language: the task, its language, its YAML file, its dataset, its subset and the directory of its synthetic corpus
OF_OTHER_CORPORA = [
    ("pharmaconer-ner", "es", "recipes/es/pharmaconer/yaml/ner.yaml", "DrBenchmark/PharmaCoNER", None),
    ("multicardioner-ner_drug@en", "en", "recipes/es/multicardioner/yaml/ner_drug.yaml", "DrBenchmark/MultiCardioNER", "drug_en"),
    ("medexpqa-mcqa@it", "it", "recipes/it/medexpqa/yaml/mcqa.yaml", "DrBenchmark/MedExpQA", "it"),
    ("medqait-mcqa", "it", "recipes/it/medqait/yaml/mcqa.yaml", "DrBenchmark/MedQAit", None),
    ("clefehealth2019-cls", "de", "recipes/de/clefehealth2019/yaml/cls.yaml", "DrBenchmark/CLEFeHealth2019", None),
]


@pytest.mark.parametrize("task, language, config, dataset, subset", OF_OTHER_CORPORA, ids=[task for task, *_ in OF_OTHER_CORPORA])
def test_run_of_a_task_of_a_corpus_of_another_language(run_recipe, tiny_bert, synthetic_data, task, language, config, dataset, subset):
    """The task of a corpus of another language is run as a task of the benchmark: from the recipe of its language, on its corpus, with results under its name."""
    from drbenchmark import predict

    run = run_recipe(task, tiny_bert, "--devices", "cpu")
    result = run.result
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["task"], hyperparameters["dataset"], hyperparameters["subset"], hyperparameters["config"]) == (task, dataset, subset, config)
    assert run.run_files[0].name.startswith(f"DrBenchmark-{task}-") and run.model_dir.name == run.run_files[0].stem
    # The corpus that the run read is the one of its language, and its results say this language
    recipe = dataset.split("/")[1].lower()
    manifest = read_json(synthetic.corpus_dir(synthetic_data, recipe, subset) / "corpus.json")
    assert result["sources"]["corpus"] == {"corpus": recipe, "subset": subset, "language": language, "source": {"type": "synthetic"}, "fingerprint": manifest["fingerprint"],
                                           "saved": manifest["saved"]}
    test = synthetic.test_set(synthetic_data, recipe, subset)
    assert result["predictions"]["identifiers"] == test["id"] and len(result["predictions"]["system_predictions"]) == N_TEST and result["metrics"]

    # The model that the run kept is read by the name of its task, with the script of the recipe that the run was started from
    description = read_json(run.model_dir / "drbenchmark.json")
    assert description["task"] == task and description["script"] == config.replace("/yaml/", "/scripts/").rsplit("/", 1)[0] + "/" + run.task.script
    kept = predict.load(model_dir=str(run.model_dir))
    assert len(kept.predict(list(test))) == N_TEST
    if task.split("-")[1].startswith("ner"):
        assert result["predictions"]["real_labels"] == expected_of(test) and result["predictions"]["system_predictions"] == kept.predict(list(test))
    # Its card says the language of what it was trained on, and what a task in another language of its corpus is
    card = (run.model_dir / "README.md").read_text(encoding="utf-8")
    assert card.split("---\n")[1].splitlines()[0] == f"language: {language}"
    of_the_table = task.partition("@")[0]
    said = {"multicardioner-ner_drug@en": "`multicardioner-ner_drug@en` is the task `multicardioner-ner_drug` of a corpus in `es` in another language of its corpus: `en`.",
            "medexpqa-mcqa@it": "`medexpqa-mcqa@it` is the task `medexpqa-mcqa` of the benchmark in another language of its corpus: `it`."}
    assert (said[task] in card) if task in said else (f"is the task `{of_the_table}`" not in card)


def test_model_of_a_french_run_is_tested_in_other_languages(run_recipe, tiny_bert, synthetic_data):
    """`--test e3c-ner_clinical@en e3c-ner_clinical@it`: the model of the French run on the test sets of the same task in English and in Italian."""
    from drbenchmark import predict

    run = run_recipe("e3c-ner_clinical", tiny_bert, "--devices", "cpu", "--test", "e3c-ner_clinical@en", "e3c-ner_clinical@it")
    result, evaluations = run.result, run.evaluations
    assert result["hyperparameters"]["test"] == ["e3c-ner_clinical@en", "e3c-ner_clinical@it"] and sorted(evaluations) == ["e3c-ner_clinical@en", "e3c-ner_clinical@it"]
    assert (result["hyperparameters"]["subset"], result["sources"]["corpus"]["language"]) == ("French_clinical", "fr")
    kept = predict.load(model_dir=str(run.model_dir))
    for task, subset, language in (("e3c-ner_clinical@en", "English_clinical", "en"), ("e3c-ner_clinical@it", "Italian_clinical", "it")):
        evaluated = evaluations[task]
        hyperparameters = evaluated["hyperparameters"]
        assert (hyperparameters["task"], hyperparameters["subset"], hyperparameters["dataset"]) == (task, subset, "DrBenchmark/E3C")
        assert (hyperparameters["trained_on"], hyperparameters["trained_on_subset"]) == ("e3c-ner_clinical", "French_clinical")
        manifest = read_json(synthetic.corpus_dir(synthetic_data, "e3c", subset) / "corpus.json")
        assert evaluated["sources"]["corpus"] == {
            "corpus": "e3c", "subset": subset, "language": language, "source": {"type": "synthetic"}, "fingerprint": manifest["fingerprint"], "saved": manifest["saved"]}
        # The same classes in every language of this corpus
        assert evaluated["evaluation"]["classes"] == synthetic.E3C_TAGS["clinical"]
        assert evaluated["evaluation"]["classes_that_the_model_does_not_have"] == evaluated["evaluation"]["classes_that_the_corpus_does_not_have"] == []
        test = synthetic.test_set(synthetic_data, "e3c", subset)
        assert evaluated["predictions"]["identifiers"] == test["id"] and evaluated["predictions"]["real_labels"] == expected_of(test)
        assert evaluated["predictions"]["system_predictions"] == kept.predict(list(test))
    assert evaluations["e3c-ner_clinical@en"]["predictions"]["real_labels"] != evaluations["e3c-ner_clinical@it"]["predictions"]["real_labels"] != result["predictions"]["real_labels"]
    files = sorted(path.name.rsplit("-", 1)[0] for path in (run.directory / "runs").glob("*.json"))
    assert files == ["DrBenchmark-e3c-ner_clinical", "DrBenchmark-e3c-ner_clinical@en", "DrBenchmark-e3c-ner_clinical@it"]
    shown = [line for line in run.log.splitlines() if line.startswith("Test set")]
    assert shown == [f"Test set: {N_TEST} examples", f"Test set of e3c-ner_clinical@en: {N_TEST} examples, with the model of e3c-ner_clinical",
                     f"Test set of e3c-ner_clinical@it: {N_TEST} examples, with the model of e3c-ner_clinical"]


def test_classes_of_another_language_are_matched_by_their_names(run_recipe, tiny_bert, synthetic_data):
    """The abstracts of MantraGSC do not have the same classes in every language: a class is the one of its name, and the ones that are not shared are said."""
    run = run_recipe("mantragsc-ner_medline", tiny_bert, "--devices", "cpu", "--test", "mantragsc-ner_medline@de")
    evaluated = run.evaluations["mantragsc-ner_medline@de"]
    assert evaluated["hyperparameters"]["subset"] == "de_medline" and evaluated["sources"]["corpus"]["language"] == "de"
    said = evaluated["evaluation"]
    assert said["classes_that_the_model_does_not_have"] == ["B-GEOG"] and said["classes_that_the_corpus_does_not_have"] == ["I-ANAT"]
    # The class that the corpus does not have is scored when the model predicted it, whatever its weights are
    assert set(said["classes"]) - {"I-ANAT"} == set(synthetic.UMLS_TAGS_ELSEWHERE) and said["classes"][-1] == "B-GEOG"
    test = synthetic.test_set(synthetic_data, "mantragsc", "de_medline")
    assert evaluated["predictions"]["real_labels"] == expected_of(test) and any("B-GEOG" in labels for labels in evaluated["predictions"]["real_labels"])
    assert not any("B-GEOG" in labels for labels in evaluated["predictions"]["system_predictions"])


def test_decoder_is_asked_the_examples_of_the_subset_of_the_language(run_recipe, tiny_decoder, synthetic_data):
    """A decoder on a task in another language: the prompt of the task of the benchmark, for the examples of the subset of the language. What it trained says its language."""
    from drbenchmark.model.decoders import prompts
    from helpers import Task

    run = run_recipe("e3c-ner_clinical@en", tiny_decoder, "--architecture", "decoder", "--method", "lora", "--devices", "cpu")
    result = run.result
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["task"], hyperparameters["subset"], hyperparameters["method"]) == ("e3c-ner_clinical@en", "English_clinical", "lora")
    assert result["sources"]["corpus"]["language"] == "en" and run.run_files[0].name.startswith("DrBenchmark-e3c-ner_clinical@en-")
    test = synthetic.test_set(synthetic_data, "e3c", "English_clinical")
    assert result["predictions"]["identifiers"] == test["id"] and result["predictions"]["real_labels"] == expected_of(test)
    # The prompt is the one of the task of the benchmark: the two tasks have one file of prompts
    prompt = prompts.find(Task("e3c-ner_clinical").config_path)
    assert (hyperparameters["prompt"], hyperparameters["prompt_digest"]) == ("default", prompt.digest) and result["prompt"]["file"] == "recipes/fr/e3c/prompts/ner.yaml"

    kept = run.directory / "models" / run.run_files[0].stem
    card = (kept / "README.md").read_text(encoding="utf-8")
    assert card.split("---\n")[1].splitlines()[0] == "language: en" and read_json(kept / "drbenchmark.json")["task"] == "e3c-ner_clinical@en"
    assert "with the seed 0. `e3c-ner_clinical@en` is the task `e3c-ner_clinical` of the benchmark in another language of its corpus: `en`.\n" in card


# ---------------------------------------------------------------------------------------------
# The commands, in a repository
# ---------------------------------------------------------------------------------------------

def train(repository, model, *arguments):
    """The command that trains, on the CPU."""
    return python_m("drbenchmark.train.cli", "--models", model, "--epochs", "1", "--offline", "true", "--devices", "cpu", *arguments, repository=repository)


def predict_command(repository, *arguments):
    return python_m("drbenchmark.predict.cli", *arguments, repository=repository, timeout=300)


def results_in(repository, task):
    """The results that the directory of a task has: {task of the training: (path, results)}."""
    files = {path: read_json(path) for path in sorted((repository / "runs" / task).glob("*.json"))}
    return {results["hyperparameters"].get("trained_on") or task: (path, results) for path, results in files.items()}


@pytest.fixture(scope="module")
def repository(tmp_path_factory, synthetic_data, tiny_bert):
    """A small copy of the repository, where a task of E3C was run in French and in English, and each model tested in the other languages that were asked."""
    repository = tmp_path_factory.mktemp("languages") / "repository"
    for name in ("scripts", "yaml"):
        shutil.copytree(RECIPES / "e3c" / name, repository / "recipes" / "fr" / "e3c" / name, ignore=shutil.ignore_patterns("__pycache__"))
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    os.symlink(synthetic_data, repository / "corpora")
    completed = train(repository, tiny_bert, "--tasks", "e3c-ner_clinical", "e3c-ner_clinical@en", "--test", "e3c-ner_clinical@it", "e3c-ner_clinical@en")
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
    assert "INFO::2 run(s): 2 computed, 0 already computed, 0 failed" in completed.stderr
    return repository


def test_command_runs_a_task_in_each_language_that_is_asked(repository, tiny_bert):
    """`--tasks e3c-ner_clinical e3c-ner_clinical@en --test e3c-ner_clinical@it e3c-ner_clinical@en`: a run for each language, and each model on the test sets of the other ones."""
    assert sorted(path.name for path in (repository / "runs").iterdir()) == ["e3c-ner_clinical", "e3c-ner_clinical@en", "e3c-ner_clinical@it"]
    assert sorted(path.name for path in (repository / "models" / "fine_tuned").iterdir()) == ["e3c-ner_clinical", "e3c-ner_clinical@en"]
    french, english, italian = (results_in(repository, task) for task in ("e3c-ner_clinical", "e3c-ner_clinical@en", "e3c-ner_clinical@it"))
    # The French run, the English run with the French model on its test set, and both models on the Italian test set
    assert sorted(french) == ["e3c-ner_clinical"] and sorted(english) == ["e3c-ner_clinical", "e3c-ner_clinical@en"] and sorted(italian) == ["e3c-ner_clinical", "e3c-ner_clinical@en"]
    assert [results["hyperparameters"]["subset"] for _, results in english.values()] == ["English_clinical"] * 2
    assert [results["hyperparameters"]["subset"] for _, results in italian.values()] == ["Italian_clinical"] * 2
    assert [results["sources"]["corpus"]["language"] for results in (french["e3c-ner_clinical"][1], english["e3c-ner_clinical@en"][1], italian["e3c-ner_clinical"][1])] == ["fr", "en", "it"]
    # Its own task is not one that a model is tested on
    assert french["e3c-ner_clinical"][1]["hyperparameters"]["test"] == ["e3c-ner_clinical@it", "e3c-ner_clinical@en"]
    assert english["e3c-ner_clinical@en"][1]["hyperparameters"]["test"] == ["e3c-ner_clinical@it"]
    assert english["e3c-ner_clinical"][1]["evaluation"]["run"] == f"../e3c-ner_clinical/{french['e3c-ner_clinical'][0].name}"
    assert italian["e3c-ner_clinical@en"][1]["evaluation"]["run"] == f"../e3c-ner_clinical@en/{english['e3c-ner_clinical@en'][0].name}"

    # Again: nothing is computed
    completed = train(repository, tiny_bert, "--tasks", "e3c-ner_clinical", "e3c-ner_clinical@en", "--test", "e3c-ner_clinical@it", "e3c-ner_clinical@en")
    assert completed.returncode == 0 and "INFO::2 run(s): 0 computed, 2 already computed, 0 failed" in completed.stderr, completed.stderr[-2000:]
    # A language that the corpus of the task does not have is not the name of a task
    completed = train(repository, tiny_bert, "--tasks", "e3c-ner_clinical@de")
    assert completed.returncode == 2 and "invalid choice: 'e3c-ner_clinical@de'" in completed.stderr
    completed = train(repository, tiny_bert, "--tasks", "e3c-ner_clinical", "--test", "e3c-ner_clinical@de")
    assert completed.returncode == 1 and completed.stderr.strip().splitlines()[-1].startswith("--test: e3c-ner_clinical@de: not a task of the benchmark."), completed.stderr[-2000:]
    assert completed.stderr.strip().endswith("e3c-ner_clinical is in fr, eu, en, it, es")


def test_command_that_predicts_reads_the_models_of_a_task_in_another_language(repository, tiny_bert, synthetic_data):
    """The model of the English run labels a sentence, and the French one is tested later in a language that its run did not test it in."""
    completed = predict_command(repository, "--list", "--task", "e3c-ner_clinical@en")
    assert completed.returncode == 0, completed.stderr[-2000:]
    rows = [line.split() for line in completed.stdout.splitlines() if line.startswith("e3c-ner_clinical@en")]
    assert len(rows) == 2 and sum(" ".join(row[-7:]) == "the one of a run of e3c-ner_clinical" for row in rows) == 1, completed.stdout
    completed = predict_command(repository, "--task", "e3c-ner_clinical@en", "--model", tiny_bert, "le patient présente une douleur")
    assert completed.returncode == 0 and len(completed.stdout.split()) >= 5, completed.stdout + completed.stderr[-2000:]

    # `--evaluate` with the name of the task in another language
    assert not (repository / "runs" / "e3c-ner_clinical@es").exists()
    completed = predict_command(repository, "--task", "e3c-ner_clinical", "--model", tiny_bert, "--evaluate", "e3c-ner_clinical@es")
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert f"Test set of e3c-ner_clinical@es: {N_TEST} examples, with the model of e3c-ner_clinical" in completed.stdout.splitlines()
    try:
        (path, evaluated), = results_in(repository, "e3c-ner_clinical@es").values()
        assert (evaluated["hyperparameters"]["subset"], evaluated["hyperparameters"]["trained_on"], evaluated["sources"]["corpus"]["language"]) == ("Spanish_clinical", "e3c-ner_clinical", "es")
        assert evaluated["predictions"]["real_labels"] == expected_of(synthetic.test_set(synthetic_data, "e3c", "Spanish_clinical"))
        assert f"Results: runs/e3c-ner_clinical@es/{path.name}" in completed.stdout.splitlines()
    finally:
        # The repository is the one of the other tests of this file: it is left as they expect it
        shutil.rmtree(repository / "runs" / "e3c-ner_clinical@es", ignore_errors=True)


def test_tools_have_a_row_for_a_task_in_each_language(repository, tiny_bert, tmp_path):
    """The scores of a task in another language are the ones of a task of its own, next to the ones of the task of the benchmark."""
    completed = run_tool("collect-and-average-scores", repository, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    results = read_json(repository / "reports" / "results.json")
    model = min(results, key=len)
    assert sorted(results) == [model, f"{model} [trained on e3c-ner_clinical@en]", f"{model} [trained on e3c-ner_clinical]"]
    assert sorted(results[model]) == ["e3c|ner_clinical@en|1.0", "e3c|ner_clinical|1.0"]
    assert sorted(results[f"{model} [trained on e3c-ner_clinical]"]) == ["e3c|ner_clinical@en|1.0", "e3c|ner_clinical@it|1.0"]
    assert sorted(results[f"{model} [trained on e3c-ner_clinical@en]"]) == ["e3c|ner_clinical@it|1.0"]
    # The LaTeX table has a row for the task in each language, after the one of the benchmark. The table of the benchmark is built too: it has its tasks alone
    completed = run_tool("build-latex-table-of-scores", repository, "--models", *sorted(results), cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert [line.split(" & ")[1] for line in completed.stdout.splitlines() if "NER Clinical" in line] == ["NER Clinical", "NER Clinical (en)", "NER Clinical (it)"]
    completed = run_tool("build-excel-table-of-scores", repository, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    # The intervals of a task in another language are asked by its name
    completed = run_tool("estimate-confidence-intervals", repository, "--task", "e3c-ner_clinical@en", cwd=tmp_path)
    assert completed.returncode == 0 and "[trained on e3c-ner_clinical]" in completed.stdout, completed.stdout + completed.stderr[-2000:]
