"""End-to-end tests: the model of a run is tested on the test set of another task, by the run (`--test`) or later (`--evaluate` of the command that predicts).

Tiny models are trained on the synthetic corpora. Their weights are drawn, and the GPU of a Mac does
not compute the same numbers twice: what an evaluation wrote is compared with what the model that
its run kept predicts on the CPU, where the run is computed too, and never with another training.
"""

import hashlib
import os
import shutil

import pytest

import synthetic
from helpers import RECIPES, REPO, close, copy_package, python_m, read_json, run_command, run_tool

pytestmark = pytest.mark.e2e

N_TEST = synthetic.SPLIT_SIZES["test"]


def test_model_of_a_run_is_tested_on_the_test_set_of_other_tasks(run_recipe, tiny_bert, synthetic_data):
    """`--test`: the run is the one of its task, under its name, and each evaluation of its model has results of its own, which say what the model was trained on."""
    from datasets import load_from_disk

    from drbenchmark import predict

    # Three epochs: the model that is evaluated is the one that the run keeps, the best one of its training, and not the one of its last epoch
    run = run_recipe("quaero-ner_emea", tiny_bert, "--devices", "cpu", "--epochs", "3", "--test", "quaero-ner_medline", "mantragsc-ner_emea", "quaero-ner_emea")
    alone = run_recipe("quaero-ner_emea", tiny_bert, "--devices", "cpu", "--epochs", "3")
    result, name = run.result, run.run_files[0].name
    assert name == alone.run_files[0].name and set(result["metrics"]) == set(alone.result["metrics"])
    kept = predict.load(model_dir=str(run.model_dir))
    # Its own task is not one that it is tested on: its test set is the one of the run
    assert result["hyperparameters"]["test"] == ["quaero-ner_medline", "mantragsc-ner_emea"] and alone.result["hyperparameters"]["test"] is None
    assert "trained_on" not in result["hyperparameters"] and "evaluation" not in result

    evaluations = run.evaluations
    assert sorted(evaluations) == ["mantragsc-ner_emea", "quaero-ner_medline"] and alone.evaluations == {}
    for task, evaluated in evaluations.items():
        hyperparameters = evaluated["hyperparameters"]
        assert (hyperparameters["task"], hyperparameters["trained_on"]) == (task, "quaero-ner_emea") and evaluated["model_name"] is None
        assert hyperparameters["dataset"] == ("DrBenchmark/QUAERO" if task.startswith("quaero") else "DrBenchmark/MANTRAGSC")
        assert hyperparameters["subset"] == ("medline" if task.startswith("quaero") else "fr_emea")
        # Everything else is what the run has: its model, its seed and what it was trained with
        of_the_task = ("task", "dataset", "subset", "trained_on", "trained_on_subset", "test")
        assert hyperparameters["test"] is None
        assert {key: value for key, value in hyperparameters.items() if key not in of_the_task} == {key: value for key, value in result["hyperparameters"].items() if key not in of_the_task}
        # The evaluation is the one of the results that the run wrote after it
        assert evaluated["evaluation"] == {
            "trained_on": "quaero-ner_emea", "run": name, "results_sha256": hashlib.sha256(run.run_files[0].read_bytes()).hexdigest(), "classes": synthetic.UMLS_TAGS,
            "classes_that_the_model_does_not_have": [], "classes_that_the_corpus_does_not_have": []}
        assert hyperparameters["trained_on_subset"] == "emea"
        assert evaluated["validation"] == result["validation"] and evaluated["sources"]["model"] == result["sources"]["model"]
        # The corpus is the one that is tested: what its manifest says of it
        manifest = read_json(synthetic.corpus_dir(synthetic_data, task.split("-")[0], hyperparameters["subset"]) / "corpus.json")
        assert evaluated["sources"]["corpus"] == {key: manifest.get(key) for key in ("corpus", "subset", "language", "source", "fingerprint", "saved")} != result["sources"]["corpus"]
        assert evaluated["sources"]["corpus"]["language"] == "fr"
        assert evaluated["environment"] == result["environment"] and evaluated["hardware"] == result["hardware"]
        # What was expected is what the corpus has, and what was predicted is what the model that the run kept predicts for its examples
        test = load_from_disk(str(synthetic.corpus_dir(synthetic_data, task.split("-")[0], hyperparameters["subset"]) / "dataset"))["test"]
        names = test.features["ner_tags"].feature.names
        assert evaluated["predictions"]["identifiers"] == test["id"] and len(evaluated["predictions"]["real_labels"]) == N_TEST
        assert evaluated["predictions"]["real_labels"] == [[names[tag] for tag in tags] for tags in test["ner_tags"]]
        assert evaluated["predictions"]["system_predictions"] == kept.predict(list(test))
        assert all(len(predicted) == len(expected) for predicted, expected in zip(evaluated["predictions"]["system_predictions"], evaluated["predictions"]["real_labels"]))
        assert isinstance(evaluated["metrics"]["overall_f1"], float) and 0 <= evaluated["metrics"]["overall_accuracy"] <= 1
    # The files of the evaluations are named as the ones of runs, with the task that is tested
    files = sorted(path.name for path in (run.directory / "runs").glob("*.json"))
    assert len(files) == 3 and [file.rsplit("-", 1)[0] for file in files] == ["DrBenchmark-mantragsc-ner_emea", "DrBenchmark-quaero-ner_emea", "DrBenchmark-quaero-ner_medline"]

    # What the run shows: its own test set, then the ones of the other tasks, in the order they are asked
    printed = run.log.splitlines()
    shown = [line for line in printed if line.startswith("Test set")]
    assert shown == [f"Test set: {N_TEST} examples", f"Test set of quaero-ner_medline: {N_TEST} examples, with the model of quaero-ner_emea",
                     f"Test set of mantragsc-ner_emea: {N_TEST} examples, with the model of quaero-ner_emea"]
    assert len([line for line in printed if line.startswith("Results: ")]) == 3 and "that the model does not have" not in run.log
    # Among its parameters, the tasks as they are typed, and where they come from
    assert [line.split() for line in printed if line.strip().startswith("test ")] == [["test", "quaero-ner_medline", "mantragsc-ner_emea", "command", "line"]]
    assert "test" in next(line for line in alone.log.splitlines() if line.strip().startswith("without a value: "))


def test_classes_of_another_corpus_that_a_model_does_not_have_are_said(run_recipe, tiny_bert):
    """The corpus of ESSAI has a class of words that the one of CAS does not have: a model of CAS never predicts it, the evaluation says it and counts it."""
    run = run_recipe("cas-ner_neg", tiny_bert, "--test", "essai-ner_neg")
    evaluated = run.evaluations["essai-ner_neg"]
    assert evaluated["evaluation"]["classes_that_the_model_does_not_have"] == ["B_cue_neg"] and evaluated["evaluation"]["classes_that_the_corpus_does_not_have"] == []
    assert "Classes of essai-ner_neg that the model does not have, and never predicts: B_cue_neg" in run.log.splitlines()
    expected = [word for sentence in evaluated["predictions"]["real_labels"] for word in sentence]
    predicted = [word for sentence in evaluated["predictions"]["system_predictions"] for word in sentence]
    assert "B_cue_neg" in expected and "B_cue_neg" not in predicted and len(expected) == len(predicted)
    # The other way: a model of ESSAI may predict a class that the corpus of CAS does not have
    other = run_recipe("essai-ner_neg", tiny_bert, "--test", "cas-ner_neg")
    back = other.evaluations["cas-ner_neg"]
    assert back["evaluation"]["classes_that_the_model_does_not_have"] == [] and back["evaluation"]["classes_that_the_corpus_does_not_have"] == ["B_cue_neg"]
    assert "Classes of the model that cas-ner_neg does not have, and that are never right: B_cue_neg" in other.log.splitlines()
    # The classes of the scores: the ones of the model that the corpus has, in the order of the model, then the ones that the model does
    # not have. The class that the corpus of CAS does not have is among them when the model predicted it, which the weights that the tiny
    # model drew decide: nothing is expected of them
    predicted = {word for sentence in back["predictions"]["system_predictions"] for word in sentence}
    assert back["evaluation"]["classes"] == [label for label in ["O", "B_cue_neg", "B_scope_neg", "I_scope_neg"] if label != "B_cue_neg" or label in predicted]
    assert evaluated["evaluation"]["classes"] == ["O", "B_scope_neg", "I_scope_neg", "B_cue_neg"]


def test_task_whose_corpus_has_no_class_of_the_model_is_left(run_recipe, tiny_bert):
    """One list of tasks serves the runs of several tasks of one kind: a run tests its model on the ones whose corpus has classes of its own, and says the ones that it leaves."""
    run = run_recipe("cas-pos", tiny_bert, "--test", "quaero-ner_emea", "essai-pos", "e3c-ner_clinical")
    assert list(run.evaluations) == ["essai-pos"] and run.result["hyperparameters"]["test"] == ["essai-pos"]
    left = [line for line in run.log.splitlines() if " is not tested with a model of cas-pos: the classes of its corpus " in line]
    assert [line.split()[0] for line in left] == ["quaero-ner_emea", "e3c-ner_clinical"] and all(line.endswith(" have no name in common.") for line in left)
    # They are said before the model is trained
    assert run.log.index(left[0]) < run.log.index("Training: ")
    # A run that can test its model on none of them is the run of its task, and says so
    for task, tested in (("e3c-ner_clinical", "e3c-ner_temporal"), ("morfitt-cls", "deft2021-cls")):
        run = run_recipe(task, tiny_bert, "--test", tested)
        assert run.returncode == 0 and run.evaluations == {} and run.result["hyperparameters"]["test"] is None, run.log[-2000:]
        assert f"{tested} is not tested with a model of {task}: the classes of its corpus " in run.log and len(run.run_files) == 1


def test_run_that_is_computed_again_evaluates_its_new_model(run_recipe, tiny_bert, synthetic_data):
    """The results of a run are removed, and the run is computed again: what was evaluated with its model of before is evaluated again, and is the evaluation of the new results."""
    run = run_recipe("cas-cls", tiny_bert, "--devices", "cpu", "--test", "essai-cls")
    [of_the_run] = run.run_files
    [evaluated] = [path for path in (run.directory / "runs").glob("*.json") if path != of_the_run]
    before = read_json(evaluated)
    assert before["evaluation"]["results_sha256"] == hashlib.sha256(of_the_run.read_bytes()).hexdigest()
    # What the evaluation of before wrote is marked, and the results of the run are removed
    evaluated.write_text(evaluated.read_text().replace('"model_name": null', '"model_name": null, "of_before": true'))
    of_the_run.unlink()
    arguments = ["--data_dir", f"{synthetic_data}/", "--output_dir", f"{run.directory / 'models'}/", "--run_dir", f"{run.directory / 'runs'}/", "--offline", "True", "--seed", "0",
                 "--epochs", "1", "--devices", "cpu", "--test", "essai-cls"]
    again = run_command(run.task.command(tiny_bert) + arguments, cwd=run.directory)
    assert again.returncode == 0 and "This configuration was already computed" not in again.stdout, again.stdout[-2000:] + again.stderr[-2000:]
    after = read_json(evaluated)
    assert "of_before" not in after and after["evaluation"]["results_sha256"] == hashlib.sha256(of_the_run.read_bytes()).hexdigest() != before["evaluation"]["results_sha256"]
    # The run shows its own test set, then the one of the other task: its results are written after the ones of the evaluation, which they do not change
    shown = [line for line in again.stdout.splitlines() if line.startswith(("Test set", "Results: "))]
    assert [line.split(":")[0] for line in shown] == ["Test set", "Results", "Test set of essai-cls", "Results"]
    assert evaluated.stat().st_mtime_ns <= of_the_run.stat().st_mtime_ns


@pytest.mark.parametrize("task, tested, score", [
    ("cas-cls", "essai-cls", "weighted_f1"), ("clister-regr", "deft2020-regr", "edrm"), ("frenchmedmcqa-mcqa", "mediqal-mcqa_mcqm", "hamming_score"), ("cas-pos", "essai-pos", "overall_f1"),
    # Questions that have one right answer: their accuracy
    ("mediqal-mcqa_mcqu", "medexpqa-mcqa", "accuracy"),
])
def test_each_kind_of_task_is_tested_on_another_corpus(task, tested, score, run_recipe, tiny_bert):
    """One class, a similarity score, the answers of a question and the labels of words: the examples of the other corpus are read by the script of its own task."""
    run = run_recipe(task, tiny_bert, "--test", tested)
    evaluated = run.evaluations[tested]
    assert evaluated["hyperparameters"]["trained_on"] == task and len(evaluated["predictions"]["system_predictions"]) == N_TEST
    assert isinstance(registry_of_scores().every_score_of(tested, evaluated["metrics"])[score], float)
    # The scores are the ones that the tools compute again from what the results have
    from drbenchmark.metrics import stored

    written = evaluated["predictions"]
    assert close(stored.every_score(tested, written["identifiers"], written["real_labels"], written["system_predictions"])[score],
                 registry_of_scores().every_score_of(tested, evaluated["metrics"])[score])
    if task == "cas-cls":
        # A class by its name, and not by its number in the corpus of the model
        assert set(evaluated["predictions"]["real_labels"]) <= set(synthetic.NEGATION_CLASSES) and set(evaluated["predictions"]["system_predictions"]) <= set(synthetic.NEGATION_CLASSES)


def registry_of_scores():
    from drbenchmark.metrics import registry

    return registry


def test_task_that_a_model_cannot_be_tested_on_stops_its_run_before_it_trains(run_recipe, tiny_bert, tiny_decoder, synthetic_data, tmp_path):
    """Another kind of task, a name that is not one of a task, a corpus that is not saved: the run stops with what is wrong, and nothing is trained."""
    # Corpora that have the one of CAS, and not the one of ESSAI
    os.symlink(synthetic_data / "cas", tmp_path / "cas")
    for arguments, said in (
            (("cas-pos", tiny_bert, "--test", "cas-cls", "essai-pos"), "`test`: cas-cls is not a task of the kind of cas-pos. The model of a run is evaluated on the test set of a task of its kind."),
            (("cas-pos", tiny_bert, "--test", "essai-pos", "nothing"), "`test`: nothing: not a task of the benchmark. Its tasks are: cas-cls, "),
            (("cas-cls", tiny_bert, "--test", "morfitt-cls", "deft2021-cls"), "`test`: morfitt-cls, deft2021-cls are not tasks of the kind of cas-cls."),
            (("cas-pos", tiny_bert, "--test", "essai-pos", "--data_dir", f"{tmp_path}/"), "python -m drbenchmark.corpus.cli download ESSAI"),
    ):
        run = run_recipe(*arguments)
        assert run.returncode == 1 and said in run.log.strip().splitlines()[-1] and "Traceback" not in run.log, run.log[-2000:]
        assert run.run_files == [] and "Training: " not in run.log
    # A decoder that is only asked has nothing of its own to test: see tests/train/test_decoders.py for the ones that show examples, or that are trained
    run = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, "--architecture", "decoder", "--test", "mediqal-mcqa_mcqm")
    assert run.returncode == 1 and run.run_files == []
    assert run.log.strip().splitlines()[-1] == "`--test mediqal-mcqa_mcqm`: a `zero_shot` run shows no example to its model and trains nothing. It has nothing of its own to test on another task: a run of this task asks the same model. A decoder is tested on another task after the examples that its run shows, `one_shot` and `few_shot`, or once it is trained."


def test_try_is_tested_on_as_many_examples(run_recipe, tiny_bert):
    """A run that is given a number of examples of its test set is a try: its model is evaluated on as many examples of the other test sets."""
    run = run_recipe("cas-pos", tiny_bert, "--test", "essai-pos", "--max_test_samples", "2")
    assert len(run.result["predictions"]["real_labels"]) == 2 and len(run.evaluations["essai-pos"]["predictions"]["real_labels"]) == 2
    assert run.evaluations["essai-pos"]["hyperparameters"]["max_test_samples"] == 2 and "Test set of essai-pos: 2 examples, with the model of cas-pos" in run.log.splitlines()


def test_model_that_is_not_kept_is_tested_by_its_run(run_recipe, tiny_bert, synthetic_data):
    """`--keep_model false`: the model is evaluated on the other test sets before it is removed. Once the run is computed, it cannot be evaluated on another one."""
    run = run_recipe("cas-pos", tiny_bert, "--test", "essai-pos", "--keep_model", "false")
    assert run.result["model_name"] is None and list(run.evaluations) == ["essai-pos"] and not list((run.directory / "models").iterdir())
    assert len(run.evaluations["essai-pos"]["predictions"]["system_predictions"]) == N_TEST and run.evaluations["essai-pos"]["model_name"] is None
    # The run that keeps its model is the same run, and so is the evaluation of its model
    kept = run_recipe("cas-pos", tiny_bert, "--test", "essai-pos")
    assert run.run_files[0].name == kept.run_files[0].name and run.evaluations["essai-pos"]["hyperparameters"]["keep_model"] is False
    assert sorted(path.name for path in (run.directory / "runs").glob("*.json")) == sorted(path.name for path in (kept.directory / "runs").glob("*.json"))
    # The run again, with the test set of one more task: what is computed is shown, and what cannot be is said
    arguments = ["--data_dir", f"{synthetic_data}/", "--output_dir", f"{run.directory / 'models'}/", "--run_dir", f"{run.directory / 'runs'}/", "--offline", "True", "--seed", "0",
                 "--epochs", "1", "--keep_model", "false", "--test", "essai-pos"]
    again = run_command(run.task.command(tiny_bert) + arguments, cwd=run.directory)
    assert again.returncode == 0 and "This configuration was already computed" in again.stdout and "Test set of essai-pos: " in again.stdout, again.stdout + again.stderr
    # A task that is not one for this model, as a list that several runs are given has: the run leaves it without its model, each time it is started
    left = "quaero-ner_emea is not tested with a model of cas-pos: the classes of its corpus ("
    for _ in range(2):
        again = run_command(run.task.command(tiny_bert) + arguments + ["quaero-ner_emea"], cwd=run.directory)
        assert again.returncode == 0 and "Traceback" not in again.stderr, again.stdout + again.stderr
        assert [line.startswith(left) for line in again.stdout.splitlines()].count(True) == 1 and "Test set of essai-pos: " in again.stdout
    assert sorted(run.evaluations) == ["essai-pos"]
    # An evaluation that is missing cannot be computed: the run says which one, after the task that it leaves
    [written] = [path for path in (run.directory / "runs").glob("*.json") if path != run.run_files[0]]
    written.unlink()
    again = run_command(run.task.command(tiny_bert) + arguments[:-1] + ["quaero-ner_emea", "essai-pos"], cwd=run.directory)
    assert again.returncode == 1 and "Traceback" not in again.stderr and not written.exists()
    assert any(line.startswith(left) for line in again.stdout.splitlines())
    assert again.stderr.strip().splitlines()[-1].startswith(
        "The run did not keep its model (`--keep_model false`), which cannot be evaluated on essai-pos. The run is computed again, and tested, once its results are removed: ")


def test_model_that_a_run_kept_is_enough_to_test_it(run_recipe, tiny_bert, synthetic_data, tmp_path):
    """A computed run is tested from the directory of the model that it kept, which names its classes: its corpus does not have to be there any more."""
    run = run_recipe("cas-pos", tiny_bert, "--test", "essai-pos")
    [written] = [path for path in (run.directory / "runs").glob("*.json") if path != run.run_files[0]]
    before = read_json(written)
    written.unlink()
    # Corpora that have the ones of the tasks that are tested, and not the one of CAS
    for corpus in ("essai", "quaero"):
        os.symlink(synthetic_data / corpus, tmp_path / corpus)
    arguments = ["--data_dir", f"{tmp_path}/", "--output_dir", f"{run.directory / 'models'}/", "--run_dir", f"{run.directory / 'runs'}/", "--offline", "True", "--seed", "0",
                 "--epochs", "1", "--test", "quaero-ner_emea", "essai-pos"]
    again = run_command(run.task.command(tiny_bert) + arguments, cwd=run.directory)
    assert again.returncode == 0 and "This configuration was already computed" in again.stdout and "Traceback" not in again.stderr, again.stdout + again.stderr
    assert "quaero-ner_emea is not tested with a model of cas-pos: the classes of its corpus (" in again.stdout
    after = read_json(written)
    assert after["predictions"] == before["predictions"] and close(after["metrics"], before["metrics"]) and after["evaluation"] == before["evaluation"]


# ---------------------------------------------------------------------------------------------
# The commands, in a repository
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def repository(tmp_path_factory, synthetic_data, tiny_bert):
    """A small copy of the repository, where the runs of two tasks of CAS were computed and tested on the ones of ESSAI: its path, and what the command printed."""
    repository = tmp_path_factory.mktemp("tested") / "repository"
    for recipe in ("cas", "essai", "quaero"):
        for name in ("scripts", "yaml"):
            shutil.copytree(RECIPES / recipe / name, repository / "recipes" / "fr" / recipe / name, ignore=shutil.ignore_patterns("__pycache__"))
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    os.symlink(synthetic_data, repository / "corpora")
    completed = train(repository, tiny_bert, "--tasks", "cas-pos", "cas-cls", "--nb-run", "2", "--test", "essai-pos", "essai-cls")
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
    assert "INFO::4 run(s): 4 computed, 0 already computed, 0 failed" in completed.stderr
    return repository


def train(repository, model, *arguments):
    """The command that trains, on the CPU: what a run evaluates is then what the model that it kept predicts, to the last digit."""
    return python_m("drbenchmark.train.cli", "--models", model, "--epochs", "1", "--offline", "true", "--devices", "cpu", *arguments, repository=repository)


def results_in(repository, task):
    """The results that the directory of a task has: {(task of the training, seed): (path, results)}."""
    files = {path: read_json(path) for path in sorted((repository / "runs" / task).glob("*.json"))}
    return {(results["hyperparameters"].get("trained_on") or task, results["hyperparameters"]["seed"]): (path, results) for path, results in files.items()}


def test_command_gives_each_run_the_tasks_of_its_kind(repository):
    """`--tasks cas-pos cas-cls --test essai-pos essai-cls`: each model is tested on the task of its kind, and the results of an evaluation are with the runs of the task that is tested."""
    assert sorted(path.name for path in (repository / "runs").iterdir()) == ["cas-cls", "cas-pos", "essai-cls", "essai-pos"]
    for task, tested in (("cas-pos", "essai-pos"), ("cas-cls", "essai-cls")):
        runs, evaluations = results_in(repository, task), results_in(repository, tested)
        assert sorted(runs) == [(task, 0), (task, 1)] and sorted(evaluations) == [(task, 0), (task, 1)]
        for seed in (0, 1):
            (path, run), (file, evaluated) = runs[task, seed], evaluations[task, seed]
            assert run["hyperparameters"]["test"] == [tested] and evaluated["evaluation"]["run"] == f"../{task}/{path.name}"
            assert file.name.startswith(f"DrBenchmark-{tested}-") and evaluated["hyperparameters"]["task"] == tested


def test_command_does_not_compute_an_evaluation_again(repository, tiny_bert):
    """The command again: nothing is computed. An evaluation that is missing is computed from the model that its run kept, and is the one of before."""
    files = sorted((repository / "runs").glob("essai-*/*.json"))
    before = {path: (path.stat().st_mtime_ns, read_json(path)) for path in files}
    assert len(files) == 4
    completed = train(repository, tiny_bert, "--tasks", "cas-pos", "cas-cls", "--nb-run", "2", "--test", "essai-pos", "essai-cls")
    assert completed.returncode == 0 and "INFO::4 run(s): 0 computed, 4 already computed, 0 failed" in completed.stderr, completed.stderr[-2000:]
    assert completed.stdout.count("This configuration was already computed") == 4 and completed.stdout.count("Test set of essai-") == 4
    assert {path: path.stat().st_mtime_ns for path in files} == {path: written for path, (written, _) in before.items()}

    removed = next(path for path in files if "essai-pos" in path.name)
    removed.unlink()
    # The model that its run kept has nothing that says its task, as the ones that the first scripts kept: the task is the one of the run
    kept = (repository / "models" / "fine_tuned" / "cas-pos" / os.path.basename(before[removed][1]["evaluation"]["run"])[:-len(".json")])
    (kept / "drbenchmark.json").unlink()
    # One list for the runs of several tasks: the task whose corpus has no class of the models of CAS is said by each run, and left
    completed = train(repository, tiny_bert, "--tasks", "cas-pos", "--nb-run", "2", "--test", "essai-pos", "quaero-ner_emea")
    assert completed.returncode == 0 and "INFO::2 run(s): 0 computed, 2 already computed, 0 failed" in completed.stderr, completed.stderr[-2000:]
    assert completed.stdout.count("quaero-ner_emea is not tested with a model of cas-pos: the classes of its corpus ") == 2 and not (repository / "runs" / "quaero-ner_emea").exists()
    again = read_json(removed)
    assert again["predictions"] == before[removed][1]["predictions"] and close(again["metrics"], before[removed][1]["metrics"])
    assert again["hyperparameters"] == before[removed][1]["hyperparameters"] and again["evaluation"] == before[removed][1]["evaluation"]
    # A job array has a job for the run whose model is still to test, and none for the other ones
    removed.unlink()
    (repository / "slurm").mkdir(exist_ok=True)
    shutil.copy(REPO / "slurm" / "jean-zay.yaml", repository / "slurm")
    completed = train(repository, tiny_bert, "--tasks", "cas-pos", "cas-cls", "--nb-run", "2", "--test", "essai-pos", "essai-cls", "--slurm", "jean-zay")
    assert completed.returncode == 0 and "INFO::4 run(s): 1 to compute, 3 already computed" in completed.stderr, completed.stderr[-2000:]
    assert completed.stdout.count("--test essai-pos") == 1 and "--test essai-cls" not in completed.stdout and "essai-pos essai-cls" not in completed.stdout
    completed = train(repository, tiny_bert, "--tasks", "cas-pos", "--nb-run", "2", "--test", "essai-pos")
    assert completed.returncode == 0 and removed.is_file()
    # No job either for what a computed run is surely not tested on: the corpus of QUAERO has no class of the models of CAS, which their configuration names
    completed = train(repository, tiny_bert, "--tasks", "cas-pos", "--nb-run", "2", "--test", "essai-pos", "quaero-ner_emea", "--slurm", "jean-zay")
    assert "INFO::2 run(s): 0 to compute, 2 already computed" in completed.stderr and completed.stderr.strip().splitlines()[-1] == "Every run is computed: there is no job to write."
    assert completed.stderr.count("the model of this run, which is computed, is not evaluated on quaero-ner_emea: the classes of its corpus and the ones of the model have no name in common") == 2


def test_command_refuses_what_no_model_is_tested_on(repository, tiny_bert):
    for arguments, said in (
            (("--tasks", "cas-pos", "--test", "essai-cls"), "--test: no task of --tasks has a model to evaluate on essai-cls. A model is evaluated on the test set of another task than its own, of the same kind."),
            (("--tasks", "cas-pos", "--test", "cas-pos"), "--test: no task of --tasks has a model to evaluate on cas-pos."),
            (("--tasks", "cas-pos", "--test", "essai-pos", "essai-poz"), "--test: essai-poz: not a task of the benchmark. Its tasks are: cas-cls, "),
    ):
        completed = train(repository, tiny_bert, *arguments)
        assert completed.returncode == 1 and completed.stderr.strip().splitlines()[-1].startswith(said) and "Traceback" not in completed.stderr, completed.stderr[-2000:]


def predict(repository, *arguments):
    return python_m("drbenchmark.predict.cli", *arguments, repository=repository, timeout=300)


def test_command_that_predicts_tests_the_models_that_the_runs_kept(repository, tiny_bert):
    """`--evaluate` with the name of a task: the model of each run, or the one of a seed, on its test set. What the run computed is not computed again."""
    files = results_in(repository, "essai-cls")
    written = {path: path.stat().st_mtime_ns for path, _ in files.values()}
    completed = predict(repository, "--task", "cas-cls", "--model", tiny_bert, "--evaluate", "essai-cls")
    assert completed.returncode == 0, completed.stderr[-2000:]
    printed = completed.stdout.splitlines()
    assert [line for line in printed if line.startswith("Seed ")] == [f"Seed 0: {tiny_bert} fine-tuned on cas-cls", f"Seed 1: {tiny_bert} fine-tuned on cas-cls"]
    assert printed.count(f"Test set of essai-cls: {N_TEST} examples, with the model of cas-cls") == 2
    assert len(written) == 2 and written == {path: path.stat().st_mtime_ns for path, _ in results_in(repository, "essai-cls").values()}

    # The test set of a task that the runs did not test their models on: quaero has other classes than CAS, and nothing in common
    completed = predict(repository, "--task", "cas-pos", "--model", tiny_bert, "--evaluate", "quaero-ner_emea")
    assert completed.returncode == 1 and "quaero-ner_emea is not tested with a model of cas-pos: the classes of its corpus" in completed.stderr.strip().splitlines()[-1]
    # An evaluation that is missing is computed by the command, from the model of the seed that is asked: it is the one that the run computed
    path, before = files["cas-cls", 1]
    path.unlink()
    (repository / "models" / "fine_tuned" / "cas-cls" / os.path.basename(before["evaluation"]["run"])[:-len(".json")] / "drbenchmark.json").unlink()
    completed = predict(repository, "--task", "cas-cls", "--model", tiny_bert, "--evaluate", "essai-cls", "--seed", "1")
    assert completed.returncode == 0 and [line for line in completed.stdout.splitlines() if line.startswith("Seed ")] == [f"Seed 1: {tiny_bert} fine-tuned on cas-cls"]
    again = read_json(path)
    assert again["predictions"] == before["predictions"] and again["hyperparameters"] == before["hyperparameters"] and close(again["metrics"], before["metrics"])
    assert f"Results: runs/essai-cls/{path.name}" in completed.stdout.splitlines()

    # The task of the model itself, a file with the name of a task, and what goes with a file
    for arguments, said in (
            (("--task", "cas-cls", "--model", tiny_bert, "--evaluate", "cas-cls"), "cas-cls is the task of the model: its test set is the one that its runs are evaluated on. --list shows their scores."),
            (("--task", "cas-cls", "--model", tiny_bert, "--evaluate", "essai-cls", "somewhere.csv"), "error: --evaluate takes one file or saved corpus, or the names of tasks of the benchmark: somewhere.csv is not the name of one"),
            (("--task", "cas-cls", "--model", tiny_bert, "--evaluate", "essai-cls", "--output", "predictions.csv"), "--output, --format, --words and --split go with a file or a saved corpus"),
            (("--task", "cas-cls", "--model", tiny_bert, "--evaluate", "essai-cls", "--split", "validation"), "--output, --format, --words and --split go with a file or a saved corpus"),
            (("--model-dir", "models/fine_tuned/cas-cls", "--evaluate", "essai-cls"), "give it by --task and --model"),
            (("--task", "cas-cls", "--model", tiny_bert, "--evaluate", "essai-pos"), "essai-pos is not tested with a model of cas-cls: its task is token classification, and the one of the model is classification."),
    ):
        completed = predict(repository, *arguments)
        assert completed.returncode != 0 and said in completed.stderr.strip().splitlines()[-1] and "Traceback" not in completed.stderr, completed.stderr[-2000:]


def test_evaluations_are_listed_with_the_runs_of_the_task_and_are_not_runs_of_it(repository, tiny_bert):
    """The list of the runs has the evaluations, which say whose model they read. The task that is tested has no run: no model was trained for it."""
    completed = predict(repository, "--list", "--task", "essai-pos")
    assert completed.returncode == 0
    rows = [line.split() for line in completed.stdout.splitlines() if line.startswith("essai-pos")]
    assert len(rows) == 2 and all(" ".join(row[-7:]) == "the one of a run of cas-pos" for row in rows), completed.stdout
    completed = predict(repository, "--task", "essai-pos", "--model", tiny_bert, "le patient présente une douleur")
    assert completed.returncode == 1 and completed.stderr.strip().splitlines()[0] == f"No run of essai-pos for {tiny_bert} in {repository / 'runs' / 'essai-pos'}."
    # The models that are kept are the ones of the runs: an evaluation keeps none
    completed = python_m("drbenchmark.model.cli", "list", "--fine-tuned", repository=repository)
    assert completed.returncode == 0 and "essai-" not in completed.stdout and completed.stdout.count("cas-pos") >= 2


def test_tools_gather_the_evaluations_in_a_column_of_their_own(repository, tiny_bert, tmp_path):
    """`collect-and-average-scores`: the scores of the task that is tested, under the name of the model and the task of its training."""
    completed = run_tool("collect-and-average-scores", repository, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    results = read_json(repository / "reports" / "results.json")
    model = min(results, key=len)
    assert sorted(results) == [model, f"{model} [trained on cas-cls]", f"{model} [trained on cas-pos]"] and "[" not in model
    assert sorted(results[model]) == ["cas|cls|1.0", "cas|pos|1.0"]
    assert list(results[f"{model} [trained on cas-pos]"]) == ["essai|pos|1.0"] and list(results[f"{model} [trained on cas-cls]"]) == ["essai|cls|1.0"]
    assert all(len(values) == 2 for values in results[f"{model} [trained on cas-pos]"]["essai|pos|1.0"].values())
    # The errors of an evaluation are shown from the file of its results, and the tool takes the runs of a task alone otherwise
    path, _ = results_in(repository, "essai-cls")["cas-cls", 0]
    completed = run_tool("show-prediction-errors", repository, "--run", path, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-2000:]
    completed = run_tool("show-prediction-errors", repository, "--task", "essai-cls", "--model", tiny_bert, cwd=tmp_path)
    assert completed.returncode == 1 and completed.stderr.strip().splitlines()[0].startswith(f"No run of essai-cls for {tiny_bert}")
    # The intervals of an evaluation are asked under its name
    completed = run_tool("estimate-confidence-intervals", repository, "--task", "essai-cls", cwd=tmp_path)
    assert completed.returncode == 0 and "[trained on cas-cls]" in completed.stdout, completed.stdout + completed.stderr[-2000:]
