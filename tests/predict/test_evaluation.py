"""The model of a run on the test set of another task: `drbenchmark.predict.evaluation`, without a training.

The models are stand-ins that give their highest score to one class, whatever they read: what an
evaluation reads, how it names the classes and what it writes are known. The runs that train a
model and test it on another task are in tests/train/test_tested_elsewhere.py.
"""

import hashlib
import json
import os
import subprocess
import sys
import types

import pytest

from drbenchmark.predict import evaluation
from drbenchmark.task import registry
from drbenchmark.train import run as runs

import synthetic
from helpers import REPO

# What the results of a run of `cas-pos` have among their hyper-parameters
HYPERPARAMETERS = {
    "task": "cas-pos", "dataset": "DrBenchmark/CAS", "subset": "pos", "model": "some/model", "seed": 0, "epochs": 10, "learning_rate": 2e-05, "train_ratio": 1.0,
    "kept_epoch": None, "seed_draws": "order and dropout", "config": "recipes/fr/cas/yaml/pos.yaml", "run_dir": "runs/cas-pos", "test": ["essai-pos"], "max_test_samples": None,
}
TEST_SET = synthetic.SPLIT_SIZES["test"]


def test_corpus_of_a_task_is_the_one_of_its_yaml_file_and_of_the_table():
    assert evaluation.corpus_of("cas-pos") == ("DrBenchmark/CAS", "pos") and evaluation.corpus_of("diamed-cls") == ("DrBenchmark/DiaMED", None)
    # A script that reads several subsets has one YAML file: the subset of a task is the one that the table of the tasks names
    assert evaluation.corpus_of("e3c-ner_clinical") == ("DrBenchmark/E3C", "French_clinical") and evaluation.corpus_of("e3c-ner_temporal") == ("DrBenchmark/E3C", "French_temporal")
    assert evaluation.corpus_of("mantragsc-ner_patents") == ("DrBenchmark/MANTRAGSC", "fr_patents")
    assert all(evaluation.corpus_of(name)[0] for name in registry.TASKS)


def test_tasks_that_a_model_is_tested_on_are_the_other_ones():
    """The test set of the task of a run is the one that the run is evaluated on: the tasks that its model is tested on are the other ones, once each."""
    assert evaluation.tested(["essai-pos", "cas-pos", "quaero-ner_emea", "essai-pos"], "cas-pos") == ["essai-pos", "quaero-ner_emea"]
    assert evaluation.tested(["cas-pos"], "cas-pos") == [] and evaluation.tested([], "cas-pos") == []
    with pytest.raises(evaluation.NotTested, match=r"^essai-poz, nothing: not a task of the benchmark\. Its tasks are: cas-cls, cas-ner_neg, "):
        evaluation.tested(["essai-pos", "essai-poz", "nothing"], "cas-pos")


def test_results_of_an_evaluation_are_named_as_the_ones_of_a_run(tmp_path):
    """The hyper-parameters of the run that trained the model, for the task that is tested: the name of a run, with the task that the model was trained for."""
    of_the_evaluation = evaluation.hyperparameters_of(HYPERPARAMETERS, "essai-pos")
    assert of_the_evaluation == {**HYPERPARAMETERS, "task": "essai-pos", "dataset": "DrBenchmark/ESSAI", "subset": "pos", "trained_on": "cas-pos", "trained_on_subset": "pos", "test": None}
    assert HYPERPARAMETERS["task"] == "cas-pos" and "trained_on" not in HYPERPARAMETERS and (evaluation.TRAINED_ON, evaluation.TRAINED_ON_SUBSET) == ("trained_on", "trained_on_subset")
    # The dataset and the subset are the ones of the task that is tested, whatever the ones of the run
    elsewhere = evaluation.hyperparameters_of(HYPERPARAMETERS, "e3c-ner_temporal")
    assert (elsewhere["task"], elsewhere["dataset"], elsewhere["subset"], elsewhere["trained_on_subset"]) == ("e3c-ner_temporal", "DrBenchmark/E3C", "French_temporal", "pos")
    name = runs.create_run_name(of_the_evaluation)
    # Neither the run of the model, nor the run of the task that is tested, nor the evaluation of another seed, nor the one of a model of another task
    others = [HYPERPARAMETERS, {**HYPERPARAMETERS, "task": "essai-pos", "dataset": "DrBenchmark/ESSAI"}, evaluation.hyperparameters_of({**HYPERPARAMETERS, "seed": 1}, "essai-pos"),
              evaluation.hyperparameters_of({**HYPERPARAMETERS, "task": "quaero-ner_emea"}, "essai-pos"),
              # Nor the one of a run that has the same name of task for another subset of its corpus, as a script that is started by hand with another one
              evaluation.hyperparameters_of({**HYPERPARAMETERS, "subset": "another"}, "essai-pos")]
    names = [runs.create_run_name(other) for other in others]
    assert name.startswith("DrBenchmark-essai-pos-") and name not in names and len(set(names)) == 5
    # A run is named neither with what its model is tested on, nor with a task that nothing was trained on: its name is the one that it had
    without = {key: value for key, value in HYPERPARAMETERS.items() if key != "test"}
    assert runs.create_run_name(HYPERPARAMETERS) == runs.create_run_name(without) == runs.create_run_name({**without, "trained_on": None, "trained_on_subset": None, "test": ["quaero-ner_emea"]})
    assert "test" in runs.NOT_IN_RUN_NAME and runs.UNNAMED_VALUES["trained_on"] is None and runs.UNNAMED_VALUES["trained_on_subset"] is None
    # The evaluation of a model is the same one whatever the other tasks that its run tests it on
    assert runs.create_run_name(evaluation.hyperparameters_of({**HYPERPARAMETERS, "test": ["essai-pos", "quaero-ner_emea"]}, "essai-pos")) == name

    # With the runs of the task that is tested, when the results of the run are in the directory of its task
    of_the_run = tmp_path / "runs" / "cas-pos" / "DrBenchmark-cas-pos-0123456789abcdef.json"
    assert evaluation.path_of(str(of_the_run), HYPERPARAMETERS, "essai-pos") == str(tmp_path / "runs" / "essai-pos" / f"{name}.json")
    # Next to them otherwise: the results that a command writes in a directory of its own stay together
    elsewhere = tmp_path / "results" / of_the_run.name
    assert evaluation.path_of(str(elsewhere), HYPERPARAMETERS, "essai-pos") == str(tmp_path / "results" / f"{name}.json")
    # What the results of a run have once they are read is what the run had when it wrote them: one name
    assert evaluation.path_of(str(of_the_run), json.loads(json.dumps(HYPERPARAMETERS)), "essai-pos") == evaluation.path_of(str(of_the_run), HYPERPARAMETERS, "essai-pos")


def test_tasks_of_one_kind():
    """A model reads the examples of a task of the kind of its own: the labels of words, one class, several labels, a score, or the answers of a question."""
    tasks = {name: registry.load(name) for name in ("cas-pos", "quaero-ner_emea", "cas-cls", "essai-cls", "morfitt-cls", "clister-regr", "deft2020-regr", "frenchmedmcqa-mcqa")}
    same = {(one, other) for one in tasks for other in tasks if one < other and evaluation.same_kind(tasks[one], tasks[other])}
    assert same == {("cas-pos", "quaero-ner_emea"), ("cas-cls", "essai-cls"), ("clister-regr", "deft2020-regr")}
    assert all(evaluation.same_kind(task, task) for task in tasks.values())


NEGATION, WITH_CUES = ["O", "B_scope_neg", "I_scope_neg"], ["O", "B_cue_neg", "B_scope_neg", "I_scope_neg"]


def test_test_set_of_another_task_is_read_by_its_own_script(synthetic_data):
    """The examples of the test set of the task, the classes of its corpus and the ones of the model, by their names."""
    task, data = registry.load("cas-ner_neg"), f"{synthetic_data}/"
    read = evaluation.test_set("essai-ner_neg", task, NEGATION, "cas-ner_neg", data)
    assert (read.name, read.of_the_model, read.of_the_corpus) == ("essai-ner_neg", NEGATION, WITH_CUES)
    assert len(read.examples) == TEST_SET and read.examples[0]["id"] == "18" and read.task is not task and read.task.kind == "token classification"
    # What the manifest of the corpus says of it, for the results
    manifest = json.loads((synthetic_data / "essai" / "ner_neg" / "corpus.json").read_text())
    assert read.corpus == {name: manifest.get(name) for name in ("corpus", "subset", "language", "source", "fingerprint", "saved")} and read.corpus["fingerprint"].startswith("sha256:")
    assert read.corpus["language"] == "fr"
    # A number of examples is the one of a try
    same = evaluation.test_set("quaero-ner_medline", registry.load("quaero-ner_emea"), synthetic.UMLS_TAGS, "quaero-ner_emea", data, max_test_samples=4)
    assert (same.of_the_model, same.of_the_corpus, len(same.examples)) == (synthetic.UMLS_TAGS, synthetic.UMLS_TAGS, 4)
    assert len(evaluation.test_set("quaero-ner_medline", registry.load("quaero-ner_emea"), synthetic.UMLS_TAGS, "quaero-ner_emea", data, max_test_samples=40).examples) == TEST_SET
    # A task that has no class, as a similarity score: its examples are read by its own script, whose columns are other ones
    scores = evaluation.test_set("deft2020-regr", registry.load("clister-regr"), ["LABEL_0"], "clister-regr", data)
    assert (scores.of_the_model, scores.of_the_corpus) == (["LABEL_0"], []) and set(scores.task.inputs) == {"source", "cible"}


def test_test_set_that_a_model_cannot_be_evaluated_on(synthetic_data, tmp_path):
    """Another kind of task, a corpus that is not saved: what is wrong is said, and nothing is predicted. Classes that have no name in common with the ones of the model are nothing to evaluate."""
    data = f"{synthetic_data}/"
    with pytest.raises(evaluation.NotTested) as refused:
        evaluation.test_set("cas-cls", registry.load("cas-pos"), synthetic.POS_TAGS, "cas-pos", data)
    assert str(refused.value) == "cas-cls is not tested with a model of cas-pos: its task is classification, and the one of the model is token classification."
    assert type(refused.value) is evaluation.NotTested
    with pytest.raises(evaluation.NotTested, match="morfitt-cls is not tested with a model of cas-cls: its task is multi-label classification, and the one of the model is classification."):
        evaluation.test_set("morfitt-cls", registry.load("cas-cls"), synthetic.NEGATION_CLASSES, "cas-cls", data)
    with pytest.raises(evaluation.NotTested, match="frenchmedmcqa-mcqa is not tested with a model of cas-cls: its task is multiple-choice question answering"):
        evaluation.test_set("frenchmedmcqa-mcqa", registry.load("cas-cls"), synthetic.NEGATION_CLASSES, "cas-cls", data)
    # The label of the words that are in no entity is the only one that the two corpora of E3C share: it is nothing to evaluate
    with pytest.raises(evaluation.NothingInCommon) as nothing:
        evaluation.test_set("e3c-ner_temporal", registry.load("e3c-ner_clinical"), ["O", "B-CLINENTITY", "I-CLINENTITY"], "e3c-ner_clinical", data)
    assert str(nothing.value) == (
        "e3c-ner_temporal is not tested with a model of e3c-ner_clinical: the classes of its corpus (O, B-EVENT, B-ACTOR, B-BODYPART, B-TIMEX3, B-RML, I-EVENT, I-ACTOR, "
        "I-BODYPART, I-TIMEX3, I-RML) and the ones of the model (O, B-CLINENTITY, I-CLINENTITY) have no name in common.")
    assert issubclass(evaluation.NothingInCommon, evaluation.NotTested)
    with pytest.raises(evaluation.NothingInCommon, match="have no name in common"):
        evaluation.test_set("deft2021-cls", registry.load("morfitt-cls"), ["microbiology", "etiology", "virology", "physiology"], "morfitt-cls", data)
    # The prompt of a decoder reads columns of an example: a task that gives other ones to read is not one for its run
    of_cas = registry.load("cas-cls")
    with pytest.raises(evaluation.OtherColumns) as other:
        evaluation.test_set("diamed-cls", of_cas, synthetic.NEGATION_CLASSES, "cas-cls", data, columns=of_cas.inputs)
    assert str(other.value) == ("diamed-cls is not tested with a decoder of cas-cls: the prompt of its run reads `tokens`, and the examples of diamed-cls give "
                                "`clinical_case` to read.")
    assert all(issubclass(left, evaluation.Unsuited) for left in (evaluation.OtherColumns, evaluation.NothingInCommon)) and issubclass(evaluation.Unsuited, evaluation.NotTested)
    assert not issubclass(evaluation.OtherColumns, evaluation.NothingInCommon) and not issubclass(evaluation.NotTested, evaluation.Unsuited)
    # The same columns, with what they have: a text is not the words of a sentence. The model of an encoder asks for none
    assert evaluation.test_set("essai-cls", of_cas, synthetic.NEGATION_CLASSES, "cas-cls", data, columns=dict(of_cas.inputs)).name == "essai-cls"
    assert list(of_cas.inputs.items()) == [("tokens", "words")]
    with pytest.raises(evaluation.OtherColumns, match="the prompt of its run reads `tokens`, and the examples of essai-cls give `tokens` to read"):
        evaluation.test_set("essai-cls", of_cas, synthetic.NEGATION_CLASSES, "cas-cls", data, columns={"tokens": "text"})
    with pytest.raises(evaluation.OtherColumns, match="reads `tokens`, `text`, and the examples of essai-cls give `tokens` to read"):
        evaluation.test_set("essai-cls", of_cas, synthetic.NEGATION_CLASSES, "cas-cls", data, columns={"tokens": "words", "text": "text"})
    with pytest.raises(evaluation.OtherColumns, match="reads nothing, and"):
        evaluation.test_set("essai-cls", of_cas, synthetic.NEGATION_CLASSES, "cas-cls", data, columns={})
    assert evaluation.test_set("diamed-cls", of_cas, ["A00-B99  Certain infectious and parasitic diseases", "other"], "cas-cls", data).name == "diamed-cls"
    # Another kind of task is what is wrong first
    with pytest.raises(evaluation.NotTested, match="its task is token classification, and the one of the model is classification") as refused:
        evaluation.test_set("cas-pos", of_cas, synthetic.NEGATION_CLASSES, "cas-cls", data, columns=of_cas.inputs)
    assert type(refused.value) is evaluation.NotTested
    # One name in common is enough, and a task that has no class has nothing to share
    assert evaluation.test_set("essai-ner_neg", registry.load("cas-ner_neg"), ["O", "I_scope_neg", "other"], "cas-ner_neg", data).of_the_corpus == WITH_CUES
    assert evaluation.in_common(WITH_CUES, NEGATION) == {"B_scope_neg", "I_scope_neg"} and evaluation.in_common(["O", "B-A"], ["O", "B-B"]) == set()
    # A corpus that is not saved: the message is the one of a run, which says the command that saves it
    with pytest.raises(evaluation.NotTested, match="python -m drbenchmark.corpus.cli download ESSAI") as refused:
        evaluation.test_set("essai-ner_neg", registry.load("cas-ner_neg"), NEGATION, "cas-ner_neg", f"{tmp_path}/")
    assert type(refused.value) is evaluation.NotTested
    # A directory that was made by hand, without a test set: a corpus that is saved by the package always has one
    from datasets import DatasetDict, load_from_disk

    saved, made = synthetic_data / "essai" / "ner_neg", tmp_path / "essai" / "ner_neg"
    made.mkdir(parents=True)
    (made / "corpus.json").write_text((saved / "corpus.json").read_text())
    DatasetDict({"train": load_from_disk(str(saved / "dataset"))["train"]}).save_to_disk(str(made / "dataset"))
    with pytest.raises(evaluation.NotTested) as refused:
        evaluation.test_set("essai-ner_neg", registry.load("cas-ner_neg"), NEGATION, "cas-ner_neg", f"{tmp_path}/")
    assert str(refused.value) == "The corpus of essai-ner_neg has no test set: its splits are train."


def fixed(task, labels, chosen, tokenizer):
    """A model that gives its highest score to one of its classes, whatever it reads, with what it predicts with: for each word of a sentence, or for a text."""
    import torch

    from drbenchmark.predict import predictor

    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.read, self.trained = [], []

        def forward(self, input_ids=None, **inputs):
            self.read.append(input_ids.shape)
            self.trained.append(self.training)
            scores = torch.tensor([float(label == chosen) for label in labels])
            logits = scores.repeat(1, input_ids.shape[1], 1) if task.word_labels else scores.repeat(1, 1)
            return types.SimpleNamespace(logits=logits)

    return predictor.Predictor.of(task, Fixed().eval(), tokenizer, labels, max_length=128, model_name="some/model")


@pytest.fixture(scope="module")
def tokenizer(tiny_bert):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tiny_bert)


def evaluated_on(name, loaded, trained_on, synthetic_data):
    return evaluation.evaluate(loaded, evaluation.test_set(name, loaded.task, loaded.labels, trained_on, f"{synthetic_data}/"))


def test_classes_of_a_model_are_the_ones_of_another_corpus_by_their_names(synthetic_data, tokenizer):
    """What is expected has the names of the corpus that is tested, and what is predicted the ones of the model: a class is the same one by its name, whatever its number."""
    # The classes of the model in another order than the ones of the corpus: a number of the one is not a number of the other
    labels = ["neutral", "speculation", "negation", "negation_speculation"]
    loaded = fixed(registry.load("cas-cls"), labels, "neutral", tokenizer)
    read = evaluation.test_set("essai-cls", loaded.task, labels, "cas-cls", f"{synthetic_data}/")
    evaluated = evaluation.evaluate(loaded, read)
    # The examples 18 to 23 of the corpus: their classes by their names, as the run of a decoder writes them. Their identifiers are the
    # ones of ESSAI, the numbers of its sentences, which are not the ones of the test set of CAS
    assert evaluated.references == ["neutral", "speculation", "negation_speculation", "negation", "neutral", "speculation"]
    assert evaluated.predictions == ["neutral"] * TEST_SET and evaluated.identifiers == [str(number) for number in range(22, 28)]
    assert evaluated.identifiers == list(synthetic.dataset_of("essai", "cls")["test"]["id"]) != list(synthetic.dataset_of("cas", "cls")["test"]["id"])
    assert evaluated.metrics["accuracy"] == pytest.approx(2 / 6) and (evaluated.task, evaluated.classes, evaluated.unknown, evaluated.elsewhere) == ("essai-cls", labels, [], [])
    assert evaluated.corpus == read.corpus and len(loaded.model.read) == TEST_SET and not loaded.model.training
    # A model that a run is still training predicts as a model that is not, and goes back to its training
    loaded.model.train()
    assert evaluation.evaluate(loaded, read).predictions == evaluated.predictions and loaded.model.training and loaded.model.trained == [False] * (2 * TEST_SET)


def test_class_that_a_model_does_not_have_is_an_error(synthetic_data, tokenizer):
    """A class of the corpus that the model was not trained on is never predicted: its examples are errors, and the scores of the corpus count them."""
    evaluated = evaluated_on("essai-ner_neg", fixed(registry.load("cas-ner_neg"), NEGATION, "O", tokenizer), "cas-ner_neg", synthetic_data)
    words = [word for reference in evaluated.references for word in reference]
    assert {"B_cue_neg", "B_scope_neg"} <= set(words) and all(prediction == ["O"] * len(reference) for prediction, reference in zip(evaluated.predictions, evaluated.references))
    # No entity is found, and the words that are in none are right
    assert evaluated.metrics["overall_f1"] == 0 and evaluated.metrics["overall_accuracy"] == pytest.approx(words.count("O") / len(words))
    assert (evaluated.classes, evaluated.unknown, evaluated.elsewhere) == (NEGATION + ["B_cue_neg"], ["B_cue_neg"], [])
    # The other way: a class of the model that the corpus does not have is said, and the labels of the words are the ones of the model
    back = evaluated_on("cas-ner_neg", fixed(registry.load("essai-ner_neg"), WITH_CUES, "B_cue_neg", tokenizer), "essai-ner_neg", synthetic_data)
    assert (back.classes, back.unknown, back.elsewhere) == (WITH_CUES, [], ["B_cue_neg"]) and back.predictions[0][0] == "B_cue_neg" and back.metrics["overall_f1"] == 0
    # When the model never gives it to a word, it is not one of the names: the labels of the words are named as the classes of a text are
    never = evaluated_on("cas-ner_neg", fixed(registry.load("essai-ner_neg"), WITH_CUES, "O", tokenizer), "essai-ner_neg", synthetic_data)
    assert (never.classes, never.elsewhere) == (NEGATION, ["B_cue_neg"])

    # One class: a class that the model does not have is expected for one of the six examples, which it cannot get right
    partial = ["neutral", "speculation", "negation"]
    evaluated = evaluated_on("essai-cls", fixed(registry.load("cas-cls"), partial, "neutral", tokenizer), "cas-cls", synthetic_data)
    assert (evaluated.classes, evaluated.unknown) == (partial + ["negation_speculation"], ["negation_speculation"])
    assert evaluated.references[2] == "negation_speculation" and evaluated.metrics["accuracy"] == pytest.approx(2 / 6)
    # The scores are the ones of the four classes of the corpus, by their numbers among the names: the one that the model does not have is the last one, and counts in their average
    assert evaluated.metrics["macro avg"]["support"] == TEST_SET and (evaluated.metrics["3"]["f1-score"], evaluated.metrics["3"]["support"]) == (0, 1)
    assert evaluated.metrics["macro avg"]["f1-score"] == pytest.approx((2 * (2 / 6) / (2 / 6 + 1)) / 4)


def test_class_that_neither_the_corpus_has_nor_the_model_predicts_is_in_no_score(synthetic_data, tokenizer):
    """The names of the scores: the classes of the model that the corpus has, or that the model predicted, then the ones of the corpus that the model does not have."""
    # One class. The model has a class that the corpus does not have: it is among the names once the model predicts it, and it is never right
    more = ["other", "neutral", "speculation", "negation", "negation_speculation"]
    never = evaluated_on("essai-cls", fixed(registry.load("cas-cls"), more, "neutral", tokenizer), "cas-cls", synthetic_data)
    assert (never.classes, never.unknown, never.elsewhere) == (more[1:], [], ["other"]) and never.metrics["accuracy"] == pytest.approx(2 / 6)
    predicted = evaluated_on("essai-cls", fixed(registry.load("cas-cls"), more, "other", tokenizer), "cas-cls", synthetic_data)
    assert (predicted.classes, predicted.elsewhere, predicted.predictions) == (more, ["other"], ["other"] * TEST_SET) and predicted.metrics["accuracy"] == 0

    # Several labels: the model has two of the four labels of the corpus, and one that the corpus does not have. It gives the first one to every example
    labels = ["tumeur", "immunitaire", "elsewhere"]
    evaluated = evaluated_on("deft2021-cls", fixed(registry.load("morfitt-cls"), labels, "tumeur", tokenizer), "morfitt-cls", synthetic_data)
    names = ["tumeur", "immunitaire", "infections", "nerveux"]
    assert (evaluated.classes, evaluated.unknown, evaluated.elsewhere) == (names, ["infections", "nerveux"], ["elsewhere"])
    # 0 or 1 for each of the four names, in their order: a label that nothing has would be a score of zero among the ones that are averaged
    assert all(len(vector) == 4 for vector in evaluated.references + evaluated.predictions) and evaluated.predictions == [[1.0, 0.0, 0.0, 0.0]] * TEST_SET
    assert evaluated.references[0] == [1.0, 0.0, 0.0, 0.0] and evaluated.references[1] == [0.0, 1.0, 0.0, 1.0]
    # Once the model predicts it, it is one of the names: an error for every example
    wrong = evaluated_on("deft2021-cls", fixed(registry.load("morfitt-cls"), labels, "elsewhere", tokenizer), "morfitt-cls", synthetic_data)
    assert wrong.classes == labels + ["infections", "nerveux"] and wrong.predictions == [[0.0, 0.0, 1.0, 0.0, 0.0]] * TEST_SET
    assert evaluation.named([["a", "b"], None, "c", 2.5, ["b"]]) == {"a", "b", "c"}


def test_what_was_expected_and_predicted_is_written_as_a_decoder_writes_it():
    """A class by its name, 0 or 1 for each of several labels: the forms that the tools read. A task that names nothing for a decoder writes what it has."""
    assert evaluation.in_results(registry.load("cas-cls"), "neutral", ["negation", "neutral"]) == "neutral"
    assert evaluation.in_results(registry.load("morfitt-cls"), ["virology"], ["etiology", "virology"]) == [0.0, 1.0]
    assert evaluation.in_results(registry.load("cas-pos"), ["B-NOM", "B-ADJ"], []) == ["B-NOM", "B-ADJ"] and evaluation.in_results(registry.load("clister-regr"), 2.5, []) == 2.5
    assert evaluation.in_results(types.SimpleNamespace(decoder=None), ["anything"], []) == ["anything"]
    # An example that has no prediction has none in the results
    assert evaluation.in_results(registry.load("morfitt-cls"), None, ["etiology", "virology"]) is None


def test_similarity_scores_of_another_corpus(synthetic_data, tokenizer):
    """A similarity score has no class, and the examples of another corpus are read by its script."""
    evaluated = evaluated_on("deft2020-regr", fixed(registry.load("clister-regr"), ["LABEL_0"], "LABEL_0", tokenizer), "clister-regr", synthetic_data)
    assert evaluated.references == [float(number % 6) for number in range(18, 24)] and evaluated.predictions == [1.0] * TEST_SET and "EDRM" in evaluated.metrics
    assert (evaluated.classes, evaluated.unknown, evaluated.elsewhere) == ([], [], [])


def run_results(directory, task="cas-cls", **more):
    """The results of a run, written where a run of its task writes them, with the model that it kept: their path."""
    name = f"DrBenchmark-{task}-0123456789abcdef"
    path = directory / "runs" / task / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset, subset = evaluation.corpus_of(task)
    hyperparameters = {**HYPERPARAMETERS, "task": task, "dataset": dataset, "subset": subset, "config": "recipes/fr/cas/yaml/cls.yaml", "run_dir": f"runs/{task}", "test": ["essai-cls"], **more}
    path.write_text(json.dumps({
        "model_name": f"../../models/fine_tuned/{task}/{name}", "metrics": {"accuracy": 0.5}, "hyperparameters": hyperparameters,
        "validation": {"metric": "weighted_f1", "score": 0.75}, "hardware": {"device": "cpu"}, "sources": {"model": {"name": "some/model", "revision": "abc"}, "corpus": {"corpus": "cas"}},
        "predictions": {"identifiers": [], "real_labels": [], "system_predictions": []}, "trainer_state": {"epoch": 1.0}}))
    return path


def digest_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_results_of_an_evaluation_are_written_with_the_runs_of_the_task_that_is_tested(synthetic_data, tokenizer, tmp_path):
    """The results of an evaluation have what the ones of a run have, for the task that is tested: an evaluation that is written is not computed again."""
    path, loads, written = run_results(tmp_path), [], []
    labels = ["neutral", "speculation", "negation", "other"]

    def load():
        loads.append(1)
        return fixed(registry.load("cas-cls"), labels, "neutral", tokenizer)

    assert evaluation.missing(str(path), ["essai-cls"]) == ["essai-cls"]
    done = evaluation.of_a_run(str(path), ["essai-cls"], load, f"{synthetic_data}/", write_line=written.append)
    name = runs.create_run_name(evaluation.hyperparameters_of(json.loads(path.read_text())["hyperparameters"], "essai-cls"))
    assert done == {"essai-cls": str(tmp_path / "runs" / "essai-cls" / f"{name}.json")} and evaluation.missing(str(path), ["essai-cls"]) == []
    # Written at once, where it is: nothing else is left in its directory
    assert [file.name for file in (tmp_path / "runs" / "essai-cls").iterdir()] == [f"{name}.json"]
    results = json.loads((tmp_path / "runs" / "essai-cls" / f"{name}.json").read_text())
    assert list(results) == ["model_name", "evaluation", "metrics", "hyperparameters", "validation", "environment", "hardware", "sources", "predictions"]
    assert results["model_name"] is None and results["evaluation"] == {
        "trained_on": "cas-cls", "run": "../cas-cls/DrBenchmark-cas-cls-0123456789abcdef.json", "results_sha256": digest_of(path),
        "classes": ["neutral", "speculation", "negation", "negation_speculation"],
        "classes_that_the_model_does_not_have": ["negation_speculation"], "classes_that_the_corpus_does_not_have": ["other"]}
    assert results["hyperparameters"]["task"] == "essai-cls" and results["hyperparameters"]["trained_on"] == "cas-cls" and results["hyperparameters"]["dataset"] == "DrBenchmark/ESSAI"
    assert results["hyperparameters"]["trained_on_subset"] == "cls" and results["hyperparameters"]["test"] is None
    # What chose the model and what it was trained from are the ones of its run, and the corpus is the one that is tested
    assert results["validation"] == {"metric": "weighted_f1", "score": 0.75} and results["hardware"] == {"device": "cpu"}
    assert results["sources"]["model"] == {"name": "some/model", "revision": "abc"} and results["sources"]["corpus"]["corpus"] == "essai"
    assert results["metrics"]["accuracy"] == pytest.approx(2 / 6) and len(results["predictions"]["real_labels"]) == TEST_SET == len(results["predictions"]["identifiers"])
    assert results["predictions"]["system_predictions"] == ["neutral"] * TEST_SET and "transformers" in results["environment"]
    # What a run shows of its own test set, for this one, and the classes that only the corpus, or only the model, has
    assert written[:2] == ["", f"Test set of essai-cls: {TEST_SET} examples, with the model of cas-cls"] and written[-1].startswith("Results: ") and written[-1].endswith(f"{name}.json")
    assert written[-3:-1] == ["Classes of essai-cls that the model does not have, and never predicts: negation_speculation",
                              "Classes of the model that essai-cls does not have, and that are never right: other"] and any("weighted f1" in line for line in written)

    # Asked again: the results are shown, and nothing is loaded
    again = []
    assert evaluation.of_a_run(str(path), ["essai-cls"], load, f"{synthetic_data}/", write_line=again.append) == done and again == written and loads == [1]
    evaluation.of_a_run(str(path), ["essai-cls", "essai-cls"], load, f"{synthetic_data}/", write_line=again.append)
    assert loads == [1]


def test_evaluation_of_a_model_that_was_trained_before_is_computed_again(synthetic_data, tokenizer, tmp_path):
    """The results of an evaluation are the ones of the results of its run that are there: once the run is computed again, its model is another one."""
    path, loads = run_results(tmp_path), []

    def load():
        loads.append(1)
        return fixed(registry.load("cas-cls"), synthetic.NEGATION_CLASSES, "neutral", tokenizer)

    [written] = evaluation.of_a_run(str(path), ["essai-cls"], load, f"{synthetic_data}/", write_line=[].append).values()
    assert evaluation.is_current(written, digest_of(path)) and not evaluation.is_current(written, "0" * 64) and not evaluation.is_current(str(tmp_path / "nothing.json"), digest_of(path))
    # The run is computed again: its results are other ones, and so is the model that it trained
    results = json.loads(path.read_text())
    results["metrics"]["accuracy"] = 0.25
    path.write_text(json.dumps(results))
    assert evaluation.missing(str(path), ["essai-cls"]) == ["essai-cls"]
    assert evaluation.of_a_run(str(path), ["essai-cls"], load, f"{synthetic_data}/", write_line=[].append) == {"essai-cls": written}
    assert loads == [1, 1] and json.loads(open(written).read())["evaluation"]["results_sha256"] == digest_of(path) and evaluation.missing(str(path), ["essai-cls"]) == []

    # A run that is about to write its results evaluates its model first: the evaluation is the one of the results that it writes then
    about_to_be = json.dumps({**results, "metrics": {"accuracy": 0.125}})
    evaluation.of_a_run(str(path), ["essai-cls"], load, f"{synthetic_data}/", write_line=[].append, written=about_to_be)
    assert loads == [1, 1, 1] and evaluation.missing(str(path), ["essai-cls"]) == ["essai-cls"]
    path.write_text(about_to_be)
    assert evaluation.missing(str(path), ["essai-cls"]) == [] and evaluation.results_of(str(path)) == evaluation.results_of(str(path), about_to_be)
    # Results that were left unfinished, or that are not the ones of an evaluation, are computed again
    for content in ("", "{}", "[]", json.dumps({"evaluation": None})):
        open(written, "w").write(content)
        assert not evaluation.is_current(written, digest_of(path))
    evaluation.of_a_run(str(path), ["essai-cls"], load, f"{synthetic_data}/", write_line=[].append)
    assert loads == [1, 1, 1, 1] and evaluation.is_current(written, digest_of(path))


def test_task_whose_corpus_has_no_class_of_the_model_is_left_by_a_run_that_is_given_a_list(synthetic_data, tokenizer, tmp_path):
    """One list of tasks is given to the runs of several tasks of one kind: each run says the ones that it has no class of, and leaves them. Asked for one model, such a task is an error."""
    path, said = run_results(tmp_path, "cas-ner_neg"), []

    def load():
        return fixed(registry.load("cas-ner_neg"), NEGATION, "O", tokenizer)

    done = evaluation.of_a_run(str(path), ["quaero-ner_emea", "essai-ner_neg"], load, f"{synthetic_data}/", write_line=said.append, lenient=True)
    assert list(done) == ["essai-ner_neg"] and said[0].startswith("quaero-ner_emea is not tested with a model of cas-ner_neg: the classes of its corpus (O, B-ANAT, ")
    assert said[0].endswith(" have no name in common.") and said[2] == f"Test set of essai-ner_neg: {TEST_SET} examples, with the model of cas-ner_neg"
    # The model of an encoder predicts for every example: nothing is said of answers that could not be read, which are the ones of a decoder
    assert not any("could not be read" in line for line in said) and said[-1].startswith("Results: ")
    assert evaluation.missing(str(path), ["quaero-ner_emea", "essai-ner_neg"]) == ["quaero-ner_emea"]
    with pytest.raises(evaluation.NothingInCommon, match="^quaero-ner_emea is not tested with a model of cas-ner_neg: "):
        evaluation.of_a_run(str(path), ["quaero-ner_emea", "essai-ner_neg"], load, f"{synthetic_data}/", write_line=said.append)
    # What is wrong with a task is an error for every run: a corpus that is not saved, a task of another kind
    with pytest.raises(evaluation.NotTested, match="python -m drbenchmark.corpus.cli download"):
        evaluation.of_a_run(str(path), ["quaero-ner_emea"], load, f"{tmp_path}/", write_line=said.append, lenient=True)
    with pytest.raises(evaluation.NotTested, match="cas-cls is not tested with a model of cas-ner_neg: its task is classification"):
        evaluation.of_a_run(str(path), ["cas-cls"], load, f"{synthetic_data}/", write_line=said.append, lenient=True)


class Asked:
    """What stands for the model of a decoder of CAS: its first answer is read, and the other ones are not. `more` is what its results have besides."""
    labels = synthetic.NEGATION_CLASSES

    def __init__(self, **more):
        self.task, self.asked, self.more = registry.load("cas-cls"), [], more
        self.columns = dict(self.task.inputs)

    def answered(self, read):
        self.asked.append((read.name, len(read.examples)))
        unread = len(read.examples) - 1
        return ["neutral"] + [None] * unread, {
            **self.more, "answers": {"texts": ["neutral"] + ["?"] * unread, "unread": unread, "too_long": 0}, "prompt": {"name": "default"}, "shots": {"identifiers": ["3", "8"]}}


def test_model_of_a_decoder_is_what_its_run_asks_with(synthetic_data, tmp_path):
    """What evaluates asks the model of a decoder for its predictions, with what its results have besides, and leaves the tasks whose examples its prompt cannot read."""
    path, said = run_results(tmp_path, "cas-cls", architecture="decoder", method="few_shot", shots=2), []
    loaded = Asked()
    done = evaluation.of_a_run(str(path), ["diamed-cls", "essai-cls", "pxcorpus-cls"], lambda: loaded, f"{synthetic_data}/", write_line=said.append, lenient=True)
    # The task whose examples the prompt does not read, and the one whose corpus has no class of the run, are said and left
    assert list(done) == ["essai-cls"] and loaded.asked == [("essai-cls", TEST_SET)]
    assert said[0] == "diamed-cls is not tested with a decoder of cas-cls: the prompt of its run reads `tokens`, and the examples of diamed-cls give `clinical_case` to read."
    assert said[-1].startswith("pxcorpus-cls is not tested with a model of cas-cls: the classes of its corpus (") and said[-1].endswith(" have no name in common.")
    # The results of the evaluation: the ones of an encoder, with the answers of the model, its prompt and the examples that it was shown
    written = json.loads(open(done["essai-cls"], encoding="utf-8").read())
    assert written["answers"] == {"texts": ["neutral"] + ["?"] * (TEST_SET - 1), "unread": TEST_SET - 1, "too_long": 0}
    assert (written["prompt"], written["shots"]) == ({"name": "default"}, {"identifiers": ["3", "8"]})
    assert written["predictions"]["system_predictions"] == ["neutral"] + [None] * (TEST_SET - 1) and len(written["predictions"]["real_labels"]) == TEST_SET
    assert list(written)[-3:] == ["answers", "prompt", "shots"] and written["model_name"] is None
    hyperparameters = written["hyperparameters"]
    assert (hyperparameters["task"], hyperparameters["trained_on"], hyperparameters["method"], hyperparameters["shots"]) == ("essai-cls", "cas-cls", "few_shot", 2)
    assert written["evaluation"]["classes"] == synthetic.NEGATION_CLASSES and written["evaluation"]["results_sha256"] == digest_of(path)
    # What is shown: the scores, then the answers that could not be read, as a run says them of its own test set
    shown = said[1:-1]
    assert shown[1] == f"Test set of essai-cls: {TEST_SET} examples, with the model of cas-cls" and shown[-1].startswith("Results: ")
    assert shown[-2] == f"Answers that could not be read: {TEST_SET - 1} of {TEST_SET}"
    # An evaluation that is written is shown again, and its model is not asked again
    again = []
    evaluation.of_a_run(str(path), ["essai-cls"], lambda: 1 / 0, f"{synthetic_data}/", write_line=again.append, lenient=True)
    assert again == shown
    # Asked for this task alone, a task that the prompt does not read is what is wrong
    with pytest.raises(evaluation.OtherColumns, match="^diamed-cls is not tested with a decoder of cas-cls: "):
        evaluation.of_a_run(str(path), ["diamed-cls"], lambda: loaded, f"{synthetic_data}/", write_line=said.append)
    # The results say what the run was computed on: a run that is asked again says what it is on now, in the place of it
    assert written["hardware"] == {"device": "cpu"} and "hardware" not in loaded.answered(evaluation.test_set("essai-cls", loaded.task, loaded.labels, "cas-cls", f"{synthetic_data}/"))[1]
    os.remove(done["essai-cls"])
    done = evaluation.of_a_run(str(path), ["essai-cls"], lambda: Asked(hardware={"device": "mps", "dtype": "float16"}), f"{synthetic_data}/", write_line=[].append)
    again = json.loads(open(done["essai-cls"], encoding="utf-8").read())
    assert again["hardware"] == {"device": "mps", "dtype": "float16"} and list(again) == list(written)
    assert {name: value for name, value in again.items() if name not in ("hardware", "environment")} == {name: value for name, value in written.items() if name not in ("hardware", "environment")}


def test_task_that_is_not_one_for_a_model_is_left_before_the_model_is_loaded(synthetic_data, tmp_path):
    """A run that knows what it reads a test set with says and leaves a task that is not one for it without its model: the model is only loaded for a task that it is evaluated on."""
    path, data, said, read, loads = run_results(tmp_path, "cas-cls", architecture="decoder", method="few_shot", shots=2), f"{synthetic_data}/", [], [], []
    task = registry.load("cas-cls")
    reader = evaluation.Reader(task, synthetic.NEGATION_CLASSES, dict(task.inputs))
    left = ["diamed-cls is not tested with a decoder of cas-cls: the prompt of its run reads `tokens`, and the examples of diamed-cls give `clinical_case` to read."]

    def reads():
        read.append(1)
        return reader

    def load():
        loads.append(len(said))
        return Asked()

    # A computed run is started again with the tasks that it left, as often as its command is: nothing is loaded, each time
    for _ in range(2):
        assert evaluation.of_a_run(str(path), ["diamed-cls", "pxcorpus-cls"], load, data, write_line=said.append, lenient=True, reads=reads) == {}
    assert loads == [] and read == [1, 1] and said[0::2] == left * 2 and all(line.startswith("pxcorpus-cls is not tested with a model of cas-cls: the classes of its corpus (") for line in said[1::2])
    assert evaluation.missing(str(path), ["diamed-cls", "pxcorpus-cls"]) == ["diamed-cls", "pxcorpus-cls"]
    # The model is loaded once, for the first task that it is evaluated on: after the task that was left before it
    said.clear()
    done = evaluation.of_a_run(str(path), ["diamed-cls", "essai-cls", "pxcorpus-cls"], load, data, write_line=said.append, lenient=True, reads=reads)
    assert list(done) == ["essai-cls"] and loads == [1] and read == [1, 1, 1] and said[:1] == left
    # Once it is written, nothing is read: neither what the run reads with, nor its model
    assert evaluation.of_a_run(str(path), ["essai-cls"], lambda: 1 / 0, data, write_line=[].append, reads=lambda: 1 / 0) == done
    # Asked for one task, a task that is not one for the model is what is wrong, and is said before the model is loaded
    with pytest.raises(evaluation.OtherColumns, match="^diamed-cls is not tested with a decoder of cas-cls: "):
        evaluation.of_a_run(str(path), ["diamed-cls"], lambda: 1 / 0, data, write_line=[].append, reads=reads)
    # What is wrong with a task is an error before the model is loaded too: a corpus that is not saved
    with pytest.raises(evaluation.NotTested, match="python -m drbenchmark.corpus.cli download"):
        evaluation.of_a_run(str(path), ["quaero-ner_emea", "diamed-cls"], lambda: 1 / 0, f"{tmp_path}/", write_line=[].append, lenient=True, reads=lambda: evaluation.Reader(registry.load("cas-ner_neg"), NEGATION))

    # The tasks that are ones for what reads their test set, among the ones of a list: what a message names
    assert evaluation.suited(["diamed-cls", "essai-cls", "pxcorpus-cls", "essai-cls"], reader, "cas-cls", data) == ["essai-cls", "essai-cls"]
    assert evaluation.suited(["quaero-ner_emea", "essai-ner_neg", "cas-ner_spec"], evaluation.Reader(registry.load("cas-ner_neg"), NEGATION), "cas-ner_neg", data) == ["essai-ner_neg"]
    with pytest.raises(evaluation.NotTested, match="python -m drbenchmark.corpus.cli download"):
        evaluation.suited(["essai-cls"], reader, "cas-cls", f"{tmp_path}/")
    # The two similarity tasks have no class, and give other columns to read: one is not a task for a decoder of the other, and is one for an encoder
    similarity = registry.load("clister-regr")
    assert evaluation.suited(["deft2020-regr"], evaluation.Reader(similarity, None, dict(similarity.inputs)), "clister-regr", data) == []
    assert evaluation.suited(["deft2020-regr"], evaluation.Reader(similarity, None), "clister-regr", data) == ["deft2020-regr"]
    # An encoder reads what the script of the task that is tested gives it: the columns of a decoder are not looked at for it
    assert evaluation.Reader(task, synthetic.NEGATION_CLASSES).columns is None
    with pytest.raises(evaluation.NothingInCommon, match="^diamed-cls is not tested with a model of cas-cls: the classes of its corpus"):
        evaluation.of_a_run(str(path), ["diamed-cls"], lambda: 1 / 0, data, write_line=[].append, reads=lambda: evaluation.Reader(task, synthetic.NEGATION_CLASSES))


def test_task_that_a_computed_run_is_surely_not_tested_on_is_known_without_its_model(synthetic_data, tmp_path):
    """What writes the jobs of a job array reads no model: the classes that a model has are in its configuration, and the ones of a corpus in its manifest."""
    path, data = run_results(tmp_path, "cas-ner_neg"), f"{synthetic_data}/"
    kept = tmp_path / "models" / "fine_tuned" / "cas-ner_neg" / path.stem
    assert evaluation.never_tested(str(path), "essai-ner_neg", data) == "the model that its run kept is not there"
    kept.mkdir(parents=True)
    (kept / "config.json").write_text(json.dumps({"id2label": dict(enumerate(NEGATION))}))
    assert evaluation.never_tested(str(path), "essai-ner_neg", data) is None
    assert evaluation.never_tested(str(path), "quaero-ner_emea", data) == "the classes of its corpus and the ones of the model have no name in common"
    # The classes of the task that is tested are the ones of a column of its corpus: the other scopes of CAS share no name with these ones
    assert evaluation.never_tested(str(path), "cas-ner_spec", data) == "the classes of its corpus and the ones of the model have no name in common"
    assert evaluation.never_tested(str(path), "cas-ner_neg", data) is None
    # A corpus that has several columns of classes, as the one of PxCorpus: one of them that shares a name with the model is enough here,
    # and what the task reads is told by its script, once the model is loaded
    (kept / "config.json").write_text(json.dumps({"id2label": {"0": "negate", "1": "other"}}))
    assert evaluation.never_tested(str(path), "pxcorpus-ner", data) is None and evaluation.never_tested(str(path), "pxcorpus-cls", data) is None
    (kept / "config.json").write_text(json.dumps({"id2label": {"0": "O", "1": "other"}}))
    assert evaluation.never_tested(str(path), "pxcorpus-ner", data) == "the classes of its corpus and the ones of the model have no name in common"
    (kept / "config.json").write_text(json.dumps({"id2label": dict(enumerate(NEGATION))}))
    # What is not known is not said: a corpus that is not saved, a task or a model without classes
    assert evaluation.never_tested(str(path), "essai-ner_neg", f"{tmp_path}/") is None and evaluation.never_tested(str(path), "clister-regr", data) is None
    (kept / "config.json").write_text(json.dumps({"hidden_size": 32}))
    assert evaluation.never_tested(str(path), "quaero-ner_emea", data) is None
    # A run that kept no model
    results = json.loads(path.read_text())
    kept_as = results["model_name"]
    results["model_name"] = None
    path.write_text(json.dumps(results))
    assert evaluation.never_tested(str(path), "essai-ner_neg", data) == "its run kept no model"

    # The run of a decoder that trained nothing kept nothing, and needs nothing: its model is asked again, after the examples that the run shows.
    # The classes that it asks with are the ones of its corpus, as its manifest lists them
    def of_a_decoder(method, kept=None):
        results["hyperparameters"].update(architecture="decoder", method=method)
        results["model_name"] = kept
        path.write_text(json.dumps(results))

    for method in ("one_shot", "few_shot", "zero_shot"):
        of_a_decoder(method)
        assert evaluation.never_tested(str(path), "essai-ner_neg", data) is None
        assert evaluation.never_tested(str(path), "quaero-ner_emea", data) == "the classes of its corpus and the ones of the model have no name in common"
        assert evaluation.never_tested(str(path), "cas-ner_spec", data) == "the classes of its corpus and the ones of the model have no name in common"
        # What is not known is not said: the corpus of the run, or the one of the task, is not saved there
        assert evaluation.never_tested(str(path), "quaero-ner_emea", f"{tmp_path}/") is None
    # The one of a decoder that was trained asks with what it kept of its training, which names the classes of its task
    for method in ("lora", "full_finetuning"):
        of_a_decoder(method)
        assert evaluation.never_tested(str(path), "essai-ner_neg", data) == "its run kept nothing of what it trained"
    of_a_decoder("lora", kept_as)
    assert evaluation.never_tested(str(path), "essai-ner_neg", data) == "what its run kept of its training is not there"
    (kept / "drbenchmark.json").write_text(json.dumps({"labels": NEGATION, "kept": "adapter"}))
    assert evaluation.never_tested(str(path), "essai-ner_neg", data) is None
    assert evaluation.never_tested(str(path), "quaero-ner_emea", data) == "the classes of its corpus and the ones of the model have no name in common"
    (kept / "drbenchmark.json").write_text(json.dumps({"labels": None}))
    assert evaluation.never_tested(str(path), "quaero-ner_emea", data) is None
    # What an encoder kept is not read for a decoder: the configuration of its model names no class of the task
    assert json.loads((kept / "config.json").read_text()) == {"hidden_size": 32}


def test_task_whose_examples_the_prompt_of_a_decoder_does_not_read_is_known_from_its_script(synthetic_data, tmp_path):
    """The run of a decoder asks with its prompt, which reads columns: the scripts of two tasks say whether they give the same ones, without the libraries that train."""
    path, data = run_results(tmp_path, "cas-cls", architecture="decoder", method="few_shot", shots=2), f"{synthetic_data}/"
    other_columns = "its examples do not give what the prompt of the run reads"
    assert evaluation.never_tested(str(path), "diamed-cls", data) == other_columns and evaluation.never_tested(str(path), "essai-cls", data) is None
    # The corpus of PxCorpus gives the same column to read, and has no class of CAS
    assert evaluation.never_tested(str(path), "pxcorpus-cls", data) == "the classes of its corpus and the ones of the model have no name in common"
    # The run of a decoder that was trained: the columns are told first, before what it kept is looked for
    results = json.loads(path.read_text())
    results["hyperparameters"]["method"], results["model_name"] = "lora", None
    path.write_text(json.dumps(results))
    assert evaluation.never_tested(str(path), "diamed-cls", data) == other_columns
    assert evaluation.never_tested(str(path), "essai-cls", data) == "its run kept nothing of what it trained"
    # The model of an encoder reads what the script of the task that is tested gives it: its columns are not compared
    results["hyperparameters"]["architecture"] = "encoder"
    path.write_text(json.dumps(results))
    assert evaluation.never_tested(str(path), "diamed-cls", data) == "its run kept no model"

    # The columns of a task are the ones of its script, in their order: None for a name that has no script
    assert evaluation.columns_of("cas-cls") == (("tokens", "words"),) == evaluation.columns_of("essai-cls") == evaluation.columns_of("pxcorpus-cls")
    assert evaluation.columns_of("clister-regr") == (("text_1", "text"), ("text_2", "text")) and evaluation.columns_of("deft2020-regr") == (("source", "text"), ("cible", "text"))
    assert evaluation.columns_of("e3c-ner_clinical@en") == evaluation.columns_of("e3c-ner_clinical") and evaluation.columns_of("no-task") is None
    assert evaluation.same_columns({"text_1": "text", "text_2": "text"}, [("text_1", "text"), ("text_2", "text")])
    assert not evaluation.same_columns({"text_1": "text", "text_2": "text"}, {"text_2": "text", "text_1": "text"})
    assert not evaluation.same_columns({"tokens": "words"}, {"tokens": "text"}) and not evaluation.same_columns({"tokens": "words"}, {})
    # The two similarity tasks give other columns to read: a decoder of one is never asked about the other
    regression = run_results(tmp_path, "clister-regr", architecture="decoder", method="one_shot")
    assert evaluation.never_tested(str(regression), "deft2020-regr", data) == other_columns
    # A task of one's own, whose script is not one of the table of the tasks: what is not known is not said, and the classes still tell
    mine = run_results(tmp_path, "cas-cls", architecture="decoder", method="few_shot", shots=2)
    results = json.loads(mine.read_text())
    results["hyperparameters"]["task"] = "mine-cls"
    mine.write_text(json.dumps(results))
    assert evaluation.never_tested(str(mine), "essai-cls", data) is None
    assert evaluation.never_tested(str(mine), "diamed-cls", data) == "the classes of its corpus and the ones of the model have no name in common"
    # The script of a task is read without the libraries that train
    completed = subprocess.run(
        [sys.executable, "-c", "import sys; from drbenchmark.predict import evaluation; print(evaluation.columns_of('cas-pos'), [name for name in ('torch', 'transformers', 'datasets') if name in sys.modules])"],
        cwd=REPO, capture_output=True, text=True)
    assert completed.stdout.strip() == "(('tokens', 'words'),) []", completed.stderr[-2000:]


def test_model_is_loaded_once_for_the_tasks_that_it_is_tested_on(synthetic_data, tokenizer, tmp_path):
    """Several tasks: the model of the run is loaded when the first evaluation that is missing is computed, and not again."""
    of_the_run, loads, tested = run_results(tmp_path, "quaero-ner_emea"), [], ["quaero-ner_medline", "mantragsc-ner_emea", "mantragsc-ner_medline"]

    def load():
        loads.append(1)
        return fixed(registry.load("quaero-ner_emea"), synthetic.UMLS_TAGS, "O", tokenizer)

    assert evaluation.missing(str(of_the_run), tested) == tested
    done = evaluation.of_a_run(str(of_the_run), tested[:2], load, f"{synthetic_data}/", write_line=[].append)
    assert list(done) == tested[:2] and loads == [1] and evaluation.missing(str(of_the_run), tested) == tested[2:]
    assert [os.path.basename(os.path.dirname(file)) for file in done.values()] == tested[:2] and len(set(done.values())) == 2
    # The one that is still missing, with the two that are written
    done = evaluation.of_a_run(str(of_the_run), tested, load, f"{synthetic_data}/", write_line=[].append)
    assert list(done) == tested and loads == [1, 1] and evaluation.missing(str(of_the_run), tested) == []


def test_evaluation_of_a_try_reads_the_examples_of_a_try(synthetic_data, tokenizer, tmp_path):
    """A run that was given a number of examples of its test set is a try: its model is evaluated on as many examples of another one, and the two are tries."""
    path = run_results(tmp_path, max_test_samples=2)
    done = evaluation.of_a_run(str(path), ["essai-cls"], lambda: fixed(registry.load("cas-cls"), synthetic.NEGATION_CLASSES, "neutral", tokenizer), f"{synthetic_data}/", write_line=[].append)
    results = json.loads(open(done["essai-cls"]).read())
    assert len(results["predictions"]["real_labels"]) == 2 and results["hyperparameters"]["max_test_samples"] == 2
    # Results that are not in the directory of their task: the ones of the evaluation are next to them
    moved = tmp_path / "elsewhere" / path.name
    moved.parent.mkdir()
    moved.write_text(path.read_text())
    done = evaluation.of_a_run(str(moved), ["essai-cls"], lambda: fixed(registry.load("cas-cls"), synthetic.NEGATION_CLASSES, "neutral", tokenizer), f"{synthetic_data}/", write_line=[].append)
    assert done["essai-cls"].startswith(str(tmp_path / "elsewhere")) and json.loads(open(done["essai-cls"]).read())["evaluation"]["run"] == path.name
