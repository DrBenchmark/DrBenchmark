"""Tests of `drbenchmark.metrics`: the scores of the tasks, what each kind of task does with them, and the command that scores a file.

The last tests give the command the predictions that runs wrote: its scores are the ones of the runs.
"""

import csv
import json
import warnings

import numpy as np
import pytest

from helpers import ALL_TASKS, OF_OTHER_CORPORA, REPO, close, named, python_m

from drbenchmark.metrics import as_text, classification, registry
from drbenchmark.task import multiple_choice as questions
from drbenchmark.task import sequence_classification as classes
from drbenchmark.tools.scores import build_excel_table_of_scores

GOLD = [["B-DISO", "I-DISO", "O"], ["O", "B-LIVB"]]
PREDICTED = [["B-DISO", "O", "O"], ["O", "B-LIVB"]]


def task_ids(task):
    return task.name


# ---------------------------------------------------------------------------------------------
# The scores
# ---------------------------------------------------------------------------------------------

def test_scores_of_the_labels_of_words():
    """An entity is found when its words and its type are: `toux sèche` is not, `patient` is."""
    from drbenchmark.metrics import seqeval

    scores = seqeval.scores(GOLD, PREDICTED)
    assert scores == {
        "DISO": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "number": 1},
        "LIVB": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "number": 1},
        "overall_precision": 0.5, "overall_recall": 0.5, "overall_f1": 0.5, "overall_accuracy": 0.8,
    }
    assert seqeval.macro_f1(scores) == 0.5
    # Sentences without any entity: no type to average
    assert seqeval.macro_f1(seqeval.scores([["O", "O"]], [["O", "O"]])) == 0.0
    assert seqeval.scores(GOLD, GOLD)["overall_f1"] == 1.0


def test_scores_of_classes():
    from drbenchmark.metrics import classification

    references, predictions = [0, 1, 1, 2], [0, 1, 0, 2]
    # The weighted F1 of the validation set chooses the model that a run keeps: the F1 of each class for its number of examples, and not their plain average
    assert classification.validation(references, predictions) == {
        "accuracy": 0.75, "weighted_f1": pytest.approx(0.75), "precision": pytest.approx(0.875), "recall": 0.75,
    }
    assert classification.validation(references, predictions)["weighted_f1"] == pytest.approx((2 / 3 + 2 * 2 / 3 + 1) / 4) != pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    # Nor the accuracy: three sentences of four of the first class are right, the one of the second class, and not the one of the third class
    of_six = classification.validation([0, 0, 0, 0, 1, 2], [0, 0, 0, 1, 1, 0])
    assert of_six["accuracy"] == pytest.approx(4 / 6) and of_six["weighted_f1"] == pytest.approx((4 * 0.75 + 2 / 3) / 6) != pytest.approx(of_six["accuracy"])
    scores = classification.scores(references, predictions)
    assert set(scores) == {"0", "1", "2", "accuracy", "macro avg", "weighted avg"}
    assert scores["1"] == {"precision": 1.0, "recall": 0.5, "f1-score": pytest.approx(2 / 3), "support": 2.0}
    assert scores["weighted avg"]["f1-score"] == pytest.approx(0.75)
    assert "second" in classification.report(references, predictions, ["first", "second", "third"])


def test_scores_of_several_labels():
    from drbenchmark.metrics import multi_label

    references, predictions = [[1, 0], [1, 1], [0, 1]], [[1, 0], [0, 1], [0, 1]]
    scores = multi_label.validation(references, predictions)
    assert set(scores) == {"f1_macro", "f1_micro", "f1_weighted", "accuracy", "roc"}
    # The first label is found once out of twice, the second one always: 2/3 and 1
    assert scores["f1_macro"] == pytest.approx((2 / 3 + 1) / 2) and scores["accuracy"] == pytest.approx(2 / 3)
    assert multi_label.scores(references, predictions)["0"]["recall"] == 0.5
    # The results of a run keep the two scores of all the labels that the table of the labels does not have
    kept = multi_label.scores(references, predictions)
    assert kept["accuracy"] == scores["accuracy"] and kept["roc"] == pytest.approx(scores["roc"])
    assert type(kept["accuracy"]) is float and type(kept["roc"]) is float
    assert {"macro avg", "micro avg", "weighted avg", "samples avg", "0", "1"} == set(kept) - {"accuracy", "roc"}
    # The area under the ROC curve is not defined when every label of every example is the same: no number, and neither an error nor a warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = multi_label.scores(np.array([[1, 1], [1, 1]]), np.array([[1, 0], [1, 1]]))
    assert same["roc"] is None and same["accuracy"] == 0.5 and multi_label.roc(references, predictions) == kept["roc"]


def test_scores_of_similarity(caplog):
    from drbenchmark.metrics import similarity

    assert similarity.edrm({"a": 0.0, "b": 5.0}, {"a": 0.0, "b": 5.0}) == 1.0
    # The farthest score that could be given to `a` is the one that is given: nothing for it
    assert similarity.edrm({"a": 0.0, "b": 5.0}, {"a": 5.0, "b": 5.0}) == 0.5
    assert similarity.edrm({"a": 1.0, "b": 5.0}, {"a": 2.0, "b": 5.0}) == pytest.approx((1 - 1 / 3 + 1) / 2)
    # An example without a score counts for nothing
    assert similarity.edrm({"a": 0.0, "b": 5.0}, {"b": 5.0}) == 0.5
    # A score below the lowest one or above the highest one is brought back to it: the number that a model predicts is not held between them,
    # and 5.3 for a pair whose score is 5 is not an answer that is missing
    assert similarity.edrm({"a": 5.0, "b": 0.0}, {"a": 5.3, "b": -0.2}) == 1.0
    assert similarity.edrm({"a": 4.0, "b": 5.0}, {"a": 5.3, "b": 5.0}) == similarity.edrm({"a": 4.0, "b": 5.0}, {"a": 5.0, "b": 5.0}) == pytest.approx((1 - 1 / 5 + 1) / 2)
    assert similarity.edrm({"a": 1.0, "b": 0.0}, {"a": -3.0, "b": 0.0}) == similarity.edrm({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 0.0}) == pytest.approx((1 - 1 / 5 + 1) / 2)
    # It is as far as a score can be when it is on the other side: nothing for it, as before
    assert similarity.edrm({"a": 0.0, "b": 5.0}, {"a": 7.0, "b": 5.0}) == 0.5
    assert (similarity.bounded(5.3), similarity.bounded(-0.2), similarity.bounded(2.5), similarity.bounded(0), similarity.bounded(5)) == (5, 0, 2.5, 0, 5)
    # The scores of a model, which have 32 bits: the ones that are between the lowest and the highest scores count as they did
    scores = {"a": np.float32(1.5), "b": np.float32(4.9), "c": np.float32(5.25)}
    assert similarity.edrm({"a": 1.0, "b": 5.0, "c": 5.0}, scores) == pytest.approx((1 - 0.5 / 3.5 + 1 - (5.0 - float(np.float32(4.9))) / float(np.float32(4.9)) + 1) / 3)

    coefficient, p_value = similarity.spearman_correlation({"a": 0.0, "b": 2.5, "c": 5.0}, {"a": 1.0, "b": 2.0, "c": 4.0})
    assert coefficient == pytest.approx(1.0) and p_value == pytest.approx(0.0)
    assert similarity.spearman_correlation({"a": 0.0}, {}) == ["error", "error"]
    # What a training computes on the validation set: the EDRM, which chooses the model that a run keeps, and the error
    assert similarity.validation([0.0, 4.0], [0.0, 2.0]) == {"edrm": pytest.approx((1 + 1 - 2 / 3) / 2), "rmse": pytest.approx(2 ** 0.5)}
    # As a model gives them: one score for each pair, numbers of 32 bits. The EDRM is the one of the test set, with a score that is brought back to 5
    expected, predicted = np.asarray([0.0, 4.0, 5.0], dtype=np.float32), np.asarray([[0.5], [2.0], [5.4]], dtype=np.float32)
    of_the_validation = similarity.validation(expected, predicted)
    assert of_the_validation["edrm"] == similarity.scores(["a", "b", "c"], expected, predicted.reshape(-1))["EDRM"] == pytest.approx((1 - 0.5 / 4.5 + 1 - 2 / 3 + 1) / 3)
    assert of_the_validation["rmse"] == pytest.approx(((0.25 + 4 + 0.16) / 3) ** 0.5) and all(type(value) is float for value in of_the_validation.values())

    # The scores of a run are computed without a message in its log: the run writes them with the ones of its test set
    caplog.clear()
    with caplog.at_level("DEBUG"):
        scores = similarity.scores(["a", "b", "c"], [0.0, 2.5, 5.0], [5.0, 2.5, 0.0])
    assert caplog.messages == []
    assert set(scores) == {"EDRM", "spearman_correlation_coef", "spearman_correlation_p"}
    assert scores["spearman_correlation_coef"] == pytest.approx(-1.0) and scores["EDRM"] == pytest.approx(1 / 3)


def test_scores_of_several_right_answers():
    from drbenchmark.metrics import multiple_choice

    assert multiple_choice.hamming(["a", "b"], ["a"]) == 0.5
    assert multiple_choice.hamming(["a"], ["b"]) == 0.0
    assert multiple_choice.exact_match(["ab", "c"], ["ba", "d"]) == 0.5
    assert multiple_choice.scores(["a", "bc", "e"], ["ab", "bc", "d"]) == {"hamming_score": 0.5, "exact_match": pytest.approx(1 / 3)}
    # One right answer: the accuracy of the questions comes first, and is their exact match ratio
    of_one = multiple_choice.scores(["a", "c", "e", "b"], ["a", "d", "e", "c"], one_answer=True)
    assert of_one == {"accuracy": 0.5, "hamming_score": 0.5, "exact_match": 0.5} and list(of_one) == ["accuracy", "hamming_score", "exact_match"]
    assert all(type(value) is float for value in of_one.values())
    # A decoder may name several answers to such a question: it is a wrong answer for the accuracy, and counts for a part in the Hamming score
    assert multiple_choice.scores(["a", "c"], ["ab", "c"], one_answer=True) == {"accuracy": 0.5, "hamming_score": 0.75, "exact_match": 0.5}
    # Questions that have several right answers have no accuracy: what scores them says how many they have
    assert list(multiple_choice.scores(["a", "c"], ["ab", "c"])) == list(multiple_choice.scores(["a"], ["a"], one_answer=False)) == ["hamming_score", "exact_match"]


def test_scores_are_printed_for_the_whole_then_for_each_class():
    scores = {"accuracy": 0.75, "0": {"precision": 1.0, "support": 2.0}, "macro avg": {"f1-score": 0.5}, "overall_f1": 0.25, "DISO": {"f1": 0.5, "number": 3}}
    assert as_text(scores, ["negation", "neutral"]).splitlines() == [
        "accuracy: 0.7500", "overall_f1: 0.2500",
        "  negation: precision 1.0000, support 2", "  macro avg: f1-score 0.5000", "  DISO: f1 0.5000, number 3",
    ]


# ---------------------------------------------------------------------------------------------
# The scores of an example that has no prediction
# ---------------------------------------------------------------------------------------------

QUESTION = questions.Task(dataset="Some/Dataset", build_text=None, inputs={"question": "text"}, labels=questions.sets_of_answers())
# Questions that have one right answer: each class is one answer
ONE_ANSWER = questions.Task(dataset="Some/Dataset", build_text=None, inputs={"question": "text"}, labels=questions.LETTERS)
SENTENCE = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text"})
CLASSES = ["negation_speculation", "negation", "neutral", "speculation"]


def test_question_without_a_prediction_has_no_right_answer():
    scores = QUESTION.metrics(["ab", "c", "de"], ["ab", None, "d"], questions.LETTERS)
    assert scores == {"hamming_score": pytest.approx((1 + 0 + 0.5) / 3), "exact_match": pytest.approx(1 / 3)}
    assert QUESTION.metrics(["ab"], [None], questions.LETTERS) == {"hamming_score": 0.0, "exact_match": 0.0}
    # One right answer: the question is wrong for its accuracy, which comes first
    assert ONE_ANSWER.metrics(["a", "c"], ["a", None], questions.LETTERS) == {"accuracy": 0.5, "hamming_score": 0.5, "exact_match": 0.5}
    assert list(ONE_ANSWER.metrics(["a"], [None], questions.LETTERS).items()) == [("accuracy", 0.0), ("hamming_score", 0.0), ("exact_match", 0.0)]


def test_example_without_a_prediction_is_wrong_for_its_class_and_is_no_class():
    """The scores of the classes are the ones of the classes: an example without a prediction is missed by its class, and no class is given it."""
    references, predictions = ["negation", "negation", "neutral", "neutral", "speculation"], ["negation", None, "neutral", "negation", None]
    scores = SENTENCE.metrics(references, predictions, CLASSES)
    assert list(scores) == ["1", "2", "3", "accuracy", "macro avg", "weighted avg"]
    assert scores["1"] == {"precision": 0.5, "recall": 0.5, "f1-score": 0.5, "support": 2}
    assert scores["2"] == {"precision": 1.0, "recall": 0.5, "f1-score": pytest.approx(2 / 3), "support": 2}
    assert scores["3"] == {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 1}
    assert scores["accuracy"] == pytest.approx(2 / 5)
    assert scores["macro avg"]["f1-score"] == pytest.approx((0.5 + 2 / 3 + 0) / 3) and scores["macro avg"]["support"] == 5
    assert scores["weighted avg"]["f1-score"] == pytest.approx((2 * 0.5 + 2 * 2 / 3 + 0) / 5)
    # Every example without a prediction: no class is right
    nothing = SENTENCE.metrics(references, [None] * 5, CLASSES)
    assert nothing["accuracy"] == 0.0 and nothing["macro avg"]["f1-score"] == 0.0 and nothing["weighted avg"]["f1-score"] == 0.0


def test_example_without_a_prediction_has_none_of_several_classes():
    """A task that gives several labels to an example: the one that has no prediction is given no class, and misses each of its own."""
    from drbenchmark.task import multi_label_classification

    task = multi_label_classification.Task(dataset="Some/Dataset", text_column="abstract")
    labels = ["microbiology", "etiology", "virology"]
    references = [["microbiology"], ["etiology", "virology"], ["virology"]]
    without = task.metrics(references, [["microbiology"], None, ["virology"]], labels)
    assert without == task.metrics(references, [["microbiology"], [], ["virology"]], labels)
    assert without["accuracy"] == pytest.approx(2 / 3) and without["1"]["recall"] == 0.0 and without["2"]["recall"] == 0.5


def test_sentence_without_a_prediction_has_no_entity():
    """A task that gives a label to each word: each word of a sentence that has no prediction is outside of everything."""
    from drbenchmark.task import token_classification

    task = token_classification.Task(dataset="Some/Dataset")
    labels = ["O", "B-DISO", "I-DISO"]
    without = task.metrics(GOLD, [PREDICTED[0], None], labels)
    assert without == task.metrics(GOLD, [PREDICTED[0], ["O", "O"]], labels)
    assert without["LIVB"]["recall"] == 0.0 and without["overall_accuracy"] == pytest.approx(3 / 5)
    assert task.metrics(GOLD, [None, None], labels)["overall_f1"] == 0.0


def test_pair_without_a_prediction_is_as_wrong_as_a_pair_can_be(caplog):
    """A similarity score: the EDRM counts the pair as one without an answer, and the correlation has the score that is the farthest from its own."""
    from drbenchmark.metrics import similarity
    from drbenchmark.task import regression

    task = regression.Task(dataset="Some/Dataset", text_columns=("text_1", "text_2"), label_column="label")
    references, predictions = [0.0, 1.0, 4.0, 5.0, 2.0], [0.0, 1.5, None, 4.0, None]
    with caplog.at_level("INFO"):
        without = task.metrics(references, predictions, None, ["a", "b", "c", "d", "e"])
    # Nothing is said of these pairs: what read the answers counted them
    assert "not in system answers" not in caplog.text
    # Each of the three other pairs has what it has in a run where every pair has a score, and the two pairs without one have nothing
    with_them = similarity.edrm({"a": 0.0, "b": 1.0, "d": 5.0}, {"a": 0.0, "b": 1.5, "d": 4.0})
    assert without["EDRM"] == pytest.approx(with_them * 3 / 5)
    farthest = task.metrics(references, [0.0, 1.5, 0.0, 4.0, 5.0], None, ["a", "b", "c", "d", "e"])
    assert without["spearman_correlation_coef"] == pytest.approx(farthest["spearman_correlation_coef"])
    assert (similarity.farthest(0.0), similarity.farthest(2.4), similarity.farthest(2.5), similarity.farthest(2.6), similarity.farthest(5.0)) == (5, 5, 0, 0, 0)
    assert (similarity.LOWEST, similarity.HIGHEST) == (0, 5)
    # A score that is above the highest one is a score, the highest one: nothing is said of it
    caplog.clear()
    with caplog.at_level("INFO"):
        above = task.metrics(references, [0.0, 1.5, 7.0, 4.0, 2.0], None, ["a", "b", "c", "d", "e"])
    assert "not in system answers" not in caplog.text
    assert above["EDRM"] == pytest.approx(task.metrics(references, [0.0, 1.5, 5.0, 4.0, 2.0], None, ["a", "b", "c", "d", "e"])["EDRM"])
    # The correlation is the one of the scores as they are predicted: two scores above the highest one are not the same score
    predicted = [0.0, 1.5, 7.0, 6.0, 2.0]
    as_predicted = similarity.spearman_correlation(dict(zip("abcde", references)), dict(zip("abcde", predicted)))[0]
    brought_back = similarity.spearman_correlation(dict(zip("abcde", references)), dict(zip("abcde", [similarity.bounded(score) for score in predicted])))[0]
    assert task.metrics(references, predicted, None, ["a", "b", "c", "d", "e"])["spearman_correlation_coef"] == pytest.approx(as_predicted) != pytest.approx(brought_back)
    # An example that the system has nothing for is still said, as before
    with caplog.at_level("INFO"):
        assert similarity.edrm({"a": 0.0, "c": 4.0}, {"a": 0.0}) == 0.5
    assert "c not in system answers!!!" in caplog.text
    # And the scores of a run where every pair has a score are what they were
    assert task.metrics(references, [0.0, 1.5, 3.0, 4.0, 2.5], None, ["a", "b", "c", "d", "e"]) == similarity.scores(
        ["a", "b", "c", "d", "e"], np.asarray(references, dtype=np.float32), np.asarray([0.0, 1.5, 3.0, 4.0, 2.5], dtype=np.float32))


def test_scores_of_predictions_that_all_have_a_class_do_not_change():
    """What a classification computed before an example could have no prediction: the report of the library, as it is."""
    from sklearn.metrics import classification_report

    references, predictions = [0, 1, 2, 2, 1], [0, 2, 2, 1, 1]
    assert classification.scores(references, predictions) == classification_report(references, predictions, zero_division=.0, output_dict=True)
    assert classification.NO_CLASS == -1
    with pytest.raises(ValueError):
        # A class that is not one of the task is not an example without a prediction
        SENTENCE.metrics(["negation"], ["affirmation"], CLASSES)


# ---------------------------------------------------------------------------------------------
# What each kind of task does with its scores
# ---------------------------------------------------------------------------------------------

KINDS = {"pos": registry.TOKEN_CLASSIFICATION, "ner": registry.TOKEN_CLASSIFICATION, "cls": registry.CLASSIFICATION,
         "mcqa": registry.MULTIPLE_CHOICE, "regr": registry.SIMILARITY}
# What a run of each kind writes, with the scores that are not kept
METRICS = {
    "ner": {"DISO": {"f1": 0.5}, "overall_precision": 0.1, "overall_recall": 0.2, "overall_f1": 0.3, "overall_accuracy": 0.4},
    "cls": {"0": {"f1-score": 0.9}, "accuracy": 0.5, "macro avg": {"f1-score": 0.6}, "weighted avg": {"f1-score": 0.7}},
    "mcqa": {"hamming_score": 0.25, "exact_match": 0.125},
    "regr": {"EDRM": 0.75, "spearman_correlation_coef": 0.5, "spearman_correlation_p": 0.01},
}
KEPT = {
    "ner": ({"overall_f1": 0.3, "overall_accuracy": 0.4}, {"f1": 0.3, "accuracy": 0.4}),
    "cls": ({"macro_f1": 0.6, "weighted_f1": 0.7}, {"macro_f1": 0.6, "weighted_f1": 0.7}),
    "mcqa": ({"hamming_score": 0.25, "exact_match": 0.125}, {"hamming": 0.25, "exact_match": 0.125}),
    "regr": ({"edrm": 0.75, "spearman_correlation_coef": 0.5}, {"edrm": 0.75, "spearman": 0.5}),
}


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_name_of_a_task_says_its_kind(task):
    assert registry.kind_of(task.name) is KINDS[task.kind] is registry.kind_of(task.name.split("-")[1])


def test_task_whose_name_does_not_say_its_kind_has_no_score():
    assert registry.kind_of("corpus-something") is None
    assert registry.scores_of("corpus-something", METRICS["ner"]) == {}


@pytest.mark.parametrize("kind", sorted(METRICS))
def test_scores_that_are_kept_of_a_run(kind):
    collected, shown = KEPT[kind]
    assert registry.scores_of(f"corpus-{kind}_of_something", METRICS[kind]) == collected
    assert list(registry.scores_of(f"corpus-{kind}", METRICS[kind])) == list(collected)
    # Listed with the runs, from the metrics alone
    assert registry.shown_scores(METRICS[kind]) == shown and list(registry.shown_scores(METRICS[kind])) == list(shown)
    assert registry.shown_scores({"something": 0.5}) is None
    # The scores of the table are among the ones that are kept
    assert set(KINDS[kind].table) <= set(collected) and KINDS[kind].table


def test_table_of_the_benchmark_has_the_scores_of_the_registry():
    """A row of the table is a score of a task, for each task but DEFT-2019: the ones that the registry gives to its kind."""
    rows = {}
    for corpus, detail, metric in build_excel_table_of_scores.order:
        # In the table, `mcls` is a classification with several labels
        rows.setdefault((corpus, detail.replace("mcls", "cls")), []).append(metric)
    expected = {(task.recipe, task.name.split("-")[1]): list(registry.scored_as(task.name).table) for task in ALL_TASKS if task.recipe != "deft2019"}
    assert rows == expected
    # Every score that a task may have as its main one has a name in the table: the ones of the benchmark, and the ones that a file may give to a task
    assert set(build_excel_table_of_scores.metric2pretty) == {name for task in ("a-ner", "a-cls", "a-mcqa", "a-regr") for name in registry.may_be_main(task)}
    assert {name for kind in registry.KINDS for name in kind.table} < set(build_excel_table_of_scores.metric2pretty)
    # The questions that have one right answer have one row, their accuracy, and the other ones the two rows of their scores
    assert rows["medexpqa", "mcqa"] == rows["mediqal", "mcqa_mcqu"] == rows["frbmedqa", "mcqa"] == ["accuracy"]
    assert rows["frenchmedmcqa", "mcqa"] == rows["mediqal", "mcqa_mcqm"] == ["hamming_score", "exact_match"]
    assert set(registry.may_be_main("medexpqa-mcqa")) < set(build_excel_table_of_scores.metric2pretty)


def test_table_names_the_questions_by_the_number_of_their_right_answers():
    """`MCQA, one answer` or `MCQA, several answers`, for the tasks of the table of the tasks: the name of a task does not say it."""
    pretty = build_excel_table_of_scores.pretty_task
    assert pretty("mediqal", "mcqa_mcqu") == pretty("medexpqa", "mcqa") == pretty("frbmedqa", "mcqa") == "MCQA, one answer"
    assert pretty("frenchmedmcqa", "mcqa") == pretty("mediqal", "mcqa_mcqm") == "MCQA, several answers"
    # The questions of the corpora of the other languages have one right answer, as the ones of a task in another language of its corpus
    for task in OF_OTHER_CORPORA:
        if task.kind == "mcqa":
            assert pretty(task.recipe, "mcqa") == "MCQA, one answer", task.name
    assert pretty("medexpqa", "mcqa@es") == "MCQA, one answer"
    # Questions of one's own are not known to have one: they are questions, and a task that the table does not name has no name
    assert pretty("mine", "mcqa") == "MCQA" and pretty("mine", "mcqa_of_mine") is None and pretty("mine", "something") is None
    # The other tasks are named by what follows their recipe
    assert (pretty("frenchmedmcqa", "cls"), pretty("morfitt", "mcls"), pretty("cas", "ner_neg"), pretty("clister", "regr")) == ("CLS", "Multi-Label CLS", "NER Neg", "STS")
    names = {(dataset, task): pretty(dataset, task) for dataset, task, _ in build_excel_table_of_scores.order}
    assert None not in names.values() and {name for (_, task), name in names.items() if "mcqa" in task} == {"MCQA, one answer", "MCQA, several answers"}
    assert [dataset for (dataset, _), name in names.items() if name == "MCQA, one answer"] == ["mediqal", "medexpqa", "frbmedqa"]


def test_score_that_chooses_the_checkpoint():
    from helpers import load_module

    from drbenchmark.metrics import seqeval
    from drbenchmark.task import token_classification

    assert token_classification.Task(dataset="DrBenchmark/Corpus").metric_for_best_model == registry.TOKEN_CLASSIFICATION.checkpoint == "overall_f1"
    # The scores of all the entities, which a training computes on its validation set under the names of the test set: the script of a task names one of them
    assert seqeval.OVERALL == ("overall_precision", "overall_recall", "overall_f1", "overall_accuracy") and registry.TOKEN_CLASSIFICATION.checkpoint in registry.TOKEN_CLASSIFICATION.table
    named = {name: token_classification.Task(dataset="DrBenchmark/Corpus", metric_for_best_model=name).metric_for_best_model for name in (*seqeval.OVERALL, "macro_f1")}
    assert named == {name: name for name in (*seqeval.OVERALL, "macro_f1")}
    # They were named without `overall_`: a script that names its checkpoint in this way still chooses it with the same score
    earlier = {name: token_classification.Task(dataset="DrBenchmark/Corpus", metric_for_best_model=name).metric_for_best_model for name in ("f1", "accuracy", "precision", "recall")}
    assert earlier == {"f1": "overall_f1", "accuracy": "overall_accuracy", "precision": "overall_precision", "recall": "overall_recall"} == token_classification.EARLIER_NAMES
    # The scripts of the benchmark name the score of today: half of the tasks that label words choose their checkpoint on each of the two
    chosen = {task.name: load_module("checkpoint_of_" + task.name.replace("-", "_"), task.scripts_dir / task.script).TASK.metric_for_best_model
              for task in ALL_TASKS if task.kind in ("ner", "pos")}
    assert sorted(name for name, metric in chosen.items() if metric == "overall_accuracy") == [
        "deft2019-ner", "deft2021-ner", "e3c-ner_clinical", "e3c-ner_temporal", "mantragsc-ner_emea", "mantragsc-ner_medline", "mantragsc-ner_patents",
        "quaero-ner_emea", "quaero-ner_medline"]
    assert set(chosen.values()) == {"overall_f1", "overall_accuracy"} and len(chosen) == 18
    for task in ALL_TASKS:
        if task.kind in ("ner", "pos"):
            assert 'metric_for_best_model="f1"' not in (task.scripts_dir / task.script).read_text() and 'metric_for_best_model="accuracy"' not in (task.scripts_dir / task.script).read_text()
    # The weighted F1 of a classification, the score of its table: of its labels for a task that has several, whose validation names it in its own way
    assert (registry.CLASSIFICATION.checkpoint, registry.MULTI_LABEL_CLASSIFICATION.checkpoint) == ("weighted_f1", "f1_weighted")
    assert registry.CLASSIFICATION.checkpoint in registry.CLASSIFICATION.table
    # The Hamming score of the questions, the first score of their table: the task says it to what fine-tunes an encoder for it
    assert registry.MULTIPLE_CHOICE.checkpoint == "hamming_score" == registry.MULTIPLE_CHOICE.table[0] and registry.MULTIPLE_CHOICE.checkpoint in registry.MULTIPLE_CHOICE.validation
    assert (classes.Task.metric_for_best_model, questions.Task.metric_for_best_model) == ("weighted_f1", "hamming_score")
    # Questions whose classes are each one answer have one right answer: their task chooses on their accuracy, which is their score
    several = questions.Task(dataset="Some/Dataset", build_text=None, inputs={}, labels=questions.sets_of_answers())
    one = questions.Task(dataset="Some/Dataset", build_text=None, inputs={}, labels=questions.LETTERS)
    assert (several.one_answer, several.metric_for_best_model) == (False, "hamming_score") and (one.one_answer, one.metric_for_best_model) == (True, "accuracy")
    # One class that is a set of answers is enough for the questions to have several
    assert questions.Task(dataset="Some/Dataset", build_text=None, inputs={}, labels=["a", "b", "ab"]).metric_for_best_model == "hamming_score"
    assert registry.ONE_RIGHT_ANSWER.checkpoint == "accuracy" == registry.ONE_RIGHT_ANSWER.table[0] and registry.ONE_RIGHT_ANSWER.checkpoint in registry.ONE_RIGHT_ANSWER.validation
    assert registry.MULTI_LABEL_CLASSIFICATION.scores == registry.CLASSIFICATION.scores
    # The EDRM of a similarity, the score of its table: the runs of this kind say that they keep the epoch of the highest one, which the other kinds always kept
    assert (registry.SIMILARITY.checkpoint, registry.SIMILARITY.kept_epoch) == ("edrm", "highest edrm") and registry.SIMILARITY.checkpoint in registry.SIMILARITY.table
    # A classification chose its checkpoint on the accuracy: its runs say that they keep the epoch of the highest weighted F1. The tasks that have
    # several labels always kept it, and the other kinds the epoch of their own score: they say nothing
    assert [kind.kept_epoch for kind in registry.KINDS] == [None, "highest weighted_f1", "highest hamming_score", "highest edrm"]
    assert registry.MULTI_LABEL_CLASSIFICATION.kept_epoch is None and registry.SEVERAL_LABELS == ("morfitt-cls", "deft2021-cls")
    # The questions chose their checkpoint on their accuracy, their exact match ratio: the ones that have one right answer are chosen on it, which is their score, and keep the epoch that they kept
    assert registry.ONE_ANSWER == ("mediqal-mcqa_mcqu", "medexpqa-mcqa", "frbmedqa-mcqa")
    said = {task.name: registry.kept_epoch_of(task.name) for task in ALL_TASKS}
    assert {name for name, epoch in said.items() if epoch == "highest weighted_f1"} == {
        "cas-cls", "essai-cls", "diamed-cls", "frenchmedmcqa-cls", "deft2020-cls", "pxcorpus-cls", "parhaf-cls"}
    assert {name for name, epoch in said.items() if epoch == "highest edrm"} == {"clister-regr", "deft2020-regr"}
    assert {name for name, epoch in said.items() if epoch == "highest hamming_score"} == {"frenchmedmcqa-mcqa", "mediqal-mcqa_mcqm"}
    assert set(said.values()) == {None, "highest weighted_f1", "highest edrm", "highest hamming_score"} and said["morfitt-cls"] is None and said["medexpqa-mcqa"] is None
    assert registry.kept_epoch_of("mine-cls") == "highest weighted_f1" and registry.kept_epoch_of("mine-something") is None
    assert registry.kept_epoch_of("mine-mcqa") == "highest hamming_score"
    # One right answer: the letters of the classes of these tasks are the answers themselves, and the Hamming score of a question is 1 or 0 as its exact match is
    from drbenchmark.metrics import multiple_choice

    answers = (["a", "c", "e", "b"], ["a", "d", "e", "c"])
    assert multiple_choice.scores(*answers) == {"hamming_score": 0.5, "exact_match": 0.5}
    assert multiple_choice.scores(*answers, one_answer=True) == {"accuracy": 0.5, "hamming_score": 0.5, "exact_match": 0.5}
    assert multiple_choice.scores(["ab", "c"], ["a", "c"]) == {"hamming_score": 0.75, "exact_match": 0.5}
    # An error is better when it is lower: no kind chooses its checkpoint with one, and the results of the runs that did still name it
    assert registry.LOWER_IS_BETTER == {"rmse"} and not any(kind.checkpoint in registry.LOWER_IS_BETTER for kind in registry.KINDS)


def test_scores_that_a_task_may_have_as_its_main_one():
    """The main score of a task is one of the scores of its test set: the ones that are kept of a run, then a few more, which a task is given by its name."""
    assert registry.may_be_main("cas-ner_neg") == registry.may_be_main("cas-pos") == ("overall_f1", "overall_accuracy", "overall_precision", "overall_recall")
    assert registry.may_be_main("cas-cls") == registry.may_be_main("morfitt-cls") == ("macro_f1", "weighted_f1", "accuracy")
    assert registry.may_be_main("frenchmedmcqa-mcqa") == ("hamming_score", "exact_match") and registry.may_be_main("clister-regr") == ("edrm", "spearman_correlation_coef")
    assert registry.may_be_main("corpus-something") is None
    # Questions that have one right answer: their accuracy, then the two scores of the other questions. The tasks of the table whose questions do, in any language
    for task in ("medexpqa-mcqa", "mediqal-mcqa_mcqu", "frbmedqa-mcqa", "medexpqa-mcqa@es", "headqa-mcqa"):
        assert registry.may_be_main(task) == ("accuracy", "hamming_score", "exact_match") and registry.main_scores_of(task) == ("accuracy",), task
        assert registry.main_scores_of(task, "hamming_score") == ("hamming_score",)
    # The accuracy is not a score of the other questions: the one of their classes is their exact match ratio
    assert registry.may_be_main("mediqal-mcqa_mcqm") == registry.may_be_main("mine-mcqa") == ("hamming_score", "exact_match") == registry.main_scores_of("mine-mcqa")
    # The scores of the table of the benchmark, unless a task is given one
    for kind, table in (("ner", ("overall_f1",)), ("cls", ("weighted_f1",)), ("mcqa", ("hamming_score", "exact_match")), ("regr", ("edrm", "spearman_correlation_coef"))):
        assert registry.main_scores_of(f"corpus-{kind}") == table == KINDS[kind].table and set(table) <= set(registry.may_be_main(f"corpus-{kind}"))
        for name in registry.may_be_main(f"corpus-{kind}"):
            assert registry.main_scores_of(f"corpus-{kind}", name) == (name,)
    assert registry.main_scores_of("corpus-something") == () and registry.main_scores_of("corpus-something", "accuracy") == ("accuracy",)
    # Each of them is in what a run of the kind writes: the main score that a task is given comes first, with the ones that are kept
    assert registry.every_score_of("corpus-ner", METRICS["ner"]) == {"overall_f1": 0.3, "overall_accuracy": 0.4, "overall_precision": 0.1, "overall_recall": 0.2}
    assert registry.every_score_of("corpus-cls", METRICS["cls"]) == {"macro_f1": 0.6, "weighted_f1": 0.7, "accuracy": 0.5}
    assert list(registry.every_score_of("corpus-cls", METRICS["cls"])) == list(registry.may_be_main("corpus-cls"))
    assert registry.every_score_of("corpus-mcqa", METRICS["mcqa"]) == KEPT["mcqa"][0] and registry.every_score_of("corpus-something", METRICS["cls"]) == {}
    with_another = registry.scores_of("corpus-cls", METRICS["cls"], "accuracy")
    assert with_another == {"accuracy": 0.5, "macro_f1": 0.6, "weighted_f1": 0.7} and list(with_another) == ["accuracy", "macro_f1", "weighted_f1"]
    # One of the scores that are kept only comes first, and no score is the same as before
    of_the_kept = registry.scores_of("corpus-cls", METRICS["cls"], "weighted_f1")
    assert of_the_kept == KEPT["cls"][0] and list(of_the_kept) == ["weighted_f1", "macro_f1"]
    assert registry.scores_of("corpus-ner", METRICS["ner"], "overall_recall") == {"overall_recall": 0.2, "overall_f1": 0.3, "overall_accuracy": 0.4}
    assert registry.scores_of("corpus-cls", METRICS["cls"], None) == KEPT["cls"][0] and registry.scores_of("corpus-something", METRICS["cls"], "accuracy") == {}
    # The scores of the test set that a run of each kind really computes have them
    labels = ["O", "B-DISO", "I-DISO"]
    computed = {
        "corpus-ner": token_classification_scores([["O", "B-DISO"]], [["O", "B-DISO"]]),
        "corpus-cls": classification.scores([0, 1, 1], [0, 1, 0]),
        "morfitt-cls": multi_label_scores(),
    }
    assert labels
    for task, metrics in computed.items():
        # Each score is where the registry says it is, in what a run of the kind computes: one that is not would stop here
        assert list(registry.every_score_of(task, metrics)) == list(registry.may_be_main(task))
    assert registry.every_score_of("corpus-cls", computed["corpus-cls"])["accuracy"] == pytest.approx(2 / 3)
    assert registry.every_score_of("corpus-ner", computed["corpus-ner"]) == {"overall_f1": 1.0, "overall_accuracy": 1.0, "overall_precision": 1.0, "overall_recall": 1.0}
    assert registry.every_score_of("morfitt-cls", computed["morfitt-cls"])["accuracy"] == pytest.approx(2 / 3)


def test_questions_that_have_one_right_answer_are_scored_by_their_accuracy():
    """The name of a task does not say how many right answers its questions have: the registry lists the tasks whose questions have one, and their score is their accuracy."""
    # The tasks of the benchmark, and the ones of the corpora of the other languages, whose questions all have one
    assert registry.ONE_ANSWER == ("mediqal-mcqa_mcqu", "medexpqa-mcqa", "frbmedqa-mcqa")
    assert registry.OF_OTHER_CORPORA["accuracy"] == ("headqa-mcqa", "headqav2-mcqa", "medqait-mcqa", "medmcqait-mcqa", "medqadutch-mcqa")
    of_the_table = {task.name for task in ALL_TASKS + OF_OTHER_CORPORA if task.kind == "mcqa"}
    assert len(of_the_table) == 10 and {name for name in of_the_table if not registry.one_answer(name)} == {"frenchmedmcqa-mcqa", "mediqal-mcqa_mcqm"}
    assert {task.name for task in ALL_TASKS + OF_OTHER_CORPORA if registry.one_answer(task.name)} < of_the_table
    # In any language of their corpus, and no other task: questions of one's own are not known to have one
    assert registry.one_answer("medexpqa-mcqa@es") and registry.one_answer("headqav2-mcqa@it") and not registry.one_answer("mediqal-mcqa_mcqm@es")
    assert not registry.one_answer("mine-mcqa") and not registry.one_answer("frenchmedmcqa-cls") and not registry.one_answer("")

    # Their kind, by their scores: their name still says that they are questions, which is what tells the tasks that may be tested together
    one = registry.ONE_RIGHT_ANSWER
    assert registry.scored_as("medexpqa-mcqa") is one is registry.scored_as("headqa-mcqa") is registry.scored_as("medexpqa-mcqa@it") is registry.scored_as("frbmedqa-mcqa")
    assert registry.kind_of("medexpqa-mcqa") is registry.MULTIPLE_CHOICE is registry.kind_for("medexpqa-mcqa") is registry.scored_as("frenchmedmcqa-mcqa") is registry.scored_as("mine-mcqa")
    assert registry.scored_as("cas-cls") is registry.CLASSIFICATION is registry.scored_as("morfitt-cls") and registry.scored_as("cas-pos") is registry.TOKEN_CLASSIFICATION
    assert registry.scored_as("corpus-something") is None and one not in registry.KINDS and one.words == ()
    # The accuracy in the tables and for the checkpoint. Nothing is said of the epoch that a run keeps: it is the one that the runs of these tasks always kept
    assert (one.table, one.checkpoint, one.kept_epoch, one.validation) == (("accuracy",), "accuracy", None, ("accuracy",))
    assert [(score.name, score.short) for score in one.scores] == [("accuracy", "accuracy")] and one.others == registry.MULTIPLE_CHOICE.scores and registry.MULTIPLE_CHOICE.others == ()
    for task in ("medexpqa-mcqa", "mediqal-mcqa_mcqu", "frbmedqa-mcqa", "headqa-mcqa", "medqadutch-mcqa", "medexpqa-mcqa@es"):
        assert registry.kept_epoch_of(task) is None and registry.checkpoint_of(task) == "accuracy", task
    assert registry.kept_epoch_of("frenchmedmcqa-mcqa") == registry.kept_epoch_of("mediqal-mcqa_mcqm") == registry.kept_epoch_of("mine-mcqa") == "highest hamming_score"
    assert registry.checkpoint_of("frenchmedmcqa-mcqa") == registry.checkpoint_of("mediqal-mcqa_mcqm") == "hamming_score" and registry.checkpoint_of("mine-mcqa") is None

    # What is kept of a run: its accuracy. The results of a run of before have it as their exact match ratio, and are read as they are
    today, earlier = {"accuracy": 0.5, "hamming_score": 0.625, "exact_match": 0.5}, {"hamming_score": 0.625, "exact_match": 0.5}
    for metrics in (today, earlier):
        assert registry.scores_of("medexpqa-mcqa", metrics) == {"accuracy": 0.5} == registry.scores_of("headqa-mcqa", metrics) == registry.scores_of("medexpqa-mcqa@es", metrics)
        every = registry.every_score_of("medexpqa-mcqa", metrics)
        assert every == today and list(every) == ["accuracy", "hamming_score", "exact_match"] == list(registry.may_be_main("medexpqa-mcqa"))
        # The main score that the task is given comes first, with its accuracy
        of_another = registry.scores_of("medexpqa-mcqa", metrics, "hamming_score")
        assert of_another == {"hamming_score": 0.625, "accuracy": 0.5} and list(of_another) == ["hamming_score", "accuracy"]
        assert registry.scores_of("medexpqa-mcqa", metrics, "accuracy") == {"accuracy": 0.5}
        # Where the runs are listed: the accuracy of the task, and the two scores of the questions for a task whose questions are not known to have one
        assert registry.shown_scores(metrics, "medexpqa-mcqa") == {"accuracy": 0.5} == registry.shown_scores(metrics, "headqa-mcqa")
        assert registry.shown_scores(metrics) == registry.shown_scores(metrics, "frenchmedmcqa-mcqa") == registry.shown_scores(metrics, "mine-mcqa") == {"hamming": 0.625, "exact_match": 0.5}
        # A task whose name does not say its kind has the scores of the kind that its metrics are the ones of
        assert registry.shown_scores(metrics, "mycorpus-other") == registry.shown_scores(metrics, "") == registry.shown_scores(metrics, None) == {"hamming": 0.625, "exact_match": 0.5}
        # The other questions are scored as they were
        assert registry.scores_of("frenchmedmcqa-mcqa", metrics) == earlier == registry.scores_of("mine-mcqa", metrics) == registry.every_score_of("mine-mcqa", metrics)
    # The accuracy that a run wrote is the one that is read, where it has one
    assert registry.scores_of("medexpqa-mcqa", {"accuracy": 0.75, "hamming_score": 0.5, "exact_match": 0.25}) == {"accuracy": 0.75}
    # Results that have neither have no score for these questions
    with pytest.raises(KeyError, match="exact_match"):
        registry.scores_of("medexpqa-mcqa", {"hamming_score": 0.5})
    assert registry.shown_scores({"hamming_score": 0.5}, "medexpqa-mcqa") is None is registry.shown_scores({"something": 0.5}, "mycorpus-other")


def test_score_that_had_another_name_is_read_under_it_in_the_results_of_before():
    """`earlier` is where a score is in the results of the runs that were computed before it had its name: it is read there when it is not under its name."""
    score = registry.Score("accuracy", ("accuracy",), "accuracy", earlier=("exact_match",))
    assert registry.ACCURACY_OF_QUESTIONS == score and score.of({"accuracy": 0.5, "exact_match": 0.25}) == 0.5 and score.of({"exact_match": 0.25}) == 0.25
    with pytest.raises(KeyError, match="exact_match"):
        score.of({"hamming_score": 0.5})
    # A score that is several keys deep: what its first key leads to may not be what has it
    nested = registry.Score("macro_f1", ("macro avg", "f1-score"), "macro_f1", earlier=("f1_macro",))
    assert nested.of({"macro avg": {"f1-score": 0.5}, "f1_macro": 0.25}) == 0.5 and nested.of({"macro avg": 0.75, "f1_macro": 0.25}) == 0.25
    assert nested.of({"f1_macro": 0.25}) == 0.25
    # No other score of the registry had another name: one that is not in the results of a run is missing, under its name
    named_before = [score for kind in (*registry.KINDS, registry.MULTI_LABEL_CLASSIFICATION, registry.ONE_RIGHT_ANSWER) for score in kind.scores + kind.others if score.earlier is not None]
    assert named_before == [registry.ACCURACY_OF_QUESTIONS]
    with pytest.raises(KeyError, match="overall_f1"):
        registry.TOKEN_CLASSIFICATION.scores[0].of({"f1": 0.5})
    with pytest.raises(TypeError):
        registry.CLASSIFICATION.scores[0].of({"macro avg": 0.5})


@pytest.mark.parametrize("task", [task for task in ALL_TASKS + OF_OTHER_CORPORA if task.kind == "mcqa"], ids=task_ids)
def test_questions_of_a_task_have_one_right_answer_when_its_classes_are_single_answers(task):
    """What the registry says of the questions of each task of the table is what the classes of its script say: one answer each, or sets of answers."""
    defined = registry_of_tasks().load(task.name)
    if isinstance(defined, questions.Task):
        assert defined.one_answer == registry.one_answer(task.name) == all(len(label) == 1 for label in defined.labels)
        computed = defined.metrics([defined.labels[0]], [defined.labels[0]], defined.labels)
    else:
        # The candidates of FrBMedQA are numbered, and a question has one of them: its task is a classification that has the scores of the questions
        assert task.name == "frbmedqa-mcqa" and registry.one_answer(task.name)
        computed = defined.metrics(["3"], ["3"], ["3"])
    # A run writes the accuracy of the questions that have one right answer, with the scores of the questions
    assert list(computed) == (["accuracy"] if registry.one_answer(task.name) else []) + ["hamming_score", "exact_match"]
    assert registry.scores_of(task.name, computed) == dict.fromkeys(registry.scored_as(task.name).table, 1.0)
    assert defined.metric_for_best_model == registry.scored_as(task.name).checkpoint == ("accuracy" if registry.one_answer(task.name) else "hamming_score")


def token_classification_scores(references, predictions):
    from drbenchmark.metrics import seqeval

    return seqeval.scores(references, predictions)


def multi_label_scores():
    from drbenchmark.metrics import multi_label

    return multi_label.scores(np.asarray([[1, 0], [0, 1], [1, 1]]), np.asarray([[1, 0], [0, 0], [1, 1]]))


def test_scores_that_may_choose_a_checkpoint():
    """A run may be given the score that chooses its model: one of the scores that the training of its kind of task computes on the validation set, or its loss."""
    from drbenchmark.metrics import multi_label, seqeval, similarity

    # What each kind says is what its validation computes, in its order
    assert registry.CLASSIFICATION.computed == tuple(classification.validation([0, 1, 1], [0, 1, 0])) == ("accuracy", "weighted_f1", "precision", "recall")
    assert registry.MULTI_LABEL_CLASSIFICATION.computed == tuple(multi_label.validation(np.asarray([[1, 0], [0, 1]]), np.asarray([[1, 0], [1, 1]])))
    assert registry.MULTI_LABEL_CLASSIFICATION.computed == ("f1_macro", "f1_micro", "f1_weighted", "accuracy", "roc")
    assert registry.SIMILARITY.computed == tuple(similarity.validation([1.0, 2.0], [1.5, 2.5])) == ("edrm", "rmse")
    assert registry.TOKEN_CLASSIFICATION.computed == (*seqeval.OVERALL, "macro_f1")
    assert registry.MULTIPLE_CHOICE.computed == ("hamming_score", "exact_match", "accuracy", "weighted_f1", "precision", "recall")
    # One right answer: the accuracy of the questions first, which is the one of the classes that they are answered with
    assert registry.ONE_RIGHT_ANSWER.computed == ("accuracy", "hamming_score", "exact_match", "weighted_f1", "precision", "recall")
    # The score of each kind is one of them, and so is every score that its training shows
    for kind in (*registry.KINDS, registry.MULTI_LABEL_CLASSIFICATION, registry.ONE_RIGHT_ANSWER):
        assert kind.checkpoint in kind.computed and set(kind.validation) <= set(kind.computed) and len(set(kind.computed)) == len(kind.computed)
    assert registry.selections_of("cas-cls") == ("accuracy", "weighted_f1", "precision", "recall", "loss") and registry.LOSS == "loss"
    assert registry.selections_of("morfitt-cls") == ("f1_macro", "f1_micro", "f1_weighted", "accuracy", "roc", "loss")
    assert registry.selections_of("clister-regr") == registry.selections_of("mine-regr") == ("edrm", "rmse", "loss")
    # The name of a task of questions does not say how many right answers they have: the ones of one's own may be given what the ones that have several compute
    assert registry.selections_of("frenchmedmcqa-mcqa") == registry.selections_of("mine-mcqa") == ("hamming_score", "exact_match", "accuracy", "weighted_f1", "precision", "recall", "loss")
    assert registry.selections_of("medexpqa-mcqa") == registry.selections_of("headqa-mcqa") == registry.selections_of("medexpqa-mcqa@es") == (*registry.ONE_RIGHT_ANSWER.computed, "loss")
    # The name of a classification of one's own does not say whether its examples have one class or several labels: it may be given the scores of both
    assert registry.selections_of("mine-cls") == ("accuracy", "weighted_f1", "precision", "recall", "f1_macro", "f1_micro", "f1_weighted", "roc", "loss")
    assert registry.selections_of("mine-ner") == registry.selections_of("cas-pos") and registry.selections_of("corpus-something") is None
    # The score of a task of the benchmark, when its run names none: the one of its kind, or the one that its script names
    chosen = {task.name: registry.checkpoint_of(task.name) for task in ALL_TASKS}
    assert {name for name, score in chosen.items() if score == "overall_accuracy"} == set(registry.ON_THE_ACCURACY) and len(registry.ON_THE_ACCURACY) == 9
    assert {name for name, score in chosen.items() if score == "f1_weighted"} == set(registry.SEVERAL_LABELS)
    assert chosen["cas-pos"] == "overall_f1" and chosen["cas-cls"] == "weighted_f1" and chosen["frenchmedmcqa-mcqa"] == "hamming_score" and chosen["clister-regr"] == "edrm"
    # The accuracy of the questions that have one right answer
    assert {name for name, score in chosen.items() if score == "accuracy"} == set(registry.ONE_ANSWER) and len(registry.ONE_ANSWER) == 3
    # A task of one's own has the score of its script, which is not known before it is loaded: neither is the one of a name that says no kind
    assert registry.checkpoint_of("mine-ner") is None and registry.checkpoint_of("mine-cls") is None and registry.checkpoint_of("corpus-something") is None
    assert set(registry.CHECKPOINTS) == {task.name for task in ALL_TASKS + OF_OTHER_CORPORA} and len([task for task in ALL_TASKS if task.name in registry.CHECKPOINTS]) == 34
    assert all(chosen[task.name] in registry.selections_of(task.name) for task in ALL_TASKS if task.name in registry.CHECKPOINTS)
    # The tasks of the corpora of the other languages: the score of their kind, which their name says
    of_the_others = {task: score for score, tasks in registry.OF_OTHER_CORPORA.items() for task in tasks}
    assert set(of_the_others) == {task.name for task in OF_OTHER_CORPORA} and sum(len(tasks) for tasks in registry.OF_OTHER_CORPORA.values()) == len(of_the_others)
    for task, score in of_the_others.items():
        # The questions of these corpora have one right answer, which the name of their task does not say
        kind = registry.ONE_RIGHT_ANSWER if registry.one_answer(task) else registry.kind_for(task)
        assert registry.checkpoint_of(task) == score == kind.checkpoint and score in registry.selections_of(task), task
    assert {task for task in of_the_others if registry.one_answer(task)} == {"headqa-mcqa", "headqav2-mcqa", "medqait-mcqa", "medmcqait-mcqa", "medqadutch-mcqa"}
    # The weighted F1 of several labels is the weighted F1, under the name that their validation gives to it
    assert registry.same_score("weighted_f1", "f1_weighted") and registry.same_score("f1_weighted", "weighted_f1") and registry.same_score("accuracy", "accuracy")
    assert not registry.same_score("weighted_f1", "accuracy") and not registry.same_score("f1_weighted", "f1_macro") and not registry.same_score("f1_weighted", None)
    # The accuracy of questions that have one right answer is their Hamming score, for an encoder, which gives one answer to a question: it is said for them alone
    assert registry.same_score("accuracy", "hamming_score", one_answer=True) and registry.same_score("hamming_score", "accuracy", True)
    assert not registry.same_score("accuracy", "hamming_score") and not registry.same_score("accuracy", "exact_match", one_answer=True)
    assert registry.same_score("weighted_f1", "f1_weighted", one_answer=True) and not registry.same_score("accuracy", "weighted_f1", one_answer=True)
    assert registry.kind_for("morfitt-cls") is registry.MULTI_LABEL_CLASSIFICATION and registry.kind_for("cas-cls") is registry.CLASSIFICATION
    assert registry.kind_for("corpus-something") is None
    # What a run that is given a score says of the epoch that it keeps: the lowest value of an error and of the loss is the best one
    assert [registry.lower_is_better(score) for score in ("rmse", "loss", "edrm", "accuracy", "eval_loss")] == [True, True, False, False, False]
    assert registry.kept_epoch_with("accuracy") == "highest accuracy" and registry.kept_epoch_with("loss") == "lowest loss"
    assert registry.kept_epoch_with("rmse") == "lowest rmse" and registry.kept_epoch_with("overall_f1") == "highest overall_f1"
    # The score of a kind is said in the same words by the runs that say it without being given one: they are the same runs
    for kind in registry.KINDS:
        assert kind.kept_epoch in (None, registry.kept_epoch_with(kind.checkpoint))


@pytest.mark.parametrize("task", ALL_TASKS + OF_OTHER_CORPORA, ids=task_ids)
def test_score_of_the_checkpoint_of_a_task_is_the_one_of_its_script(task):
    """What reads the arguments of a run knows the score of each task of the benchmark without loading its script: the same one as the script."""
    from drbenchmark.task import multi_label_classification, regression

    defined = registry_of_tasks().load(task.name)
    if isinstance(defined, multi_label_classification.Task):
        # What fine-tunes an encoder for several labels, or for a similarity, names the score of its kind itself
        of_the_script = registry.MULTI_LABEL_CLASSIFICATION.checkpoint
    elif isinstance(defined, regression.Task):
        of_the_script = registry.SIMILARITY.checkpoint
    else:
        of_the_script = defined.metric_for_best_model
    assert registry.checkpoint_of(task.name) == registry.CHECKPOINTS[task.name] == of_the_script


def test_validation_of_the_questions_computes_what_the_registry_says(tmp_path):
    """The scores of the questions, then the ones of the classes that they are answered with: what a run of questions may choose its model on."""
    import types

    from drbenchmark.task import multiple_choice

    labels = ["a", "b", "ab"]
    task = multiple_choice.Task("corpus", build_text=None, inputs={}, labels=labels)
    pred = types.SimpleNamespace(label_ids=np.asarray([0, 2, 1]), predictions=np.asarray([[2.0, 0.0, 1.0], [0.0, 1.0, 3.0], [1.0, 0.0, 2.0]]))
    assert tuple(task.validation(labels)(pred)) == registry.MULTIPLE_CHOICE.computed
    # One right answer: the accuracy of the questions first. It is the one of the classes that they are answered with, which a training computes after it
    letters = ["a", "b", "c"]
    computed = multiple_choice.Task("corpus", build_text=None, inputs={}, labels=letters).validation(letters)(pred)
    assert tuple(computed) == registry.ONE_RIGHT_ANSWER.computed
    # An encoder gives one answer to a question: the three scores of the questions are one number
    assert computed["exact_match"] == computed["hamming_score"] == 2 / 3 and computed["accuracy"] == pytest.approx(2 / 3)


@pytest.mark.e2e
@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_run_says_which_score_chose_its_checkpoint(task, run_recipe, tiny_bert):
    """The score of the kind of the task, or the one that the script of the task names."""
    from drbenchmark.task import multi_label_classification, token_classification

    result = run_recipe(task.name, tiny_bert).result
    defined = registry_of_tasks().load(task.name)
    if isinstance(defined, token_classification.Task):
        expected = defined.metric_for_best_model
    elif isinstance(defined, multi_label_classification.Task):
        expected = registry.MULTI_LABEL_CLASSIFICATION.checkpoint
    else:
        # The questions that have one right answer are chosen on their accuracy, which the name of their task does not say
        expected = registry.scored_as(task.name).checkpoint
    assert result["validation"]["metric"] == expected
    # The first thing that a training logs is the loss of its first epoch: its first evaluation comes next
    evaluations = [entry for entry in result["trainer_state"]["log_history"] if "eval_loss" in entry]
    assert f"eval_{expected}" in evaluations[0]


def registry_of_tasks():
    from drbenchmark.task import registry as tasks

    return tasks


# ---------------------------------------------------------------------------------------------
# The command that scores a file
# ---------------------------------------------------------------------------------------------

def conll(sentences, *labels):
    """A CoNLL file: the words of sentences, each followed by its label in each list of `labels`."""
    lines = []
    for number, words in enumerate(sentences):
        lines += ["\t".join([word] + [of_sentences[number][position] for of_sentences in labels]) for position, word in enumerate(words)]
        lines.append("")
    return "\n".join(lines) + "\n"


def table(path, rows, delimiter=","):
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter=delimiter, lineterminator="\n").writerows(rows)
    return path


@pytest.fixture
def score(capsys, monkeypatch):
    """Run the command in this process: what it prints, or the message of what it cannot do."""
    from drbenchmark.metrics import cli

    def score(*arguments):
        monkeypatch.setattr("sys.argv", ["cli", *(str(argument) for argument in arguments)])
        try:
            cli.main()
        except cli.ScoreError as error:
            return str(error)
        return capsys.readouterr().out.splitlines()

    return score


WORDS = [["Une", "toux", "sèche"], ["Le", "patient"]]


def test_labels_of_words_are_scored(score, tmp_path):
    references, predictions = tmp_path / "annotated.conll", tmp_path / "predicted.conll"
    references.write_text(conll(WORDS, GOLD), encoding="utf-8")
    predictions.write_text(conll(WORDS, PREDICTED), encoding="utf-8")
    assert score("--task", "quaero-ner_medline", "--predictions", predictions, "--references", references) == [
        f"2 examples of {predictions}",
        "overall_precision: 0.5000", "overall_recall: 0.5000", "overall_f1: 0.5000", "overall_accuracy: 0.8000",
        "  DISO: precision 0.0000, recall 0.0000, f1 0.0000, number 1",
        "  LIVB: precision 1.0000, recall 1.0000, f1 1.0000, number 1",
    ]
    # The fields of a line may be separated by spaces, and the name of the file may not say its format
    spaces = tmp_path / "predicted.txt"
    spaces.write_text(conll(WORDS, PREDICTED).replace("\t", " "), encoding="utf-8")
    assert score("--task", "cas-pos", "--predictions", spaces, "--references", references, "--format", "conll")[1:5] == [
        "overall_precision: 0.5000", "overall_recall: 0.5000", "overall_f1: 0.5000", "overall_accuracy: 0.8000",
    ]
    # A task in another language than French is scored as the task of the benchmark, when its corpus has this language
    assert score("--task", "mantragsc-ner_medline@de", "--predictions", predictions, "--references", references) == score(
        "--task", "mantragsc-ner_medline", "--predictions", predictions, "--references", references)
    refused = score("--task", "mantragsc-ner_medline@en", "--predictions", predictions, "--references", references)
    assert refused.startswith("mantragsc-ner_medline@en is not a task of the benchmark. Its tasks are: cas-cls, ") and refused.endswith(": mantragsc-ner_medline is in fr, de, es, nl")


def test_file_that_has_what_was_expected_and_what_is_predicted(score, tmp_path):
    """The file that the command which predicts writes with `--evaluate --output`: the word, its reference and its prediction."""
    both = tmp_path / "compared.conll"
    both.write_text(conll(WORDS, GOLD, PREDICTED), encoding="utf-8")
    assert score("--task", "quaero-ner_medline", "--predictions", both, "--references", both)[1:4] == [
        "overall_precision: 0.5000", "overall_recall: 0.5000", "overall_f1: 0.5000",
    ]


@pytest.mark.parametrize("task_name, expected, predicted, lines", [
    ("cas-cls", ["negation", "neutral", "neutral", "negation"], ["negation", "neutral", "negation", "negation"], ["accuracy: 0.7500"]),
    ("morfitt-cls", ["cardiology", "cardiology|virology", ""], ["cardiology", "virology", ""], ["  cardiology: precision 1.0000, recall 0.5000, f1-score 0.6667, support 2"]),
    ("clister-regr", ["0", "2.5", "5.0"], ["5", "2.5", "0.0"], ["EDRM: 0.3333", "spearman_correlation_coef: -1.0000"]),
    ("frenchmedmcqa-mcqa", ["a", "bc", "e"], ["ab", "cb", "d"], ["hamming_score: 0.5000", "exact_match: 0.3333"]),
    # One right answer: the accuracy first. An answer that names two letters, as a decoder may write, is wrong for it and counts for a part in the Hamming score
    ("medexpqa-mcqa", ["a", "c", "e"], ["ab", "c", "d"], ["accuracy: 0.3333", "hamming_score: 0.5000", "exact_match: 0.3333"]),
])
def test_answers_are_scored(task_name, expected, predicted, lines, score, tmp_path):
    column = registry_of_tasks().load(task_name).reference_column
    references = table(tmp_path / "annotated.csv", [["id", column]] + [[str(number), value] for number, value in enumerate(expected)])
    predictions = table(tmp_path / "predicted.csv", [["id", "prediction"]] + [[str(number), value] for number, value in enumerate(predicted)])
    printed = score("--task", task_name, "--predictions", predictions, "--references", references)
    assert printed[0] == f"{len(expected)} examples of {predictions}" and all(line in printed for line in lines), printed

    # One file with both columns, separated by tabulations, and a column of predictions that has another name
    both = table(tmp_path / "both.tsv", [[column, "system"]] + [list(row) for row in zip(expected, predicted)], delimiter="\t")
    assert score("--task", task_name, "--predictions", both, "--references", both, "--column", "system")[1:] == printed[1:]


def test_what_cannot_be_scored_is_said(score, tmp_path):
    references, predictions = tmp_path / "annotated.conll", tmp_path / "predicted.conll"
    references.write_text(conll(WORDS, GOLD), encoding="utf-8")
    task = ("--task", "quaero-ner_medline")

    predictions.write_text(conll(WORDS[:1], PREDICTED[:1]), encoding="utf-8")
    assert score(*task, "--predictions", predictions, "--references", references) \
        == f"{predictions} has 1 sentences and {references} has 2: they are not the same examples"
    predictions.write_text(conll([["Une", "toux", "grasse"], WORDS[1]], PREDICTED), encoding="utf-8")
    assert score(*task, "--predictions", predictions, "--references", references).splitlines() \
        == [f"Sentence 1: the words of {predictions} are not the ones of {references}", "  Une toux grasse", "  Une toux sèche"]
    predictions.write_text("Une\n", encoding="utf-8")
    assert score(*task, "--predictions", predictions, "--references", references).startswith(f"{predictions}, line 1: a word and its label are expected")

    assert score(*task, "--predictions", tmp_path / "nothing.conll", "--references", references) == f"{tmp_path / 'nothing.conll'} does not exist"
    assert score("--task", "quaero-nothing", "--predictions", references, "--references", references).startswith("quaero-nothing is not a task of the benchmark.")
    # The format: the one of the task, for both files
    answers = table(tmp_path / "answers.csv", [["label", "prediction"], ["negation", "neutral"]])
    assert score(*task, "--predictions", answers, "--references", answers).startswith("The labels of words are read in CoNLL files")
    assert score("--task", "cas-cls", "--predictions", references, "--references", references).startswith("The answers of this task are read in CSV or TSV files")
    assert score("--task", "cas-cls", "--predictions", answers, "--references", references) \
        == f"{answers} and {references} do not have the same format: conll and csv"
    assert score("--task", "cas-cls", "--predictions", tmp_path / "answers", "--references", answers).endswith("does not exist")
    unknown = tmp_path / "answers.data"
    unknown.write_text("label,prediction\n", encoding="utf-8")
    assert score("--task", "cas-cls", "--predictions", unknown, "--references", answers) == f"{unknown}: give the format of the file with --format, the end of its name does not say it"

    # The columns, and the examples
    assert score("--task", "cas-cls", "--predictions", answers, "--references", answers, "--column", "system") \
        == f"{answers} has no column system: its first line names its columns, which are label, prediction"
    longer = table(tmp_path / "longer.csv", [["label", "prediction"], ["negation", "neutral"], ["neutral", "neutral"]])
    assert score("--task", "cas-cls", "--predictions", longer, "--references", answers) == f"{longer} has 2 examples and {answers} has 1: they are not the same examples"
    first = table(tmp_path / "first.csv", [["id", "label", "prediction"], ["1", "negation", "neutral"]])
    second = table(tmp_path / "second.csv", [["id", "label", "prediction"], ["2", "negation", "neutral"]])
    assert score("--task", "cas-cls", "--predictions", first, "--references", second) \
        == f"The examples of {first} are not the ones of {second}: their identifiers (id) differ"
    empty = table(tmp_path / "empty.csv", [["label", "prediction"]])
    assert score("--task", "cas-cls", "--predictions", empty, "--references", empty) == f"{empty} has no example"
    scores = table(tmp_path / "scores.csv", [["label", "prediction"], ["2.5", "high"]])
    assert score("--task", "clister-regr", "--predictions", scores, "--references", scores).startswith(f"{scores}, example 1: could not convert string to float")


def test_command_ends_with_a_message(tmp_path):
    """As a command: the scores on the standard output, or a message and the exit code 1, without the trace of the program."""
    both = tmp_path / "compared.conll"
    both.write_text(conll(WORDS, GOLD, PREDICTED), encoding="utf-8")
    completed = python_m("drbenchmark.metrics.cli", "--task", "quaero-ner_medline", "--predictions", both, "--references", both, cwd=tmp_path)
    assert completed.returncode == 0 and completed.stdout.splitlines()[:2] == [f"2 examples of {both}", "overall_precision: 0.5000"]

    completed = python_m("drbenchmark.metrics.cli", "--task", "quaero-ner_medline", "--predictions", "nothing.conll", "--references", both, cwd=tmp_path)
    assert (completed.returncode, completed.stdout) == (1, "") and completed.stderr.splitlines()[-1] == "nothing.conll does not exist"
    assert "Traceback" not in completed.stderr
    assert python_m("drbenchmark.metrics.cli", cwd=REPO).returncode == 2


@pytest.mark.e2e
@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_scores_of_the_predictions_of_a_run_are_the_ones_of_the_run(task, run_recipe, tiny_bert, score, tmp_path):
    """The predictions that a run wrote for its test set, given to the command in two files: the scores are the ones that the run wrote."""
    from drbenchmark.metrics import cli

    run = run_recipe(task.name, tiny_bert)
    result = run.result
    labels = [name for _, name in sorted((int(index), name) for index, name in read_labels(run).items())]
    expected = named(task, result["predictions"]["real_labels"], labels)
    predicted = named(task, result["predictions"]["system_predictions"], labels)
    defined = registry_of_tasks().load(task.name)

    if defined.word_labels:
        words = [[f"word{position}" for position in range(len(sentence))] for sentence in expected]
        references, predictions = tmp_path / "annotated.conll", tmp_path / "predicted.conll"
        references.write_text(conll(words, expected), encoding="utf-8")
        predictions.write_text(conll(words, predicted), encoding="utf-8")
    else:
        def written(value):
            return "|".join(value) if isinstance(value, list) else repr(value) if isinstance(value, float) else value

        identifiers = result["predictions"]["identifiers"]
        references = table(tmp_path / "annotated.csv", [["id", defined.reference_column]] + [[identifier, written(value)] for identifier, value in zip(identifiers, expected)])
        predictions = table(tmp_path / "predicted.csv", [["id", "prediction"]] + [[identifier, written(value)] for identifier, value in zip(identifiers, predicted)])

    scores, names, examples = cli.scores(defined, str(predictions), str(references))
    assert examples == len(expected)
    scores = json.loads(json.dumps(scores, default=float))
    if task.kind == "cls":
        # The classes have the numbers of the ones of the files, by their names: the scores of a class are found by its name
        scores = {(str(labels.index(names[int(key)])) if key.isdigit() else key): value for key, value in scores.items()}
        of_the_run = {key: value for key, value in result["metrics"].items() if not key.isdigit() or key in scores}
        assert close(scores, of_the_run)
    else:
        assert close(scores, result["metrics"])


def read_labels(run):
    """The names of the outputs of the model that a run kept: {number: name}."""
    with open(run.model_dir / "config.json", encoding="utf-8") as f:
        return json.load(f)["id2label"]
