"""Tests of the tool that gives the confidence intervals of the scores, and of the scores that are computed again from the predictions of a run."""

import json
import random
import shutil

import numpy as np
import pytest

from helpers import ALL_RECIPES, ALL_TASKS, copy_package, read_json, run_tool

from drbenchmark.metrics import registry, seqeval, similarity, stored
from drbenchmark.tools.scores import estimate_confidence_intervals as tool

# The library that scores the labels of words warns for each label that is not written as `B-...`: some corpora have such labels
pytestmark = pytest.mark.filterwarnings("ignore:.*seems not to be NE tag")

TOOL = "estimate-confidence-intervals"
LABELS = ["B-DISO", "I-DISO", "O", "B-CHEM", "I-CHEM", "B_cue_neg", "I_scope_neg"]


def sentences_of(number, seed=1):
    """Sentences of labels, drawn at random: an entity may begin without `B-`, as a model predicts it."""
    drawn = random.Random(seed)
    return [[drawn.choice(LABELS) for _ in range(drawn.randint(1, 9))] for _ in range(number)]


def with_errors(sentences, rate, seed):
    """The labels of sentences, with a proportion of them drawn again."""
    drawn = random.Random(seed)
    return [[label if drawn.random() > rate else drawn.choice(LABELS) for label in sentence] for sentence in sentences]


class Repository:
    """A copy of the tools in a directory where the results of runs are written by hand."""

    def __init__(self, directory):
        self.repository = directory / "repository"
        self.repository.mkdir()
        copy_package(self.repository)
        # The scores of a task are the ones that the script of its recipe defines
        shutil.copytree(ALL_RECIPES, self.repository / "recipes", ignore=shutil.ignore_patterns("__pycache__"))
        self.elsewhere = directory / "elsewhere"
        self.elsewhere.mkdir()

    def write(self, name, references, predictions, task="quaero-ner_emea", model="some/model", seed=0, identifiers=None, **hyperparameters):
        """Write the results of a run: what it predicted for the examples of its test set."""
        run = {
            "hyperparameters": {"task": task, "model": model, "model_name": f"models/pretrained/{model}", "seed": seed, "train_ratio": 1.0, "epochs": 10, **hyperparameters},
            "metrics": {},
            "predictions": {"identifiers": identifiers or [str(number) for number in range(len(references))], "real_labels": references, "system_predictions": predictions},
        }
        directory = self.repository / "runs" / task
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{name}.json").write_text(json.dumps(run))

    def run(self, *options):
        return run_tool(TOOL, self.repository, *options, cwd=self.elsewhere)

    def found(self, *options):
        """What the tool found, as it writes it in a file."""
        completed = self.run(*options, "--json", "found.json")
        assert completed.returncode == 0, completed.stderr[-3000:]
        return read_json(self.elsewhere / "found.json")


@pytest.fixture
def results(tmp_path):
    return Repository(tmp_path)


# ---------------------------------------------------------------------------------------------
# The scores of a run, computed again from its predictions
# ---------------------------------------------------------------------------------------------

@pytest.mark.e2e
@pytest.mark.parametrize("task", ALL_TASKS, ids=lambda task: task.name)
def test_scores_computed_again_from_the_predictions_of_a_run_are_the_ones_of_the_run(task, run_recipe, tiny_bert):
    """The results of a run have what it predicted for each example of its test set: its scores are the ones of these predictions, without its model."""
    result = run_recipe(task.name, tiny_bert).result
    predictions = result["predictions"]
    again = stored.scores(task.name, predictions["identifiers"], predictions["real_labels"], predictions["system_predictions"])
    kept = registry.scores_of(task.name, result["metrics"])
    assert set(again) == set(kept) and all(again[name] == pytest.approx(kept[name], abs=1e-12, nan_ok=True) for name in kept)
    # Counted example by example, a score is the one of the run when every example is drawn once
    everything = np.arange(len(predictions["real_labels"]))
    for name in kept:
        function = tool.score_of_a_draw(task.name, name, predictions["real_labels"], predictions["system_predictions"])
        assert function(everything) == pytest.approx(kept[name], abs=1e-6, nan_ok=True)


def test_scores_of_predictions_as_a_decoder_writes_them():
    """A class by its name, and None for an answer that could not be read: a wrong prediction, as in the scores of the run."""
    from drbenchmark.metrics import classification, multi_label, multiple_choice

    # One class: the averages of the classes do not depend on how the classes are named
    references, predictions = ["fever", "cough", "fever", "pain"], ["fever", None, "cough", "pain"]
    numbers = {"fever": 0, "cough": 1, "pain": 2}
    expected = classification.scores([numbers[name] for name in references], [classification.NO_CLASS if name is None else numbers[name] for name in predictions])
    again = stored.scores("cas-cls", None, references, predictions)
    assert again == pytest.approx({"macro_f1": expected["macro avg"]["f1-score"], "weighted_f1": expected["weighted avg"]["f1-score"]})
    # By their numbers, as an encoder writes them: the same scores
    assert stored.scores("cas-cls", None, [0, 1, 0, 2], [0, None, 1, 2]) == pytest.approx(again)
    # Several labels: an example without a prediction is given none
    references, predictions = [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], None]
    expected = multi_label.scores(np.array(references), np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    assert stored.scores("morfitt-cls", None, references, predictions) == pytest.approx(
        {"macro_f1": expected["macro avg"]["f1-score"], "weighted_f1": expected["weighted avg"]["f1-score"]})
    # The letters of the answers of a question, the labels of the words of a sentence and a score
    assert stored.scores("frenchmedmcqa-mcqa", None, ["ab", "c"], ["a", None]) == pytest.approx(multiple_choice.scores(["ab", "c"], ["a", ""]))
    words = stored.scores("cas-pos", None, [["B-NOM", "B-VER"], ["B-NOM"]], [["B-NOM", "B-NOM"], None])
    assert words == pytest.approx({name: seqeval.scores([["B-NOM", "B-VER"], ["B-NOM"]], [["B-NOM", "B-NOM"], ["O"]])[name] for name in ("overall_f1", "overall_accuracy")})
    scores = stored.scores("clister-regr", ["a", "b", "c"], [0.0, 2.5, 5.0], [0.5, None, 5.5])
    expected = similarity.scores(["a", "b", "c"], np.asarray([0.0, 2.5, 5.0], dtype=np.float32), np.asarray([0.5, np.nan, 5.5], dtype=np.float32))
    assert scores == pytest.approx({"edrm": expected["EDRM"], "spearman_correlation_coef": expected["spearman_correlation_coef"]})
    # The pairs are scored by their identifiers, as the run scored them: two pairs that have one identifier were one pair for it
    twice = similarity.scores(["a", "a", "b"], np.asarray([0.0, 2.5, 5.0], dtype=np.float32), np.asarray([0.5, 2.5, 4.0], dtype=np.float32))
    assert stored.scores("clister-regr", ["a", "a", "b"], [0.0, 2.5, 5.0], [0.5, 2.5, 4.0])["edrm"] == pytest.approx(twice["EDRM"])
    assert stored.scores("clister-regr", ["a", "b", "c"], [0.0, 2.5, 5.0], [0.5, 2.5, 4.0])["edrm"] != pytest.approx(twice["EDRM"])
    # A question whose answer is one of its candidates, by its number: `10` is one answer, and not two letters. It has one right answer: its accuracy is what is kept of a run
    assert stored.scores("frbmedqa-mcqa", None, ["10", "3"], ["1", "3"]) == {"accuracy": 0.5}
    assert stored.scores("frbmedqa-mcqa", None, ["10", "3"], ["10", None]) == {"accuracy": 0.5}
    assert stored.every_score("frbmedqa-mcqa", None, ["10", "3"], ["1", "3"]) == {"accuracy": 0.5, "hamming_score": 0.5, "exact_match": 0.5}
    # The letters of questions that have one right answer: a decoder that names two answers is wrong for the accuracy, and has a part of the Hamming score
    assert stored.every_score("medexpqa-mcqa", None, ["a", "c"], ["ab", "c"]) == {"accuracy": 0.5, "hamming_score": 0.75, "exact_match": 0.5}
    assert stored.scores("medexpqa-mcqa", None, ["a", "c"], ["ab", None]) == {"accuracy": 0.0} and stored.scores("medexpqa-mcqa@es", None, ["a", "c"], ["a", "c"]) == {"accuracy": 1.0}


@pytest.mark.parametrize("seed", range(4))
def test_scores_of_the_words_are_the_sums_of_what_each_sentence_counts_for(seed):
    """The F1 of the entities and the accuracy of the labels, for any draw of the sentences: the ones that the library computes on these sentences."""
    references = sentences_of(40, seed)
    predictions = with_errors(references, 0.3, seed + 10)
    counts = tool.counts_of_sentences(references, predictions)
    assert counts.shape == (40, 5) and (counts[:, 4] == [len(sentence) for sentence in references]).all()
    drawn = np.random.default_rng(seed)
    for indices in [np.arange(40), *(drawn.integers(0, 40, size=40) for _ in range(5)), np.array([3]), np.array([7, 7, 7])]:
        expected = seqeval.scores([references[index] for index in indices], [predictions[index] for index in indices])
        f1 = tool.score_of_a_draw("quaero-ner_emea", "overall_f1", references, predictions)
        accuracy = tool.score_of_a_draw("quaero-ner_emea", "overall_accuracy", references, predictions)
        assert f1(indices) == pytest.approx(expected["overall_f1"], abs=1e-12) and accuracy(indices) == pytest.approx(expected["overall_accuracy"], abs=1e-12)
    # A sentence that has no prediction, as the answer of a decoder that could not be read, has no entity: each of its words is outside of everything
    predictions[3] = predictions[11] = None
    for score in ("overall_f1", "overall_accuracy"):
        function = tool.score_of_a_draw("quaero-ner_emea", score, references, predictions)
        for indices in (np.arange(40), np.array([3, 11, 3]), drawn.integers(0, 40, size=40)):
            again = stored.scores("quaero-ner_emea", None, [references[index] for index in indices], [predictions[index] for index in indices])[score]
            assert function(indices) == pytest.approx(again, abs=1e-12)
    assert any(label != "O" for label in references[3] + references[11])
    # Sentences that have no entity, expected or predicted: nothing is found, and the F1 is 0 as in the scores of a run
    nothing = tool.score_of_a_draw("quaero-ner_emea", "overall_f1", [["O", "O"], ["O"]], [["O", "O"], None])
    assert nothing(np.arange(2)) == 0.0 and tool.f1_of(0, 0, 3) == tool.f1_of(0, 3, 0) == 0.0 and tool.f1_of(2, 4, 4) == 0.5


def test_scores_of_questions_and_of_pairs_are_averages_of_what_each_example_has():
    """The scores of the questions and the EDRM, for any draw: the ones that a run computes on these examples."""
    drawn = random.Random(3)
    questions = ["".join(sorted(drawn.sample("abcde", drawn.randint(1, 3)))) for _ in range(30)]
    answers = [reference if drawn.random() > 0.4 else "".join(sorted(drawn.sample("abcde", drawn.randint(1, 3)))) for reference in questions]
    answers[4] = None
    # The same questions with one right answer each, the first one: some of the answers name it alone, some name it with other ones, and some do not name it
    one = [reference[0] for reference in questions]
    assert {len(answer) for answer in answers if answer} == {1, 2, 3} and 0 < sum(answer == reference for answer, reference in zip(answers, one)) < 30
    pairs = [drawn.choice([0.0, 1.0, 2.5, 4.0, 5.0]) for _ in range(30)]
    predicted = [reference + drawn.uniform(-1.5, 1.5) for reference in pairs]
    predicted[2], predicted[9] = None, 5.6
    generator = np.random.default_rng(5)
    for indices in [np.arange(30), *(generator.integers(0, 30, size=30) for _ in range(5))]:
        for score in ("hamming_score", "exact_match"):
            expected = stored.scores("frenchmedmcqa-mcqa", None, [questions[index] for index in indices], [answers[index] for index in indices])[score]
            assert tool.score_of_a_draw("frenchmedmcqa-mcqa", score, questions, answers)(indices) == pytest.approx(expected, abs=1e-12)
        # The accuracy of questions that have one right answer is such an average too, whatever the letters that a decoder wrote for a question
        for score in ("accuracy", "hamming_score", "exact_match"):
            expected = stored.every_score("medexpqa-mcqa", None, [one[index] for index in indices], [answers[index] for index in indices])[score]
            assert tool.score_of_a_draw("medexpqa-mcqa", score, one, answers)(indices) == pytest.approx(expected, abs=1e-12)
        expected = stored.scores("clister-regr", range(len(indices)), [pairs[index] for index in indices], [predicted[index] for index in indices])
        # A run adds numbers of 32 bits: its EDRM is the one of the pairs to their precision
        assert tool.score_of_a_draw("clister-regr", "edrm", pairs, predicted)(indices) == pytest.approx(expected["edrm"], abs=1e-6)
        # The correlation is not a sum over the pairs: it is computed again from the pairs that are drawn, an example that is drawn twice being two pairs
        again = tool.score_of_a_draw("clister-regr", "spearman_correlation_coef", pairs, predicted)(indices)
        assert again == pytest.approx(expected["spearman_correlation_coef"], abs=1e-12)


# ---------------------------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------------------------

def test_interval_of_a_score_is_the_one_of_the_draws_of_its_seed(results):
    """The score of a model is the average of its runs, and its interval has it: the same draws for the same seed, and a narrower interval for a lower confidence."""
    references = sentences_of(60)
    for seed in range(3):
        results.write(f"seed_{seed}", references, with_errors(references, 0.2, seed), seed=seed)
    found = results.found("--task", "quaero-ner_emea")
    assert (found["task"], found["examples"], found["confidence"], found["samples"], found["seed"]) == ("quaero-ner_emea", 60, 95.0, 1000, 0)
    # The score of the table of the benchmark for the task, and no comparison for one model
    assert list(found["scores"]) == ["overall_f1"] and list(found["scores"]["overall_f1"]) == ["models"]
    model = found["scores"]["overall_f1"]["models"]["some/model"]
    scores = [seqeval.scores(references, with_errors(references, 0.2, seed))["overall_f1"] for seed in range(3)]
    low, high = model["interval"]
    assert model["runs"] == 3 and model["score"] == pytest.approx(sum(scores) / 3) and low < model["score"] < high and 0 < high - low < 0.3
    # The same seed gives the same draws, and another one other draws
    assert results.found("--task", "quaero-ner_emea") == found
    assert results.found("--task", "quaero-ner_emea", "--seed", "1")["scores"]["overall_f1"]["models"]["some/model"]["interval"] != [low, high]
    # Half of the draws are in a narrower interval
    half = results.found("--task", "quaero-ner_emea", "--confidence", "50")["scores"]["overall_f1"]["models"]["some/model"]["interval"]
    assert low < half[0] < half[1] < high
    # The scores that are asked for, among the ones that are kept of a run
    both = results.found("--task", "quaero-ner_emea", "--score", "overall_accuracy", "overall_f1", "--samples", "200")
    assert list(both["scores"]) == ["overall_accuracy", "overall_f1"] and both["samples"] == 200

    # What is printed: the examples, the draws, then a line for the model
    completed = results.run("--task", "quaero-ner_emea")
    printed = completed.stdout.splitlines()
    assert printed[0] == "Task quaero-ner_emea: 60 examples of the test set, drawn again 1000 times, with the runs of each model that has several (seed 0)"
    assert printed[2:5] == ["overall_f1, with the interval that has 95% of the draws", "    model       runs  score   interval",
                            f"    some/model  3     {model['score']:.4f}  [{low:.4f}, {high:.4f}]"]
    assert len(printed) == 5 and not list(results.elsewhere.glob("*.json")) == []


def test_runs_of_a_model_are_drawn_again_with_the_examples(results):
    """A model whose runs do not agree is less sure than each of its runs: the average of two runs that are drawn is the one of the same run twice, half of the time."""
    references = [["B-DISO", "O"]] * 20
    results.write("right", references, references, seed=0)
    results.write("wrong", references, [["O", "O"]] * 20, seed=1)
    model = results.found("--task", "quaero-ner_emea")["scores"]["overall_f1"]["models"]["some/model"]
    # Every draw of the examples gives 1 to the first run and 0 to the second one: the interval is the one of the draws of the runs
    assert model["score"] == 0.5 and model["interval"] == [0.0, 1.0]
    # The score of a draw is the average of the two runs that are drawn: half of the draws have one run of each, and are in the middle
    middle = results.found("--task", "quaero-ner_emea", "--confidence", "40")["scores"]["overall_f1"]["models"]["some/model"]
    assert middle["interval"] == [0.5, 0.5]
    assert "with the runs of each model that has several" in results.run("--task", "quaero-ner_emea").stdout
    # One run has nothing to draw but its examples, and the tool does not speak of runs
    (results.repository / "runs" / "quaero-ner_emea" / "wrong.json").unlink()
    assert results.found("--task", "quaero-ner_emea")["scores"]["overall_f1"]["models"]["some/model"] == {"runs": 1, "score": 1.0, "interval": [1.0, 1.0]}
    assert results.run("--task", "quaero-ner_emea").stdout.splitlines()[0] == "Task quaero-ner_emea: 20 examples of the test set, drawn again 1000 times (seed 0)"


def test_two_models_are_compared_on_the_same_draws_of_the_examples(results):
    """The difference between the first model and each other one, with its interval and how often a draw is as far from it as it is from zero."""
    references = sentences_of(80)
    for seed in range(2):
        results.write(f"good_{seed}", references, with_errors(references, 0.05, seed), model="Dr-BERT/DrBERT-7GB", seed=seed)
        results.write(f"bad_{seed}", references, with_errors(references, 0.5, seed + 5), model="almanach/camembert-base", seed=seed)
    # The same predictions as the first model, under another name
    results.write("same_0", references, with_errors(references, 0.05, 0), model="some/twin", seed=0)
    results.write("same_1", references, with_errors(references, 0.05, 1), model="some/twin", seed=1)

    # By their short names of models.yaml, whatever their case, or by their names
    (results.repository / "models.yaml").write_text("encoders:\n  DrBERT-FS: Dr-BERT/DrBERT-7GB\n  CamemBERT: almanach/camembert-base\n")
    found = results.found("--task", "quaero-ner_emea", "--models", "drbert-fs", "CamemBERT", "some/twin")["scores"]["overall_f1"]
    assert list(found["models"]) == ["Dr-BERT/DrBERT-7GB", "almanach/camembert-base", "some/twin"] and found["differences_with"] == "Dr-BERT/DrBERT-7GB"
    good, bad = found["models"]["Dr-BERT/DrBERT-7GB"], found["models"]["almanach/camembert-base"]
    difference = found["differences"]["almanach/camembert-base"]
    low, high = difference["interval"]
    assert difference["difference"] == pytest.approx(good["score"] - bad["score"]) and 0 < low < difference["difference"] < high
    # No draw is as far from the difference as it is from zero: the smallest `p` that 1000 draws give
    assert difference["p"] == pytest.approx(1 / 1001)
    # The interval of a difference is narrower than what the two intervals leave: the same examples are drawn for both models
    assert high - low < (good["interval"][1] - bad["interval"][0]) - (good["interval"][0] - bad["interval"][1])

    # A model that predicts the same has the same scores on the same examples: only the draws of its runs differ, each model having its own
    twin = found["differences"]["some/twin"]
    assert twin["difference"] == 0.0 and twin["p"] == 1.0 and twin["interval"][0] < 0.0 < twin["interval"][1]
    assert found["models"]["some/twin"]["score"] == good["score"]

    # The other way round: the opposite difference, and the same `p`
    opposite = results.found("--task", "quaero-ner_emea", "--models", "CamemBERT", "DrBERT-FS")["scores"]["overall_f1"]
    assert opposite["differences_with"] == "almanach/camembert-base"
    reversed_difference = opposite["differences"]["Dr-BERT/DrBERT-7GB"]
    assert reversed_difference["difference"] == pytest.approx(-difference["difference"]) and reversed_difference["p"] == pytest.approx(difference["p"])
    assert reversed_difference["interval"] == pytest.approx([-high, -low])
    # The interval of a model does not depend on the models that it is given with
    assert opposite["models"]["Dr-BERT/DrBERT-7GB"] == good and results.found("--task", "quaero-ner_emea")["scores"]["overall_f1"]["models"]["Dr-BERT/DrBERT-7GB"] == good

    # What is printed: the models under their short names, then the differences with the first one
    printed = results.run("--task", "quaero-ner_emea", "--models", "DrBERT-FS", "CamemBERT").stdout.splitlines()
    assert printed[3].split() == ["model", "runs", "score", "interval"] and printed[4].split()[:2] == ["DrBERT-FS", "2"] and printed[5].split()[:2] == ["CamemBERT", "2"]
    assert printed[6] == "  DrBERT-FS against each other model, on the same draws of the examples" and printed[7].split() == ["model", "difference", "interval", "p"]
    assert printed[8].split() == ["CamemBERT", f"{difference['difference']:+.4f}", f"[{low:+.4f},", f"{high:+.4f}]", "0.001"]
    # Without `--models`, every model that has runs, and no comparison
    assert "against each other model" not in results.run("--task", "quaero-ner_emea").stdout


def test_two_models_that_are_one_are_not_told_apart(results):
    """The same predictions for one run each: every draw gives the same score to both."""
    references = sentences_of(30)
    predictions = with_errors(references, 0.3, 2)
    results.write("one", references, predictions, model="some/model")
    results.write("other", references, predictions, model="another/model")
    found = results.found("--task", "quaero-ner_emea", "--models", "some/model", "another/model")["scores"]["overall_f1"]
    assert found["differences"]["another/model"] == {"difference": 0.0, "interval": [0.0, 0.0], "p": 1.0}
    # One run has nothing to draw but the examples of its test set: another seed draws other examples
    other_draws = results.found("--task", "quaero-ner_emea", "--seed", "7")["scores"]["overall_f1"]["models"]["some/model"]
    assert other_draws["score"] == found["models"]["some/model"]["score"] and other_draws["interval"] != found["models"]["some/model"]["interval"]


def test_every_kind_of_task_has_its_intervals(results):
    """The scores of the table of each kind of task, from the predictions as its runs write them: the ones of an encoder, and the ones of a decoder with an answer that was not read."""
    drawn = random.Random(4)
    classes = [drawn.randrange(4) for _ in range(40)]
    results.write("classes", classes, [value if drawn.random() > 0.3 else drawn.randrange(4) for value in classes], task="cas-cls")
    vectors = [[float(drawn.random() > 0.6) for _ in range(5)] for _ in range(40)]
    results.write("vectors", vectors, [[value if drawn.random() > 0.2 else 1.0 - value for value in vector] for vector in vectors], task="morfitt-cls")
    letters = ["".join(sorted(drawn.sample("abcde", drawn.randint(1, 3)))) for _ in range(40)]
    results.write("letters", letters, [value if drawn.random() > 0.4 else "a" for value in letters], task="frenchmedmcqa-mcqa")
    pairs = [drawn.choice([0.0, 1.0, 2.5, 4.0, 5.0]) for _ in range(40)]
    results.write("pairs", pairs, [value + drawn.uniform(-1, 1) for value in pairs], task="clister-regr")
    names = [drawn.choice(["fever", "cough", "pain"]) for _ in range(40)]
    answers = [value if drawn.random() > 0.3 else None for value in names]
    results.write("decoder", names, answers, task="diamed-cls", model="some/decoder", architecture="decoder", method="zero_shot", prompt="default", prompt_digest="0123456789abcdef")

    # Questions that have one right answer, as an encoder answers them: one letter
    one = [drawn.choice("abcde") for _ in range(40)]
    results.write("one", one, [value if drawn.random() > 0.4 else "a" for value in one], task="medexpqa-mcqa")

    expected = {"cas-cls": ["weighted_f1"], "morfitt-cls": ["weighted_f1"], "frenchmedmcqa-mcqa": ["hamming_score", "exact_match"], "clister-regr": ["edrm", "spearman_correlation_coef"],
                "medexpqa-mcqa": ["accuracy"]}
    for task, scores in expected.items():
        found = results.found("--task", task, "--samples", "100")
        assert list(found["scores"]) == scores
        for score in scores:
            model = found["scores"][score]["models"]["some/model"]
            assert model["interval"][0] < model["score"] < model["interval"][1], (task, score, model)
    # The runs of a decoder are named with what they did, as in the tables
    found = results.found("--task", "diamed-cls", "--samples", "100", "--models", "some/decoder [zero_shot]")
    model = found["scores"]["weighted_f1"]["models"]["some/decoder [zero_shot]"]
    assert model["score"] == pytest.approx(stored.scores("diamed-cls", None, names, answers)["weighted_f1"]) and model["interval"][0] < model["score"] < model["interval"][1]


def test_intervals_of_the_main_score_that_a_file_gives_to_a_task(results):
    """`main_metric`, in `config.yaml` or in the YAML file of a task: the tool gives the interval of this score, and `--score` those of any score that a task may have as its main one."""
    drawn = random.Random(7)
    sentences = sentences_of(60)
    results.write("first", sentences, with_errors(sentences, 0.3, 1), seed=0)
    results.write("second", sentences, with_errors(sentences, 0.3, 2), seed=1)
    classes = [drawn.randrange(3) for _ in range(60)]
    results.write("classes", classes, [value if drawn.random() > 0.3 else drawn.randrange(3) for value in classes], task="cas-cls")

    assert list(results.found("--task", "quaero-ner_emea", "--samples", "50")["scores"]) == ["overall_f1"]
    assert list(results.found("--task", "cas-cls", "--samples", "50")["scores"]) == ["weighted_f1"]
    # `config.yaml` gives it to the tasks that have this score
    (results.repository / "config.yaml").write_text("main_metric: overall_recall\n")
    found = results.found("--task", "quaero-ner_emea", "--samples", "50")
    assert list(found["scores"]) == ["overall_recall"] and list(results.found("--task", "cas-cls", "--samples", "50")["scores"]) == ["weighted_f1"]
    # The score of the model is the average of the ones of its runs, as its task computes them
    of_the_runs = [seqeval.scores(sentences, with_errors(sentences, 0.3, seed))["overall_recall"] for seed in (1, 2)]
    model = found["scores"]["overall_recall"]["models"]["some/model"]
    assert model["score"] == pytest.approx(sum(of_the_runs) / 2) and model["interval"][0] < model["score"] < model["interval"][1]
    # The YAML file of the task gives the one of this task
    (results.repository / "recipes" / "fr" / "cas" / "yaml" / "cls.yaml").write_text("task: cas-cls\nmain_metric: accuracy\n")
    found = results.found("--task", "cas-cls", "--samples", "50")
    assert list(found["scores"]) == ["accuracy"]
    predicted = json.loads((results.repository / "runs" / "cas-cls" / "classes.json").read_text())["predictions"]["system_predictions"]
    assert found["scores"]["accuracy"]["models"]["some/model"]["score"] == pytest.approx(sum(one == other for one, other in zip(classes, predicted)) / 60)

    # `--score` names any of them, whatever the files say: what is counted sentence by sentence is the score of the task
    found = results.found("--task", "quaero-ner_emea", "--samples", "50", "--score", "overall_precision", "overall_recall", "overall_f1", "overall_accuracy")
    assert list(found["scores"]) == ["overall_precision", "overall_recall", "overall_f1", "overall_accuracy"]
    for score in found["scores"]:
        of_the_runs = [seqeval.scores(sentences, with_errors(sentences, 0.3, seed))[score] for seed in (1, 2)]
        assert found["scores"][score]["models"]["some/model"]["score"] == pytest.approx(sum(of_the_runs) / 2), score
    assert list(results.found("--task", "cas-cls", "--samples", "50", "--score", "macro_f1", "accuracy")["scores"]) == ["macro_f1", "accuracy"]
    completed = results.run("--task", "cas-cls", "--score", "overall_f1")
    assert completed.returncode == 1 and completed.stderr == "overall_f1: not a score of cas-cls. Its scores are: macro_f1, weighted_f1, accuracy\n"
    # A score that the YAML file of a task gives and that the task does not have
    (results.repository / "recipes" / "fr" / "cas" / "yaml" / "cls.yaml").write_text("task: cas-cls\nmain_metric: edrm\n")
    completed = results.run("--task", "cas-cls")
    assert completed.returncode == 1 and completed.stderr.startswith("`main_metric`: 'edrm' is not a score of cas-cls, in ") and "Traceback" not in completed.stderr


def test_precision_and_recall_of_the_entities_are_the_sums_of_what_each_sentence_counts_for():
    """The precision and the recall of the entities of a draw, from what each sentence counts for: the ones that `seqeval` computes on the sentences that are drawn."""
    sentences = sentences_of(40, seed=3)
    predicted = with_errors(sentences, 0.4, 5)
    drawn = np.random.default_rng(3)
    for score in ("overall_precision", "overall_recall"):
        function = tool.score_of_a_draw("quaero-ner_emea", score, sentences, predicted)
        for _ in range(5):
            indices = drawn.integers(0, len(sentences), size=len(sentences))
            expected = seqeval.scores([sentences[index] for index in indices], [predicted[index] for index in indices])[score]
            assert function(indices) == pytest.approx(expected), score
    # No entity is predicted, or none is expected: the score is 0, as the one of a run
    nothing = [["O", "O"], ["O"]]
    everything = np.arange(2)
    assert tool.score_of_a_draw("quaero-ner_emea", "overall_precision", [["B-DISO", "O"], ["O"]], nothing)(everything) == 0.0
    assert tool.score_of_a_draw("quaero-ner_emea", "overall_recall", nothing, [["B-DISO", "O"], ["O"]])(everything) == 0.0


def test_runs_that_are_tries_or_parts_of_the_training_set_are_left_out(results):
    """The runs on the whole sets of the corpus are the ones of the tables: a part of the training set, or a number of examples, is another thing."""
    references = [["B-DISO", "O"]] * 10
    results.write("whole", references, references, seed=0)
    results.write("part", references, [["O", "O"]] * 10, seed=1, train_ratio=0.5)
    results.write("try", references[:3], [["O", "O"]] * 3, seed=2, max_test_samples=3)
    assert results.found("--task", "quaero-ner_emea")["scores"]["overall_f1"]["models"]["some/model"] == {"runs": 1, "score": 1.0, "interval": [1.0, 1.0]}


def test_runs_that_were_not_trained_in_the_same_way_are_not_one_score(results):
    """The runs of a model that the tables do not average are not drawn together: the tool stops as the one that collects the scores does, unless it is told what they may differ on."""
    references = sentences_of(20)
    results.write("first", references, references, seed=0)
    results.write("second", references, with_errors(references, 0.5, 2), seed=1)
    # Two models are not one score: they do not have to be trained in the same way
    results.write("other", references, references, model="another/model", epochs=3)
    found = results.found("--task", "quaero-ner_emea", "--models", "some/model", "another/model", "--samples", "20")
    assert [model["runs"] for model in found["scores"]["overall_f1"]["models"].values()] == [2, 1]

    # A third run of the model, with fewer epochs than the two other ones
    results.write("third", references, with_errors(references, 0.5, 3), seed=2, epochs=3)
    completed = results.run("--task", "quaero-ner_emea", "--json", "refused.json")
    assert completed.returncode == 1 and completed.stdout == "" and "Traceback" not in completed.stderr
    assert completed.stderr == (
        "some/model | quaero-ner_emea | 1.0 of the training set\n"
        "    epochs\n"
        "        10: 2 run(s)\n            runs/quaero-ner_emea/first.json\n            runs/quaero-ner_emea/second.json\n"
        "        3: 1 run(s)\n            runs/quaero-ner_emea/third.json\n"
        "\n"
        "1 set(s) of runs cannot be averaged: their runs were not trained in the same way.\n"
        "Nothing was written. Move the runs that should not be averaged out of the `runs/` directories,\n"
        "or accept these differences with: --ignore epochs\n")
    assert not (results.elsewhere / "refused.json").exists()
    # The other model, whose run is not one of them, has its interval: the models that are asked for are the ones that are looked at
    assert list(results.found("--task", "quaero-ner_emea", "--models", "another/model", "--samples", "20")["scores"]["overall_f1"]["models"]) == ["another/model"]
    assert results.run("--task", "quaero-ner_emea", "--models", "another/model", "some/model", "--samples", "20").returncode == 1
    # What the runs may differ on, when it is said: the three runs are the ones of the model
    found = results.found("--task", "quaero-ner_emea", "--samples", "20", "--ignore", "epochs")
    assert found["scores"]["overall_f1"]["models"]["some/model"]["runs"] == 3


def test_what_cannot_be_drawn_is_said(results):
    """A task, a score or a model that is not there, and runs that are not the ones of one test set: a message, and nothing else."""
    def refused(*options):
        completed = results.run(*options)
        assert completed.returncode == 1 and completed.stdout == "" and "Traceback" not in completed.stderr
        return completed.stderr.strip()

    assert refused("--task", "cas-something").startswith("cas-something is not a task of the benchmark. Its tasks are: cas-cls, ")
    assert refused("--task", "e3c-ner_clinical@de").strip().endswith("as e3c-ner_clinical@en: e3c-ner_clinical is in fr, eu, en, it, es")
    assert refused("--task", "quaero-ner_emea") == "No run of quaero-ner_emea on the whole sets of its corpus: nothing to draw again."
    references = sentences_of(20)
    results.write("first", references, references, model="some/model")
    results.write("zero", references, references, model="some/decoder", architecture="decoder", method="zero_shot", prompt="default", prompt_digest="0123456789abcdef")
    results.write("few", references, references, model="some/decoder", architecture="decoder", method="few_shot", shots=5, prompt="default", prompt_digest="0123456789abcdef")
    have = 'The models that have runs of this task on the whole sets of its corpus: "some/decoder [few_shot 5]", "some/decoder [zero_shot]", some/model.'
    assert refused("--task", "quaero-ner_emea", "--models", "another/model") == f"No run of quaero-ner_emea for another/model. {have}"
    assert refused("--task", "quaero-ner_emea", "--models", "some/decoder") == (
        f"The runs of some/decoder for quaero-ner_emea did several things with it: name one of them. {have}")
    assert refused("--task", "quaero-ner_emea", "--models", "some/model", "some/model") == "some/model is given twice: a model is compared with another one."
    assert refused("--task", "quaero-ner_emea", "--score", "macro_f1") == "macro_f1: not a score of quaero-ner_emea. Its scores are: overall_f1, overall_accuracy, overall_precision, overall_recall"
    # The two things that a decoder did are two columns of the tables: they are compared as two models
    assert results.found("--task", "quaero-ner_emea", "--models", "some/decoder [zero_shot]", "some/decoder [few_shot 5]", "--samples", "20")["scores"]["overall_f1"]["differences_with"] == "some/decoder [zero_shot]"

    # Runs that did not predict the same examples are not runs on one test set
    results.write("other_examples", references[:19], references[:19], model="another/model")
    said = refused("--task", "quaero-ner_emea", "--models", "some/model", "another/model")
    assert said.startswith("The runs of another/model and the ones of some/model did not predict the same examples: ") and said.endswith("Their scores are not the ones of one test set.")
    results.write("second", references[:19], references[:19], model="some/model", seed=1)
    said = refused("--task", "quaero-ner_emea", "--models", "some/model")
    assert said.startswith("The runs of some/model did not predict the same examples: ") and said.endswith("They are not runs on one test set.")
    # Results that have no predictions, as the ones that were written by hand for another tool
    (results.repository / "runs" / "quaero-ner_emea" / "second.json").write_text(json.dumps({"hyperparameters": {"task": "quaero-ner_emea", "model": "some/model", "seed": 1, "epochs": 10}, "metrics": {}}))
    assert "second.json does not have the predictions of its run (identifiers): its scores cannot be computed again." in refused("--task", "quaero-ner_emea", "--models", "some/model")

    # What the options cannot be
    for options, said in ((("--samples", "0"), "--samples 0: the examples are drawn at least once"), (("--confidence", "100"), "--confidence 100: a percentage, between 0 and 100"),
                          (("--seed", "-1"), "--seed -1: a seed is at least 0")):
        completed = results.run("--task", "quaero-ner_emea", *options)
        assert completed.returncode == 2 and said in completed.stderr


def test_how_often_a_draw_is_as_far_as_the_difference():
    """`p`: the draws that are as far from the difference that is observed as it is from zero, with one more for the sample itself."""
    differences = np.array([0.1, 0.2, 0.3, 0.4, -0.1])
    # Around 0.2, the draws that are at 0.2 or more from it: 0.4 and -0.1
    assert tool.p_value(differences, 0.2) == pytest.approx(3 / 6)
    # No difference: every draw is as far from it as it is from zero
    assert tool.p_value(differences, 0.0) == 1.0
    # A difference that no draw is as far from: the draws are all on its side of zero
    assert tool.p_value(np.abs(differences), 5.0) == pytest.approx(1 / 6) == tool.p_value(-np.abs(differences), -5.0)
    # One draw is on the other side of zero
    assert tool.p_value(differences, 5.0) == pytest.approx(2 / 6)
    assert tool.interval(np.arange(101.0), 90) == (5.0, 95.0) and tool.interval(np.array([3.0]), 95) == (3.0, 3.0)


def test_name_of_a_model_alone_is_the_one_of_its_runs_of_the_task():
    """The evaluations of a model that was trained for another task are gathered under a name of their own: the name of the model alone gives its runs of the task."""
    gathered = {"some/model": [1], "some/model [trained on cas-pos]": [2], "another/model [zero_shot]": [3], "another/model [few_shot 5]": [4], "writer/model [lora]": [5]}
    assert tool.chosen(["some/model"], gathered, "essai-pos") == ["some/model"]
    # The two are compared when both are named, each by its whole name
    assert tool.chosen(["some/model [trained on cas-pos]", "some/model"], gathered, "essai-pos") == ["some/model [trained on cas-pos]", "some/model"]
    assert tool.chosen(["Some/Model", "writer/model"], gathered, "essai-pos") == ["some/model", "writer/model [lora]"]
    # A model whose runs did several things, and none under its name alone, is still to name whole
    with pytest.raises(tool.IntervalError, match="^The runs of another/model for essai-pos did several things with it: name one of them"):
        tool.chosen(["another/model"], gathered, "essai-pos")
    # A model that has no run of the task and one evaluation on it: its name gives what it has
    assert tool.chosen(["some/model"], {"some/model [trained on cas-pos]": [2]}, "essai-pos") == ["some/model [trained on cas-pos]"]
    with pytest.raises(tool.IntervalError, match="^No run of essai-pos for some/model \\[trained on cas-cls\\]"):
        tool.chosen(["some/model [trained on cas-cls]"], gathered, "essai-pos")
    # The runs of a decoder that did one thing with it, and its evaluations after the runs of another task: its name alone gives its runs of the task
    of_a_decoder = {"writer/model [few_shot 5]": [1], "writer/model [few_shot 5, trained on cas-cls]": [2], "writer/model [lora, trained on cas-cls]": [3]}
    assert tool.chosen(["writer/model"], of_a_decoder, "essai-cls") == ["writer/model [few_shot 5]"]
    assert tool.chosen(["writer/model", "writer/model [few_shot 5, trained on cas-cls]"], of_a_decoder, "essai-cls") == ["writer/model [few_shot 5]", "writer/model [few_shot 5, trained on cas-cls]"]
    # Its evaluations alone, when there are several: one is to name whole
    with pytest.raises(tool.IntervalError, match="^The runs of writer/model for essai-cls did several things with it: name one of them"):
        tool.chosen(["writer/model"], {name: runs for name, runs in of_a_decoder.items() if "trained on" in name}, "essai-cls")

    # The runs that another optimizer than AdamW trained are asked for whole too: the name of a model alone is the one of its runs with AdamW
    with_muon = {"some/model": [1], "some/model [muon]": [2], "writer/model [lora]": [3], "writer/model [lora, muon]": [4], "writer/model [lora, muon, trained on cas-cls]": [5]}
    assert tool.chosen(["some/model", "some/model [muon]"], with_muon, "essai-cls") == ["some/model", "some/model [muon]"]
    assert tool.chosen(["writer/model", "writer/model [lora, muon]"], with_muon, "essai-cls") == ["writer/model [lora]", "writer/model [lora, muon]"]
    # A model that has no other runs of the task is given by its name, as one that only has evaluations
    assert tool.chosen(["writer/model"], {"writer/model [lora, muon]": [4]}, "essai-cls") == ["writer/model [lora, muon]"]
