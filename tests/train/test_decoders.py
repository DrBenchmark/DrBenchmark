"""End-to-end tests of the runs of a decoder: each task that has prompts is answered by a small decoder, on synthetic data.

The script of a task is started as the command that trains starts it. The small decoder always writes
the same token: what a run reads in its answers, and the scores that it computes, are known.
"""

import json
from pathlib import Path
import math
import os
import shutil

import pytest

import conftest
import synthetic
from helpers import ALL_TASKS, RECIPES, REPO, Task, close, copy_package, load_module, python_m, read_json, run_command, run_tool

from drbenchmark.model import decoders
from drbenchmark.model.decoders import prompts

pytestmark = pytest.mark.e2e

N_TEST = synthetic.SPLIT_SIZES["test"]
# What says that a model which `models.yaml` does not have is a decoder
DECODER = ("--architecture", "decoder")
# The tasks of the benchmark that have prompts for a decoder
WITH_PROMPTS = [task for task in ALL_TASKS if (RECIPES / task.recipe / "prompts" / task.config_path.name).is_file()]


def defined(task):
    """The task that the script of a task of the benchmark creates."""
    return load_module("drbenchmark_run_of_a_decoder_" + task.name.replace("-", "_"), task.scripts_dir / task.script).TASK


def references_of(task, synthetic_data):
    """What a model should predict for each example of the test set of a task, and the names of its classes."""
    script = defined(task)
    labels = script.label_names(synthetic.dataset_of(task.recipe, task.subset))
    test = synthetic.test_set(synthetic_data, task.recipe, task.subset)
    return [script.reference(example, labels, test.features) for example in test], labels


@pytest.fixture(scope="session")
def decoder_of(tmp_path_factory):
    """A small decoder that always writes `answer`, with or without a chat template: its directory."""
    built = {}

    def build(answer, chat_template=conftest.CHAT_TEMPLATE):
        if (answer, chat_template) not in built:
            path = tmp_path_factory.mktemp("decoder")
            conftest.build_tiny_decoder(path, answer=answer, chat_template=chat_template)
            built[answer, chat_template] = path
        return built[answer, chat_template]

    return build


# What a chat template adds after what begins an answer: thoughts that are ended at once for a model that is asked for its answer alone, as the one of Qwen3
ENDS_THE_THOUGHTS = "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}"
# And what one adds when it begins the thoughts of its model itself, once it is told that the model may think
BEGINS_THE_THOUGHTS = "{% if enable_thinking %}<think>\n{% endif %}"


def test_decoder_that_writes_no_thought_answers_as_without_tokens_to_think_with(run_recipe, tiny_decoder, decoder_of):
    """`--thinking`: another run than the one that asks for the answers alone. A model that begins no thought writes the same answers, and the run keeps no thought."""
    alone = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER)
    run = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--thinking", "6")
    result, hyperparameters = run.result, run.result["hyperparameters"]
    assert hyperparameters["thinking"] == 6 and alone.result["hyperparameters"]["thinking"] is None and run.run_files[0].name != alone.run_files[0].name
    assert result["answers"]["texts"] == alone.result["answers"]["texts"] and result["metrics"] == alone.result["metrics"]
    assert result["answers"]["thoughts"] == [None] * N_TEST and result["answers"]["thoughts_ended_for_the_model"] == 0
    assert "thoughts" not in alone.result["answers"] and "thoughts_ended_for_the_model" not in alone.result["answers"]
    assert result["predictions"] == alone.result["predictions"] and (result["answers"]["unread"], result["answers"]["too_long"]) == (0, 0)
    # The run says what it gives to its model, and nothing of thoughts that were ended for it
    printed = run.log.splitlines()
    file = prompts.find(Task("frenchmedmcqa-mcqa").config_path).file
    assert f"Zero-shot: {N_TEST} examples of the test set, prompt `default` of {file}, after at most 6 tokens of thoughts" in printed
    assert f"Zero-shot: {N_TEST} examples of the test set, prompt `default` of {file}" in alone.log.splitlines() and "thoughts" not in alone.log
    assert "did not end within" not in run.log
    # With examples, each of them is shown before the model thinks
    shown = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--shots", "2", "--thinking", "6")
    assert shown.result["answers"]["thoughts"] == [None] * N_TEST and shown.result["hyperparameters"]["shots"] == 2
    assert shown.log.count(", after at most 6 tokens of thoughts") == 1
    # A model whose answers depend on what it reads, with fewer tokens to think with than an answer has, and with more: the same answers, token for token
    drawn = decoder_of(None)
    alone = run_recipe("frenchmedmcqa-mcqa", drawn, *DECODER)
    for tokens in ("6", "40"):
        run = run_recipe("frenchmedmcqa-mcqa", drawn, *DECODER, "--thinking", tokens)
        assert run.result["answers"]["texts"] == alone.result["answers"]["texts"] and run.result["answers"]["thoughts"] == [None] * N_TEST, tokens
        assert run.result["metrics"] == alone.result["metrics"] and run.result["answers"]["thoughts_ended_for_the_model"] == 0, tokens


def test_thoughts_that_a_decoder_does_not_end_are_ended_for_it(run_recipe, decoder_of):
    """A model that only writes the mark that begins its thoughts never ends them: they are ended for it within the tokens that it is given, the run says so, and its answers are not read."""
    run = run_recipe("frenchmedmcqa-mcqa", decoder_of("<think>"), *DECODER, "--thinking", "5")
    result = run.result
    assert result["answers"]["thoughts"] == ["<think>" * 5] * N_TEST and result["answers"]["thoughts_ended_for_the_model"] == N_TEST
    # After its thoughts, the model goes on with the tokens of an answer, which are thoughts again: nothing of them is an answer
    assert result["answers"]["texts"] == ["<think>" * 32] * N_TEST and result["answers"]["unread"] == N_TEST
    assert result["predictions"]["system_predictions"] == [None] * N_TEST
    assert (f"{N_TEST} of the {N_TEST} examples have thoughts that the model did not end within their tokens, 5 at most: they were ended for it, and it answered "
            "after them. `--thinking` gives them more tokens, and a prompt that is long for the model leaves them fewer.") in run.log
    assert f"Answers that could not be read: {N_TEST} of {N_TEST}" in run.log.splitlines()
    # Asked for its answer alone, the same model writes the thoughts in the tokens of its answer: no answer either, and nothing that was ended for it
    alone = run_recipe("frenchmedmcqa-mcqa", decoder_of("<think>"), *DECODER)
    assert alone.result["answers"]["texts"] == ["<think>" * 32] * N_TEST and alone.result["answers"]["unread"] == N_TEST and "thoughts" not in alone.result["answers"]


def test_decoder_is_stopped_once_it_has_ended_its_thoughts(run_recipe, decoder_of):
    """A model that writes the mark which ends its thoughts is stopped there, then asked for its answer: what it wrote before is its thoughts, also when nothing began them."""
    run = run_recipe("frenchmedmcqa-mcqa", decoder_of("</think>"), *DECODER, "--thinking", "6")
    result = run.result
    # One token of thoughts, and neither the six that they were given nor the ones of an answer: the model was stopped while it wrote
    assert result["answers"]["thoughts"] == ["</think>"] * N_TEST and result["answers"]["thoughts_ended_for_the_model"] == 0
    assert result["answers"]["texts"] == ["</think>" * 32] * N_TEST and "did not end within" not in run.log


def test_template_that_begins_the_thoughts_is_told_that_its_model_may_think(run_recipe, decoder_of):
    """A chat template that begins the thoughts of its model once it is told that the model may think: what the model of a run with tokens to think with writes first is its thoughts."""
    import conftest

    model = decoder_of("A", conftest.CHAT_TEMPLATE + BEGINS_THE_THOUGHTS)
    alone, run = run_recipe("frenchmedmcqa-mcqa", model, *DECODER), run_recipe("frenchmedmcqa-mcqa", model, *DECODER, "--thinking", "4")
    # The model writes `A` whatever it reads. With tokens to think with, its first four are thoughts that it does not end, which its template began
    assert run.result["answers"]["thoughts"] == ["AAAA"] * N_TEST and run.result["answers"]["thoughts_ended_for_the_model"] == N_TEST
    assert run.result["answers"]["texts"] == ["A" * 32] * N_TEST
    # Asked for its answer alone, it reads no thought to continue, and writes none
    assert alone.result["answers"]["texts"] == ["A" * 32] * N_TEST and "thoughts" not in alone.result["answers"]


def test_decoder_whose_template_knows_its_thoughts_is_asked_to_think(run_recipe, decoder_of):
    """The chat template of a model is told that the model may think: the model of the run reads what its template writes for a model that thinks, and answers after its thoughts."""
    import conftest

    model = decoder_of("A", conftest.CHAT_TEMPLATE + ENDS_THE_THOUGHTS)
    alone, run = run_recipe("frenchmedmcqa-mcqa", model, *DECODER), run_recipe("frenchmedmcqa-mcqa", model, *DECODER, "--thinking", "4")
    # The model writes `A` whatever it reads: its answers are the same, and it wrote no thought
    assert run.result["answers"]["texts"] == alone.result["answers"]["texts"] == ["A" * 32] * N_TEST
    assert run.result["answers"]["thoughts"] == [None] * N_TEST and run.result["metrics"] == alone.result["metrics"]
    assert run.run_files[0].name != alone.run_files[0].name


def test_decoder_that_continues_a_text_is_not_asked_to_think(run_recipe, decoder_of):
    """A model without a chat template continues the text that it is given: nothing asks it to think, and the run stops before it asks anything."""
    model = decoder_of("A", None)
    run = run_recipe("frenchmedmcqa-mcqa", model, *DECODER, "--thinking", "64")
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    assert run.log.strip().splitlines()[-1] == (f"`--thinking 64`: {model} has no chat template, and continues the text that it is given. "
                                                "A model is asked to think before its answer by its chat template.")
    assert run_recipe("frenchmedmcqa-mcqa", model, *DECODER).returncode == 0


def test_run_of_a_decoder_shows_the_main_score_of_its_task_first(run_recipe, tiny_decoder):
    """`--main_metric`: the scores that a decoder gets on the test set are the ones of the task, and start with its main score. `--selection_metric` is for a run that trains."""
    run, of_the_task = run_recipe("cas-cls", tiny_decoder, *DECODER, "--main_metric", "accuracy"), run_recipe("cas-cls", tiny_decoder, *DECODER)
    assert run.run_files[0].name == of_the_task.run_files[0].name and run.result["hyperparameters"]["main_metric"] == "accuracy"
    printed = run.log.splitlines()
    first = next(index for index, line in enumerate(printed) if line.startswith("Test set: "))
    assert [line.split()[0] for line in printed[first + 1:first + 4]] == ["accuracy", "macro", "weighted"]
    assert float(printed[first + 1].split()[-1]) == pytest.approx(run.result["metrics"]["accuracy"], abs=1e-4)
    refused = run_recipe("cas-cls", tiny_decoder, *DECODER, "--selection_metric", "loss")
    assert refused.returncode == 1 and refused.run_files == []
    assert refused.log.strip().splitlines()[-1] == "`--selection_metric loss`: a `zero_shot` run trains nothing, and has no model to choose among the ones of its epochs."


@pytest.mark.parametrize("task", WITH_PROMPTS, ids=lambda task: task.name)
def test_decoder_answers_a_task(task, run_recipe, tiny_decoder, synthetic_data):
    """A decoder is asked the prompt of the task for each example of the test set: its answers are read, scored and written."""
    run = run_recipe(task.name, tiny_decoder, *DECODER)
    result = run.result
    hyperparameters = result["hyperparameters"]
    assert run.run_files[0].name.startswith(f"DrBenchmark-{task.name}-")
    assert (hyperparameters["task"], hyperparameters["subset"], hyperparameters["model"]) == (task.name, task.subset, str(tiny_decoder))
    assert (hyperparameters["architecture"], hyperparameters["method"], hyperparameters["shots"]) == ("decoder", "zero_shot", None)
    # It is shown no example of the training set
    assert "shots" not in result
    # Nothing is trained: the run has no value of a training, keeps no model and chose no checkpoint
    assert [hyperparameters[name] for name in ("epochs", "batch_size", "learning_rate", "weight_decay", "train_ratio", "max_position_embeddings")] == [None] * 6
    assert result["model_name"] is None and result["validation"] is None and "trainer_state" not in result
    assert not (run.directory / "models").exists()
    assert result["hardware"]["device"] in ("cpu", "cuda", "mps") and result["hardware"]["processes"] == 1 and result["hardware"]["dtype"] == "float32"
    assert result["sources"]["model"] == {"name": str(tiny_decoder), "revision": None} and result["sources"]["corpus"]["corpus"] == task.recipe

    # The prompt of the run: the first one of the file of the task, with its texts
    prompt = prompts.find(task.config_path)
    assert (hyperparameters["prompt"], hyperparameters["prompt_digest"]) == ("default", prompt.digest)
    assert result["prompt"] == {**prompt.described(), "chat_template": True}
    # The file of the prompt is written from the root of the repository, as the YAML file of the task: the results do not say where the repository is
    assert result["prompt"]["file"] == hyperparameters["prompt_file"] == f"recipes/fr/{task.recipe}/prompts/{task.config_path.name}"
    assert hyperparameters["config"] == f"recipes/fr/{task.recipe}/yaml/{task.config_path.name}"

    # What the model wrote for each example, as it wrote it: the same token, as many times as it may generate. The answer of a
    # sentence whose words are labelled may have as many tokens as its words need
    predictions, answers = result["predictions"], result["answers"]
    script, test = defined(task), synthetic.test_set(synthetic_data, task.recipe, task.subset)
    assert answers["texts"] == ["A" * decoders.max_new_tokens(script, prompt, example) for example in test] and answers["too_long"] == 0
    assert {len(text) for text in answers["texts"]} == ({12 * len(example["tokens"]) for example in test} if script.word_labels else {32})
    references, labels = references_of(task, synthetic_data)
    assert predictions["identifiers"] == list(test[script.id_column])
    # What should be predicted, as a run of the task writes it: several classes are 0 or 1 for each class
    assert predictions["real_labels"] == [decoders.in_results(script, reference, labels) for reference in references]
    assert all(isinstance(reference, list) and set(reference) <= {0.0, 1.0} for reference in predictions["real_labels"]) == (script.decoder == "multi_label_classification")
    # `A` is the first answer of a question, and neither the name of a class, nor a score, nor a word with its label
    expected = ["a" if "a" in getattr(script, "letters", ()) else None] * N_TEST
    assert predictions["system_predictions"] == expected and answers["unread"] == expected.count(None)
    assert close(result["metrics"], script.metrics(references, expected, labels))

    # What the run shows: what it asks, then the scores of its test set, as a run that trains
    printed = run.log.splitlines()
    assert f"Zero-shot: {N_TEST} examples of the test set, prompt `default` of {prompt.file}" in printed
    # The scores that are kept of the task, one on each line: two of them, or the accuracy alone for the questions that have one right answer
    from drbenchmark.metrics import registry

    shown = len(registry.scores_of(task.name, result["metrics"]))
    assert shown == (1 if registry.one_answer(task.name) else 2)
    scores = printed.index(f"Test set: {N_TEST} examples")
    assert printed[scores + 1 + shown:scores + 3 + shown] == [f"Answers that could not be read: {expected.count(None)} of {N_TEST}", f"Results: runs/{run.run_files[0].name}"]
    assert "Training: " not in run.log and "Traceback" not in run.log


@pytest.mark.parametrize("task_name, answer", [("cas-cls", "neutral "), ("parhaf-cls", "CARDIOLOGIE\n"), ("frbmedqa-mcqa", "1 "), ("deft2020-cls", "3. "), ("mediqal-mcqa_mcqm", "E")])
def test_answers_are_read_as_the_predictions_of_the_task(task_name, answer, run_recipe, decoder_of, synthetic_data):
    """The name of a class, the number of a candidate or the letter of an answer: what the model writes is the prediction of every example."""
    task = Task(task_name)
    result = run_recipe(task_name, decoder_of(answer), *DECODER).result
    references, labels = references_of(task, synthetic_data)
    predicted = answer.lower() if task_name.startswith("mediqal") else answer.strip(" .\n")
    assert result["predictions"]["system_predictions"] == [predicted] * N_TEST and result["answers"]["unread"] == 0
    assert result["answers"]["texts"] == [answer * 32] * N_TEST
    assert close(result["metrics"], defined(task).metrics(references, [predicted] * N_TEST, labels))
    # Some examples have this class, or this answer: the scores are not the ones of a model that is always wrong
    assert predicted in references or any(predicted in reference for reference in references)
    assert all(value > 0 for value in (result["metrics"].get("accuracy"), result["metrics"].get("hamming_score")) if value is not None)


def test_decoder_that_names_two_answers_to_a_question_that_has_one_is_wrong_for_the_accuracy(run_recipe, decoder_of, synthetic_data):
    """A decoder writes the letters of its answers, and may write two where a question has one right answer: a wrong answer for the accuracy, the score of the task, and a part of the Hamming score."""
    from drbenchmark.metrics import registry

    task = Task("medexpqa-mcqa")
    run = run_recipe(task.name, decoder_of("A, B\n"), *DECODER)
    result, metrics = run.result, run.result["metrics"]
    references, labels = references_of(task, synthetic_data)
    assert result["predictions"]["system_predictions"] == ["ab"] * N_TEST and result["answers"]["unread"] == 0
    # No question is right: its answer is one letter
    assert list(metrics) == ["accuracy", "hamming_score", "exact_match"] and metrics["accuracy"] == metrics["exact_match"] == 0.0
    assert all(len(reference) == 1 for reference in references) and labels == ["a", "b", "c", "d", "e"]
    # The Hamming score counts half of each question whose right answer is one of the two letters
    named = sum(reference in "ab" for reference in references)
    assert 0 < named <= N_TEST and metrics["hamming_score"] == pytest.approx(named / 2 / N_TEST)
    # The accuracy is what is kept of the run, and what it shows
    assert registry.scores_of(task.name, metrics) == {"accuracy": 0.0}
    printed = run.log.splitlines()
    block = printed[printed.index(f"Test set: {N_TEST} examples"):]
    assert block[1].split() == ["accuracy", "0.0000"] and block[2:4] == [f"Answers that could not be read: 0 of {N_TEST}", f"Results: runs/{run.run_files[0].name}"]
    # A decoder that writes one letter is scored as an encoder is: the three scores of the questions are one number
    one = run_recipe(task.name, decoder_of("B\n"), *DECODER).result
    assert one["predictions"]["system_predictions"] == ["b"] * N_TEST
    right = sum(reference == "b" for reference in references) / N_TEST
    assert one["metrics"] == {"accuracy": pytest.approx(right), "hamming_score": pytest.approx(right), "exact_match": pytest.approx(right)}


@pytest.mark.parametrize("task_name, answer, predicted", [
    # The names of several classes, which the results have as 0 or 1 for each class of the task
    ("morfitt-cls", "virology, etiology\n", ["etiology", "virology"]),
    ("deft2021-cls", "tumeur\n", ["tumeur"]),
    # A score, on a line of its own
    ("clister-regr", "3\n", 3.0),
    ("deft2020-regr", "2,5\n", 2.5),
])
def test_answers_are_read_as_classes_and_as_scores(task_name, answer, predicted, run_recipe, decoder_of, synthetic_data):
    """Several classes for an example, or a similarity score for two sentences: the answer of the model is the prediction of every example."""
    task = Task(task_name)
    script = defined(task)
    result = run_recipe(task_name, decoder_of(answer), *DECODER).result
    references, labels = references_of(task, synthetic_data)
    assert result["answers"]["unread"] == 0 and result["answers"]["texts"] == [answer * 32] * N_TEST
    written = decoders.in_results(script, predicted, labels)
    assert result["predictions"]["system_predictions"] == [written] * N_TEST
    assert written == ([float(label in predicted) for label in labels] if isinstance(predicted, list) else predicted)
    assert close(result["metrics"], script.metrics(references, [predicted] * N_TEST, labels))
    # The scores that are kept of a run of the task are numbers: the tools read them
    from drbenchmark.metrics import registry

    assert all(isinstance(score, float) for score in registry.scores_of(task_name, result["metrics"]).values())


@pytest.mark.parametrize("task_name, label", [("cas-pos", "B-NOM"), ("quaero-ner_emea", "B-DISO"), ("essai-ner_neg", "B_scope_neg")])
def test_answers_are_read_as_the_labels_of_words(task_name, label, run_recipe, decoder_of, synthetic_data):
    """A label for each word of a sentence: the words that the model labels have its labels, wherever they are in the sentence, and the other ones are outside of everything."""
    task = Task(task_name)
    script = defined(task)
    result = run_recipe(task_name, decoder_of(f"patient {label}\n"), *DECODER).result
    references, labels = references_of(task, synthetic_data)
    test = synthetic.test_set(synthetic_data, task.recipe, task.subset)
    assert label in labels and all(example["tokens"].count("patient") <= 1 for example in test)
    # A sentence that does not have the word of the answer has no label that is read: its answer labels none of its words
    expected = [[label if word == "patient" else "O" for word in example["tokens"]] if "patient" in example["tokens"] else None for example in test]
    assert 0 < expected.count(None) < N_TEST
    assert result["predictions"]["system_predictions"] == expected and result["answers"]["unread"] == expected.count(None)
    assert result["predictions"]["real_labels"] == references
    assert [len(prediction) for prediction in expected if prediction is not None] == [len(reference) for reference, prediction in zip(references, expected) if prediction is not None]
    # The model wrote as many lines as its answer may have tokens: each one is the same word with its label
    assert result["answers"]["texts"] == [f"patient {label}\n" * 12 * len(example["tokens"]) for example in test]
    assert close(result["metrics"], script.metrics(references, expected, labels))
    assert result["metrics"]["overall_accuracy"] > 0


@pytest.mark.parametrize("task_name, options, method, shots", [
    ("frenchmedmcqa-mcqa", ("--method", "one_shot"), "one_shot", 1),
    ("frenchmedmcqa-mcqa", ("--shots", "3"), "few_shot", 3),
    ("cas-cls", ("--method", "few_shot"), "few_shot", 5),
    ("diamed-cls", ("--shots", "2"), "few_shot", 2),
])
def test_decoder_is_shown_examples_of_the_training_set(task_name, options, method, shots, run_recipe, tiny_decoder, synthetic_data):
    """A run that shows examples to its model says which ones, with their answers as the model read them: they are chosen with its seed."""
    from datasets import load_from_disk

    from drbenchmark.model.decoders import in_context

    task = Task(task_name)
    run = run_recipe(task_name, tiny_decoder, *DECODER, *options)
    result = run.result
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["method"], hyperparameters["shots"], hyperparameters["seed"]) == (method, shots, 0)
    script = defined(task)
    train = load_from_disk(str(synthetic.corpus_dir(synthetic_data, task.recipe, task.subset) / "dataset"))["train"]
    labels = script.label_names(synthetic.dataset_of(task.recipe, task.subset))
    shown = in_context.shown_to_the_model(script, prompts.find(task.config_path), train, shots, 0, labels)
    assert len(shown) == shots and result["shots"] == {"identifiers": [example["identifier"] for example in shown], "answers": [example["answer"] for example in shown]}
    # The answers of the examples, as the prompt of the task writes them: the letters of a question, the name of a class, the code of a chapter
    references = {example[script.id_column]: script.reference(example, labels, train.features) for example in train}
    for identifier, answer in zip(result["shots"]["identifiers"], result["shots"]["answers"]):
        expected = {"frenchmedmcqa-mcqa": ", ".join(references[identifier].upper()), "cas-cls": references[identifier], "diamed-cls": references[identifier].split()[0]}[task_name]
        assert answer == expected
    # The same prompt and the same test set as the run that shows none, which is another run
    without = run_recipe(task_name, tiny_decoder, *DECODER)
    assert result["prompt"] == without.result["prompt"] and result["predictions"]["identifiers"] == without.result["predictions"]["identifiers"]
    assert run.run_files[0].name != without.run_files[0].name
    title = "One-shot" if shots == 1 else "Few-shot"
    examples = f"each after {shots} example{'s' if shots > 1 else ''} of the training set"
    assert f"{title}: {N_TEST} examples of the test set, {examples}, prompt `default` of {prompts.find(task.config_path).file}" in run.log.splitlines()


@pytest.mark.parametrize("task_name", ["cas-cls", "quaero-ner_emea", "clister-regr", "morfitt-cls", "frenchmedmcqa-mcqa"])
def test_examples_that_a_run_shows_balance_the_classes(task_name, run_recipe, tiny_decoder, synthetic_data):
    """`--shot_selection balanced`: another run than the one that draws its examples, which shows the ones that balance what its kind of task counts."""
    from datasets import load_from_disk

    from drbenchmark.model.decoders import in_context, shots

    task = Task(task_name)
    run = run_recipe(task_name, tiny_decoder, *DECODER, "--shots", "4", "--shot_selection", "balanced")
    result = run.result
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["method"], hyperparameters["shots"], hyperparameters["shot_selection"], hyperparameters["shot_encoder"]) == ("few_shot", 4, "balanced", None)
    script = defined(task)
    train = load_from_disk(str(synthetic.corpus_dir(synthetic_data, task.recipe, task.subset) / "dataset"))["train"]
    labels = script.label_names(synthetic.dataset_of(task.recipe, task.subset))
    shown = in_context.shown_to_the_model(script, prompts.find(task.config_path), train, 4, 0, labels, "balanced")
    assert len(shown) == 4 and result["shots"] == {"identifiers": [example["identifier"] for example in shown], "answers": [example["answer"] for example in shown]}
    # The run that draws its examples is another run, which says nothing of how it chooses them: it has the name that it had
    drawn = run_recipe(task_name, tiny_decoder, *DECODER, "--shots", "4")
    assert (drawn.result["hyperparameters"]["shot_selection"], drawn.result["hyperparameters"]["shot_encoder"]) == (None, None)
    named = run_recipe(task_name, tiny_decoder, *DECODER, "--shots", "4", "--shot_selection", "random")
    assert run.run_files[0].name != drawn.run_files[0].name == named.run_files[0].name and named.result["shots"] == drawn.result["shots"]
    said = f"Few-shot: {N_TEST} examples of the test set, each after 4 examples of the training set"
    file = prompts.find(task.config_path).file
    assert f"{said} that balance its classes, prompt `default` of {file}" in run.log.splitlines() and f"{said}, prompt `default` of {file}" in drawn.log.splitlines()

    # No class has two examples more than another one that still had some to give
    references = {example[script.id_column]: script.reference(example, labels, train.features) for example in train}
    counts = {}
    for identifier in result["shots"]["identifiers"]:
        for name in shots.classes_of(script, references[identifier]):
            counts[name] = counts.get(name, 0) + 1
    of_the_training_set = {name for reference in references.values() for name in shots.classes_of(script, reference)}
    if task_name in ("cas-cls", "frenchmedmcqa-mcqa", "clister-regr"):
        # One class for each example: the four examples are the ones of as many classes as the training set has, up to four
        assert len(counts) == min(4, len(of_the_training_set)) and max(counts.values()) - min(counts.values()) <= 1
    else:
        assert len(counts) >= min(4, len(of_the_training_set)) - 1


def test_examples_that_a_run_shows_are_the_closest_ones_for_an_encoder(run_recipe, tiny_decoder, tiny_bert, synthetic_data):
    """`--shot_selection semantic`: each example of the test set is shown the examples of the training set that an encoder finds the closest to it."""
    from types import SimpleNamespace as Arguments

    from datasets import load_from_disk

    from drbenchmark.model.decoders import in_context

    task = Task("cas-cls")
    # On the CPU, as the examples that this test looks for: the numbers of the GPU of a Mac are not the same to their last digit
    options = (*DECODER, "--shots", "2", "--shot_selection", "semantic", "--shot_encoder", str(tiny_bert), "--devices", "cpu")
    run = run_recipe("cas-cls", tiny_decoder, *options)
    result = run.result
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["method"], hyperparameters["shots"], hyperparameters["shot_selection"]) == ("few_shot", 2, "semantic")
    encoder = hyperparameters["shot_encoder"]
    assert os.path.samefile(encoder, tiny_bert)

    script = defined(task)
    dataset = load_from_disk(str(synthetic.corpus_dir(synthetic_data, task.recipe, task.subset) / "dataset"))
    labels = script.label_names(synthetic.dataset_of(task.recipe, task.subset))
    of_each, described = in_context.shown_to_each(
        script, prompts.find(task.config_path), dataset["train"], dataset["test"], 2, labels, Arguments(shot_encoder=encoder, offline=True, devices="cpu"))
    # The examples of each example of the test set, by their identifiers, and the encoder that chose them: their answers are the ones of the training set
    assert result["shots"] == {"encoder": {"name": encoder, "revision": None}, "identifiers": [[example["identifier"] for example in of_one] for of_one in of_each]}
    assert described == {"name": encoder, "revision": None} and len(result["shots"]["identifiers"]) == N_TEST
    identifiers = set(dataset["train"][script.id_column])
    assert all(len(of_one) == 2 and len(set(of_one)) == 2 and set(of_one) <= identifiers for of_one in result["shots"]["identifiers"])
    assert (f"Few-shot: {N_TEST} examples of the test set, each after the 2 examples of the training set that are the closest to it for {encoder}, "
            f"prompt `default` of {prompts.find(task.config_path).file}") in run.log.splitlines()
    # Another run than the ones that show the same examples to every example of the test set, with the same test set and the same prompt
    drawn = run_recipe("cas-cls", tiny_decoder, *DECODER, "--shots", "2", "--devices", "cpu")
    assert run.run_files[0].name != drawn.run_files[0].name and result["predictions"]["identifiers"] == drawn.result["predictions"]["identifiers"]
    assert result["prompt"] == drawn.result["prompt"] and len(result["answers"]["texts"]) == N_TEST

    # One example: the closest one
    one = run_recipe("cas-cls", tiny_decoder, *DECODER, "--method", "one_shot", "--shot_selection", "semantic", "--shot_encoder", str(tiny_bert), "--devices", "cpu")
    assert one.result["shots"]["identifiers"] == [of_one[-1:] for of_one in result["shots"]["identifiers"]]
    assert any(line.startswith(f"One-shot: {N_TEST} examples of the test set, each after the 1 example of the training set that is the closest to it for ") for line in one.log.splitlines())


def test_encoder_that_is_not_saved_stops_the_run_before_its_model_is_loaded(run_recipe, tiny_decoder):
    """The encoder that chooses the examples is read as the model of the run is: without a copy, in offline mode, the run stops and says how to save it."""
    run = run_recipe("cas-cls", tiny_decoder, *DECODER, "--shots", "2", "--shot_selection", "semantic", "--shot_encoder", "some/encoder-that-is-not-saved")
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    assert "The encoder that chooses the examples of the run, `shot_encoder`, cannot be read." in run.log.splitlines()
    assert "python -m drbenchmark.model.cli download some/encoder-that-is-not-saved" in run.log
    # What no run can do is refused before anything is read
    refused = run_recipe("cas-cls", tiny_decoder, *DECODER, "--shot_selection", "balanced")
    assert refused.returncode != 0 and refused.run_files == [] and "Traceback" not in refused.log
    assert refused.log.strip().splitlines()[-1] == (
        "`--shot_selection balanced`: a `zero_shot` run shows no example of the training set to its model. `one_shot` shows one, and `few_shot` several.")


def test_another_seed_shows_other_examples(run_recipe, tiny_decoder, synthetic_data):
    """The runs of a task with several seeds show different examples to the model: their scores say what the choice of the examples changes."""
    first = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--shots", "3").result
    directory = synthetic_data.parent / "other_seed"
    arguments = ["--data_dir", f"{synthetic_data}/", "--run_dir", f"{directory / 'runs'}/", "--output_dir", f"{directory / 'models'}/", "--offline", "True", "--seed", "1"]
    second_run = run_command(Task("frenchmedmcqa-mcqa").command(tiny_decoder) + [*arguments, *DECODER, "--shots", "3"], cwd=synthetic_data.parent)
    assert second_run.returncode == 0, second_run.stdout + second_run.stderr
    [path] = sorted((directory / "runs").glob("*.json"))
    second = read_json(path)
    assert second["hyperparameters"]["seed"] == 1 and second["shots"]["identifiers"] != first["shots"]["identifiers"]
    assert len(second["shots"]["identifiers"]) == len(first["shots"]["identifiers"]) == 3


def test_more_examples_than_the_training_set_has_stop_the_run(run_recipe, tiny_decoder):
    """The examples are the ones of the training set: a run that asks for more says how many it has, before its model is loaded."""
    run = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--shots", str(synthetic.SPLIT_SIZES["train"] + 1))
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    assert run.log.strip().splitlines()[-1] == f"`--shots {synthetic.SPLIT_SIZES['train'] + 1}`: the training set of the task has {synthetic.SPLIT_SIZES['train']} examples."


@pytest.mark.parametrize("task_name, method", [("frenchmedmcqa-mcqa", "lora"), ("cas-cls", "lora"), ("cas-cls", "full_finetuning"), ("diamed-cls", "full_finetuning")])
def test_decoder_is_trained_for_a_task(task_name, method, run_recipe, tiny_decoder):
    """A decoder learns to write the answers of the training set, with all its weights or with small matrices, then answers the test set as a model that is not trained."""
    from drbenchmark.train import runs

    task = Task(task_name)
    run = run_recipe(task_name, tiny_decoder, *DECODER, "--method", method)
    result = run.result
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["architecture"], hyperparameters["method"], hyperparameters["shots"]) == ("decoder", method, None)
    # The values of its method, and not the ones that the YAML file of the task has for an encoder: the test gives one epoch
    assert [hyperparameters[name] for name in ("epochs", "batch_size", "gradient_accumulation_steps", "weight_decay", "max_position_embeddings", "train_ratio")] == [1, 4, 4, 0.0, None, 1.0]
    assert hyperparameters["learning_rate"] == (2e-4 if method == "lora" else 2e-5)
    assert [hyperparameters[name] for name in ("lora_r", "lora_alpha", "lora_dropout")] == ([16, 32, 0.05] if method == "lora" else [None] * 3)

    # One epoch, whose model is the one of the run: the loss of the validation set chose it
    state = result["trainer_state"]
    assert state["epoch"] == 1 and result["validation"] == {"metric": "loss", "score": state["best_metric"]} and state["best_metric"] > 0
    assert [entry["eval_loss"] for entry in state["log_history"] if "eval_loss" in entry][0] == state["best_metric"]
    # What the run keeps of its training: the small matrices of `lora`, without the weights of the model, and nothing of all the
    # weights of a model unless it is asked. Nothing else is left: neither checkpoints, nor the weights of processes
    read = runs.read_run(str(run.run_files[0]))
    kept = run.directory / "models" / run.run_files[0].stem
    if method == "lora":
        assert result["model_name"] == f"../models/{kept.name}" and hyperparameters["keep_model"] is True
        assert [path.name for path in (run.directory / "models").iterdir()] == [kept.name]
        assert {"adapter_config.json", "adapter_model.safetensors", "drbenchmark.json", "README.md", "tokenizer_config.json"} <= {path.name for path in kept.iterdir()}
        assert not (kept / "config.json").exists() and not (kept / "model.safetensors").exists()
        assert (read.model_dir, read.missing) == (str(kept), None)
    else:
        assert result["model_name"] is None and list((run.directory / "models").iterdir()) == [] and hyperparameters["keep_model"] is False
        assert (read.model_dir, read.missing) == (None, "not kept (a decoder)")
    # The loss that chose the epoch of the run is better when it is lower
    assert (read.validation, read.validation_metric, read.lower_is_better) == (state["best_metric"], "loss", True)
    assert result["hardware"]["processes"] == 1 and result["hardware"]["dtype"] == "float32" and result["hardware"]["device"] in ("cpu", "cuda", "mps")

    # The test set is answered with the prompt of the run, and its answers are read as the ones of a run that trains nothing
    prompt = prompts.find(task.config_path)
    assert result["prompt"] == {**prompt.described(), "chat_template": True} and "shots" not in result
    assert len(result["answers"]["texts"]) == len(result["predictions"]["system_predictions"]) == N_TEST and result["answers"]["too_long"] == 0
    assert result["answers"]["unread"] == result["predictions"]["system_predictions"].count(None)

    printed = run.log.splitlines()
    began = printed.index(f"Fine-tuning ({method}): the model learns to write the answers of the training set after the prompt `default` of {prompt.file}")
    assert printed[began + 1] == f"Training: {synthetic.SPLIT_SIZES['train']} examples, 1 epochs, 1 steps"
    # The loss of the validation set is the only thing that is computed on it
    assert printed[began + 3:began + 5] == [f"                    validation set ({synthetic.SPLIT_SIZES['validation']} examples)", " epoch  train loss    loss"]
    answered = printed.index(f"Fine-tuned: {N_TEST} examples of the test set, prompt `default` of {prompt.file}")
    assert began < answered < printed.index(f"Test set: {N_TEST} examples") and "Traceback" not in run.log


@pytest.fixture(scope="session")
def drawn_decoder(tmp_path_factory):
    """A small decoder whose weights are the ones that the library draws: a training changes what it writes, layer by layer."""
    path = tmp_path_factory.mktemp("drawn_decoder")
    conftest.build_tiny_decoder(path, answer=None)
    return path


@pytest.mark.parametrize("method, learning_rate", [("lora", "0.02"), ("full_finetuning", "0.005")])
def test_training_teaches_a_decoder_to_write_answers(method, learning_rate, run_recipe, drawn_decoder):
    """Epoch after epoch, the loss of the answers of the validation set goes down: the weights that the method trains are trained, and the best epoch is the one of the run."""
    run = run_recipe("frenchmedmcqa-mcqa", drawn_decoder, *DECODER, "--method", method, "--epochs", "4", "--learning_rate", learning_rate,
                     "--gradient_accumulation_steps", "1", "--devices", "cpu")
    result = run.result
    losses = [entry["eval_loss"] for entry in result["trainer_state"]["log_history"] if "eval_loss" in entry][:4]
    assert len(losses) == 4 and losses[0] > losses[1] > losses[-1] and result["validation"]["score"] == min(losses)
    assert result["hardware"]["device"] == "cpu" and result["hyperparameters"]["epochs"] == 4
    # Three updates of the weights at each epoch: 12 examples by batches of 4
    assert result["trainer_state"]["global_step"] == 12 and "Training: 12 examples, 4 epochs, 12 steps" in run.log


def answers_of_what_was_kept(run, base, test=None, trained=True):
    """What a model answers for the test set of a run once it is given what the run kept of its training: the small matrices that it trained, or all its weights.

    `test` is another test set than the one of the run, which is asked with the prompt and the classes of the run. Without `trained`, the model as it was.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from drbenchmark.model.decoders import in_context

    result = run.result
    kept = run.directory / "models" / run.run_files[0].stem
    task = Task(result["hyperparameters"]["task"])
    if not trained:
        model = AutoModelForCausalLM.from_pretrained(base)
    elif (kept / "adapter_config.json").is_file():
        import peft

        model = peft.PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), kept)
    else:
        model = AutoModelForCausalLM.from_pretrained(kept)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(kept)
    script = defined(task)
    labels = script.label_names(synthetic.dataset_of(task.recipe, task.subset))
    test = synthetic.dataset_of(task.recipe, task.subset)["test"] if test is None else test
    return in_context.answers_of(model, tokenizer, prompts.find(task.config_path), script, test, labels)


@pytest.mark.parametrize("method, learning_rate, options", [("lora", "0.02", ()), ("full_finetuning", "0.005", ("--keep_model", "true"))])
def test_what_a_decoder_trained_is_kept_and_answers_as_the_run_did(method, learning_rate, options, run_recipe, drawn_decoder):
    """The small matrices of `lora`, or all the weights when it is asked: given back to the model, they write the answers of the run, which are not the ones of the model before it."""
    from drbenchmark.predict import predictor
    from drbenchmark.train import runs

    run = run_recipe("frenchmedmcqa-mcqa", drawn_decoder, *DECODER, "--method", method, "--epochs", "4", "--learning_rate", learning_rate,
                     "--gradient_accumulation_steps", "1", "--devices", "cpu", *options)
    result = run.result
    kept = run.directory / "models" / run.run_files[0].stem
    assert result["model_name"] == f"../models/{kept.name}" and result["hyperparameters"]["keep_model"] is True
    files = {path.name for path in kept.iterdir()}
    if method == "lora":
        # The matrices alone: the weights of the model are not written again
        assert {"adapter_config.json", "adapter_model.safetensors"} <= files and not {"config.json", "model.safetensors"} & files
        assert (kept / "adapter_model.safetensors").stat().st_size < sum(path.stat().st_size for path in drawn_decoder.glob("*.safetensors"))
    else:
        assert {"config.json", "model.safetensors"} <= files and "adapter_config.json" not in files

    # What is kept writes the answers of the run, and the model as it was writes other ones
    untrained = run_recipe("frenchmedmcqa-mcqa", drawn_decoder, *DECODER)
    assert answers_of_what_was_kept(run, drawn_decoder) == result["answers"]["texts"] != untrained.result["answers"]["texts"]

    # What describes it, for a program: the task, the model, the method, the prompt with its texts, and the scores of the run
    description = read_json(kept / "drbenchmark.json")
    prompt = prompts.find(Task("frenchmedmcqa-mcqa").config_path)
    assert (description["task"], description["architecture"], description["method"], description["seed"]) == ("frenchmedmcqa-mcqa", "decoder", method, 0)
    assert description["kept"] == ("adapter" if method == "lora" else "model") and description["model"] == str(drawn_decoder)
    assert description["prompt"] == {**prompt.described(), "chat_template": True} == result["prompt"] and description["prompt"]["user"]
    assert description["metrics"] == result["metrics"] and description["validation"] == result["validation"]
    assert description["answers"] == {"examples": N_TEST, "unread": result["answers"]["unread"]}
    trained_with = {"epochs": 4, "batch_size": 4, "gradient_accumulation_steps": 1, "learning_rate": float(learning_rate), "weight_decay": 0.0, "train_ratio": 1.0}
    assert description["hyperparameters"] == {**trained_with, **({"lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05} if method == "lora" else {})}
    # And for a reader: a model card, which says how it is loaded
    card = (kept / "README.md").read_text(encoding="utf-8")
    assert f"library_name: {'peft' if method == 'lora' else 'transformers'}" in card and "pipeline_tag: text-generation" in card
    assert f"# {drawn_decoder.name} trained on frenchmedmcqa-mcqa ({method})" in card and f"- method: {method}" in card
    assert ("PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(" in card) == (method == "lora")
    assert f"Answers that could not be read as predictions, which are wrong ones: {result['answers']['unread']} of {N_TEST}." in card

    # What reads the runs finds it, and the command that predicts says that it takes the model of an encoder
    read = runs.read_run(str(run.run_files[0]))
    assert (read.model_dir, read.missing, runs.of_a_decoder(read), runs.best_run([read])) == (str(kept), None, True, None)
    with pytest.raises(predictor.PredictError, match="the command that predicts takes the model of a run that fine-tuned an encoder"):
        predictor.load(model_dir=str(kept))


# ---------------------------------------------------------------------------------------------
# The model of a run on the test set of another task: `--test`
# ---------------------------------------------------------------------------------------------

def started_again(run, model, synthetic_data, *options):
    """The script of a run that `run_recipe` did, started again in its directory with the same arguments, then the options: what the same command does once the run is computed."""
    arguments = ["--data_dir", f"{synthetic_data}/", "--output_dir", f"{run.directory / 'models'}/", "--run_dir", f"{run.directory / 'runs'}/",
                 "--offline", "True", "--seed", "0", "--epochs", "1", *options]
    return run_command(run.task.command(model) + arguments, cwd=run.directory)


def evaluation_of(run):
    """The file of the one evaluation of the model of a run on the test set of another task."""
    [written] = [path for path in sorted((run.directory / "runs").glob("*.json")) if path != run.run_files[0]]
    return written


def test_decoder_is_asked_about_another_task_after_the_examples_that_its_run_shows(run_recipe, tiny_decoder, synthetic_data, tmp_path):
    """`--test` for a run that shows examples: the examples of the other task are asked with the prompt of the run, after its examples, and their answers are read with the classes of its task."""
    import hashlib

    # A copy of the model, whose weights the test takes away: a run that loads nothing does not miss them
    tiny_decoder = Path(shutil.copytree(tiny_decoder, tmp_path / "decoder"))
    options = (*DECODER, "--shots", "2", "--devices", "cpu")
    run = run_recipe("cas-cls", tiny_decoder, *options, "--test", "essai-cls", "diamed-cls", "pxcorpus-cls", "cas-cls")
    alone = run_recipe("cas-cls", tiny_decoder, *options)
    result, [of_the_run] = run.result, run.run_files
    # The run is the one of its task, under its name: it names the task that its model is tested on, and leaves the other ones
    assert of_the_run.name == alone.run_files[0].name and result["hyperparameters"]["test"] == ["essai-cls"] and alone.result["hyperparameters"]["test"] is None
    assert all(result[key] == alone.result[key] for key in ("answers", "shots", "prompt", "metrics", "predictions")) and alone.evaluations == {}
    said = run.log.splitlines()
    assert "diamed-cls is not tested with a decoder of cas-cls: the prompt of its run reads `tokens`, and the examples of diamed-cls give `clinical_case` to read." in said
    assert any(line.startswith("pxcorpus-cls is not tested with a model of cas-cls: the classes of its corpus (") for line in said)

    assert list(run.evaluations) == ["essai-cls"]
    evaluated, written = run.evaluations["essai-cls"], evaluation_of(run)
    hyperparameters = evaluated["hyperparameters"]
    assert (hyperparameters["task"], hyperparameters["dataset"], hyperparameters["subset"]) == ("essai-cls", "DrBenchmark/ESSAI", "cls")
    assert (hyperparameters["trained_on"], hyperparameters["trained_on_subset"], hyperparameters["test"]) == ("cas-cls", "cls", None)
    of_the_task = ("task", "dataset", "subset", "trained_on", "trained_on_subset", "test")
    assert {key: value for key, value in hyperparameters.items() if key not in of_the_task} == {key: value for key, value in result["hyperparameters"].items() if key not in of_the_task}
    assert written.name.startswith("DrBenchmark-essai-cls-") and evaluated["model_name"] is None and evaluated["sources"]["corpus"]["corpus"] == "essai"
    # What the model was asked with is what the run asked its own test set with: its prompt, and the examples that it shows
    assert evaluated["prompt"] == result["prompt"] and evaluated["shots"] == result["shots"] and len(result["shots"]["identifiers"]) == 2
    # The small decoder writes one token, whatever it reads, as many times as an answer has tokens: no answer names a class
    script, prompt = defined(Task("cas-cls")), prompts.find(Task("cas-cls").config_path)
    labels = script.label_names(synthetic.dataset_of("cas", "cls"))
    test = synthetic.test_set(synthetic_data, "essai", "cls")
    assert evaluated["answers"] == {"texts": ["A" * decoders.max_new_tokens(script, prompt, example) for example in test], "unread": N_TEST, "too_long": 0}
    assert evaluated["predictions"] == {
        "identifiers": list(test["id"]), "real_labels": [defined(Task("essai-cls")).reference(example, labels, test.features) for example in test], "system_predictions": [None] * N_TEST}
    # The examples are the ones of the other corpus, and not the ones of the run again
    assert evaluated["predictions"]["identifiers"] != result["predictions"]["identifiers"] == list(synthetic.test_set(synthetic_data, "cas", "cls")["id"])
    assert evaluated["evaluation"] == {
        "trained_on": "cas-cls", "run": of_the_run.name, "results_sha256": hashlib.sha256(of_the_run.read_bytes()).hexdigest(), "classes": labels,
        "classes_that_the_model_does_not_have": [], "classes_that_the_corpus_does_not_have": []}
    assert evaluated["metrics"]["accuracy"] == 0 and evaluated["hardware"] == result["hardware"] and evaluated["validation"] is None
    # The scores are the ones that the tools compute again from what the results have
    from drbenchmark.metrics import stored

    assert close(stored.every_score("essai-cls", *(evaluated["predictions"][name] for name in ("identifiers", "real_labels", "system_predictions")))["accuracy"], 0)
    shown = [line for line in said if line.startswith(("Test set", "Answers that could not be read", "Results: "))]
    assert shown == [
        f"Test set: {N_TEST} examples", f"Answers that could not be read: {N_TEST} of {N_TEST}", f"Results: runs/{of_the_run.name}",
        f"Test set of essai-cls: {N_TEST} examples, with the model of cas-cls", f"Answers that could not be read: {N_TEST} of {N_TEST}", f"Results: runs/{written.name}"]

    # The run is computed: the same command shows what is written, and computes nothing
    before, at = read_json(written), written.stat().st_mtime_ns
    again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "essai-cls")
    assert again.returncode == 0 and "This configuration was already computed" in again.stdout and written.stat().st_mtime_ns == at
    assert f"Test set of essai-cls: {N_TEST} examples, with the model of cas-cls" in again.stdout.splitlines() and "Few-shot: " not in again.stdout
    # Started again with the tasks that it left, as the command that gives one list to several runs starts it: they are left again, before
    # anything is loaded. The weights of the model are not there, and the run does not miss them
    [weights] = tiny_decoder.glob("*.safetensors")
    weights.rename(tiny_decoder / "taken_away")
    for _ in range(2):
        again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "diamed-cls", "essai-cls", "pxcorpus-cls")
        assert again.returncode == 0 and written.stat().st_mtime_ns == at and "Traceback" not in again.stderr, again.stdout[-2000:] + again.stderr[-2000:]
        said = again.stdout.splitlines()
        assert [line.startswith(("diamed-cls is not tested with a decoder of cas-cls: ", "pxcorpus-cls is not tested with a model of cas-cls: ")) for line in said].count(True) == 2
        assert f"Test set of essai-cls: {N_TEST} examples, with the model of cas-cls" in said
    # An evaluation that is missing is to compute, and the model that cannot be loaded is what is wrong
    written.rename(written.with_suffix(".moved"))
    again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "diamed-cls", "essai-cls")
    assert again.returncode != 0 and not written.exists() and "diamed-cls is not tested with a decoder of cas-cls: " in again.stdout
    written.with_suffix(".moved").rename(written)
    (tiny_decoder / "taken_away").rename(weights)

    # An evaluation that is missing is computed by a run that is computed: the model is asked again, after the examples of the run, which are chosen again
    written.unlink()
    again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "essai-cls", "diamed-cls")
    assert again.returncode == 0 and "This configuration was already computed" in again.stdout, again.stdout[-2000:] + again.stderr[-2000:]
    assert read_json(written) == before and len(run.run_files) == 1
    assert "diamed-cls is not tested with a decoder of cas-cls: " in again.stdout
    # What the run asked with is what it is asked again with, or it is not asked. The examples that the run showed are the ones of its
    # results, with their answers, and its corpus is the one that it read, by the fingerprint of its examples
    results, removed = read_json(of_the_run), f"The run is computed again, and tested, once its results are removed: runs/{of_the_run.name}"
    other_examples = f"The examples that the run showed to its model are not the ones that its training set gives now: the corpus of cas-cls changed since the run. {removed}"
    another_answer = next(name for name in synthetic.NEGATION_CLASSES if name != results["shots"]["answers"][1])
    for changed, message in (
            ({"shots": {**results["shots"], "identifiers": list(reversed(results["shots"]["identifiers"]))}}, other_examples),
            ({"shots": {**results["shots"], "answers": [results["shots"]["answers"][0], another_answer]}}, other_examples),
            ({"sources": {**results["sources"], "corpus": {**results["sources"]["corpus"], "fingerprint": "sha256:another"}}},
             f"The corpus of cas-cls is not the one that the run read: its examples changed since the run. {removed}")):
        of_the_run.write_text(json.dumps({**results, **changed}))
        again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "essai-cls")
        assert again.returncode == 1 and again.stderr.strip().splitlines()[-1] == message and "Traceback" not in again.stderr, again.stderr[-2000:]
    assert results["sources"]["corpus"]["fingerprint"].startswith("sha256:")
    # Results that say nothing of it, as the ones of a corpus without a manifest: the examples are still compared. The run was on a
    # GPU, in half precision: asked again here, its model is on the CPU, and the results of the evaluation say so
    elsewhere = {**results["hardware"], "device": "cuda", "gpus": ["A GPU"], "dtype": "float16"}
    of_the_run.write_text(json.dumps({**results, "hardware": elsewhere, "sources": {**results["sources"], "corpus": {**results["sources"]["corpus"], "fingerprint": None}}}))
    again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "essai-cls")
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]
    assert read_json(written)["hardware"] == results["hardware"] == {"device": "cpu", "gpus": [], "processes": 1, "strategy": None, "dtype": "float32"}
    # The examples that the run shows are the ones of its corpus, which has to be there: the run says what saves it
    written.unlink()
    (tmp_path / "corpora").mkdir()
    os.symlink(synthetic_data / "essai", tmp_path / "corpora" / "essai")
    again = started_again(run, tiny_decoder, tmp_path / "corpora", *options, "--test", "essai-cls")
    assert again.returncode == 1 and not written.exists() and "Traceback" not in again.stderr
    assert "python -m drbenchmark.corpus.cli download CAS" in again.stderr


def test_decoder_that_is_only_asked_has_nothing_of_its_own_to_test(run_recipe, tiny_decoder):
    """A `zero_shot` run shows no example and trains nothing: asked about another task, its model is the one of every run."""
    run = run_recipe("cas-cls", tiny_decoder, *DECODER, "--test", "essai-cls")
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    assert run.log.strip().splitlines()[-1] == (
        "`--test essai-cls`: a `zero_shot` run shows no example to its model and trains nothing. It has nothing of its own to test on another task: a run of this task "
        "asks the same model. A decoder is tested on another task after the examples that its run shows, `one_shot` and `few_shot`, or once it is trained.")
    one = run_recipe("cas-cls", tiny_decoder, *DECODER, "--method", "one_shot", "--devices", "cpu", "--test", "essai-cls")
    assert list(one.evaluations) == ["essai-cls"] and one.evaluations["essai-cls"]["shots"] == one.result["shots"] and len(one.result["shots"]["identifiers"]) == 1


def test_closest_examples_of_the_run_are_shown_before_each_example_of_another_task(run_recipe, tiny_decoder, tiny_bert, synthetic_data):
    """A `semantic` run: before each example of the other task, the examples of the training set of the run that its encoder finds the closest to it."""
    from types import SimpleNamespace as Arguments

    from datasets import load_from_disk

    from drbenchmark.model.decoders import in_context

    task = Task("cas-cls")
    options = (*DECODER, "--shots", "2", "--shot_selection", "semantic", "--shot_encoder", str(tiny_bert), "--devices", "cpu")
    run = run_recipe("cas-cls", tiny_decoder, *options, "--test", "essai-cls")
    alone = run_recipe("cas-cls", tiny_decoder, *options)
    result, evaluated = run.result, run.evaluations["essai-cls"]
    # The examples of the run are the ones of a run that is asked about no other task: the encoder read the two test sets together
    assert result["shots"] == alone.result["shots"] and run.run_files[0].name == alone.run_files[0].name

    script, encoder = defined(task), result["hyperparameters"]["shot_encoder"]
    train = load_from_disk(str(synthetic.corpus_dir(synthetic_data, "cas", "cls") / "dataset"))["train"]
    test = synthetic.test_set(synthetic_data, "essai", "cls")
    labels = script.label_names(synthetic.dataset_of("cas", "cls"))
    of_each, described = in_context.shown_to_each(script, prompts.find(task.config_path), train, test, 2, labels, Arguments(shot_encoder=encoder, offline=True, devices="cpu"))
    assert evaluated["shots"] == {"encoder": described, "identifiers": [[example["identifier"] for example in of_one] for of_one in of_each]}
    assert len(evaluated["shots"]["identifiers"]) == N_TEST and all(len(of_one) == 2 for of_one in evaluated["shots"]["identifiers"])
    assert evaluated["prompt"] == result["prompt"] and len(evaluated["answers"]["texts"]) == N_TEST

    # A run that is computed looks for them again
    written = evaluation_of(run)
    before = read_json(written)
    written.unlink()
    again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "essai-cls")
    assert again.returncode == 0 and "This configuration was already computed" in again.stdout, again.stdout[-2000:] + again.stderr[-2000:]
    assert read_json(written) == before
    # With the encoder of the run: one that is not the one that the run read would find other examples
    [of_the_run] = run.run_files
    results = read_json(of_the_run)
    assert results["shots"]["encoder"] == {"name": str(tiny_bert), "revision": None}
    results["shots"]["encoder"]["revision"] = "0a1b2c"
    of_the_run.write_text(json.dumps(results))
    again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "essai-cls")
    assert again.returncode == 1 and "Traceback" not in again.stderr and again.stderr.strip().splitlines()[-1] == (
        f"The encoder that chose the examples of the run is not the one that the run read: {tiny_bert} at the revision 0a1b2c for the run, and {tiny_bert} "
        f"without a revision now. The run is computed again, and tested, once its results are removed: runs/{of_the_run.name}")


@pytest.mark.parametrize("method, learning_rate, more", [("lora", "0.02", ()), ("full_finetuning", "0.005", ("--keep_model", "true"))])
def test_decoder_that_was_trained_is_asked_about_another_task_with_what_it_trained(method, learning_rate, more, run_recipe, drawn_decoder, synthetic_data, tmp_path):
    """`--test` for a run that trains its model: the examples of the other task are answered by the weights that the run trained, in its run and once it is computed."""
    options = (*DECODER, "--method", method, "--epochs", "4", "--learning_rate", learning_rate, "--gradient_accumulation_steps", "1", "--devices", "cpu", *more)
    run = run_recipe("cas-cls", drawn_decoder, *options, "--test", "essai-cls")
    result, evaluated, written = run.result, run.evaluations["essai-cls"], evaluation_of(run)
    assert result["hyperparameters"]["test"] == ["essai-cls"] and evaluated["hyperparameters"]["trained_on"] == "cas-cls" and "shots" not in evaluated
    assert evaluated["prompt"] == result["prompt"] and evaluated["validation"] == result["validation"] and evaluated["model_name"] is None
    # What was asked is what the run kept of its training, and not the model as it was
    test = synthetic.test_set(synthetic_data, "essai", "cls")
    assert evaluated["answers"]["texts"] == answers_of_what_was_kept(run, drawn_decoder, test) != answers_of_what_was_kept(run, drawn_decoder, test, trained=False)
    assert len(evaluated["answers"]["texts"]) == N_TEST and evaluated["predictions"]["identifiers"] == list(test["id"])

    # A run that is computed asks what it kept: the answers are the ones of its run
    before = read_json(written)
    written.unlink()
    again = started_again(run, drawn_decoder, synthetic_data, *options, "--test", "essai-cls")
    assert again.returncode == 0 and "This configuration was already computed" in again.stdout and "Fine-tuning" not in again.stdout, again.stdout[-2000:] + again.stderr[-2000:]
    after = read_json(written)
    assert after["answers"] == before["answers"] and after["predictions"] == before["predictions"] and after["evaluation"] == before["evaluation"]
    assert after["hyperparameters"] == before["hyperparameters"] and close(after["metrics"], before["metrics"])
    # It says what the model was on when it was asked, as the results of the run do
    assert after["hardware"] == before["hardware"] == result["hardware"] and after["hardware"]["dtype"] == "float32"
    # What the run kept names the classes that its model learnt to answer: the corpus of the run does not have to be there any more
    written.unlink()
    os.symlink(synthetic_data / "essai", tmp_path / "essai")
    again = started_again(run, drawn_decoder, tmp_path, *options, "--test", "essai-cls")
    assert again.returncode == 0 and "Traceback" not in again.stderr, again.stdout[-2000:] + again.stderr[-2000:]
    assert read_json(written)["answers"] == before["answers"] and read_json(written)["evaluation"] == before["evaluation"]
    # What it kept is not there any more: the run says so, and nothing is asked. A task that it left is left first, and is not one that it cannot be asked about
    kept = run.directory / "models" / run.run_files[0].stem
    written.unlink()
    kept.rename(kept.with_name("moved"))
    again = started_again(run, drawn_decoder, synthetic_data, *options, "--test", "diamed-cls", "essai-cls")
    assert again.returncode == 1 and not written.exists() and "diamed-cls is not tested with a decoder of cas-cls: " in again.stdout
    assert again.stderr.strip().splitlines()[-1] == f"What the run kept of its training is not in models/{kept.name} any more: its model cannot be asked about essai-cls."
    kept.with_name("moved").rename(kept)
    # What it kept lost its weights: the run says what the library answers, and does not fail on it
    [weights] = [path for path in kept.iterdir() if path.name in ("adapter_model.safetensors", "model.safetensors")]
    weights.rename(kept / "taken_away")
    again = started_again(run, drawn_decoder, synthetic_data, *options, "--test", "essai-cls")
    assert again.returncode == 1 and not written.exists() and "Traceback" not in again.stderr, again.stderr[-3000:]
    assert again.stderr.strip().splitlines()[-1].startswith(f"What the run kept of its training cannot be loaded from models/{kept.name}, and its model cannot be asked about essai-cls: ")
    (kept / "taken_away").rename(weights)
    # The classes that the model is asked with are the ones that the run wrote with what it kept: the ones that it learnt to answer
    description = read_json(kept / "drbenchmark.json")
    assert description["labels"] == synthetic.NEGATION_CLASSES == before["evaluation"]["classes"]
    (kept / "drbenchmark.json").write_text(json.dumps({**description, "labels": list(reversed(description["labels"]))}))
    again = started_again(run, drawn_decoder, synthetic_data, *options, "--test", "essai-cls")
    assert again.returncode == 0 and read_json(written)["evaluation"]["classes"] == list(reversed(synthetic.NEGATION_CLASSES)), again.stderr[-3000:]


def test_decoder_that_thinks_is_given_its_tokens_for_the_examples_of_another_task(run_recipe, tiny_decoder, synthetic_data):
    """`--thinking`: the model is given the tokens of the run to think with before each answer of the other test set, in the run and once it is computed."""
    options = (*DECODER, "--method", "one_shot", "--thinking", "8", "--devices", "cpu")
    run = run_recipe("cas-cls", tiny_decoder, *options, "--test", "essai-cls")
    result, evaluated, written = run.result, run.evaluations["essai-cls"], evaluation_of(run)
    assert result["hyperparameters"]["thinking"] == evaluated["hyperparameters"]["thinking"] == 8
    # What the results of a run that gives tokens to think with have: the thoughts of each answer, and the number of the ones that were ended for the model
    assert set(evaluated["answers"]) == set(result["answers"]) == {"texts", "unread", "too_long", "thoughts", "thoughts_ended_for_the_model"}
    assert len(evaluated["answers"]["thoughts"]) == N_TEST and evaluated["answers"]["thoughts_ended_for_the_model"] == result["answers"]["thoughts_ended_for_the_model"]
    before = read_json(written)
    written.unlink()
    again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "essai-cls")
    assert again.returncode == 0 and "This configuration was already computed" in again.stdout, again.stdout[-2000:] + again.stderr[-2000:]
    assert read_json(written) == before


def test_decoder_that_kept_nothing_of_its_training_is_tested_by_its_run_alone(run_recipe, tiny_decoder, synthetic_data):
    """All the weights of a decoder are only kept when it is asked: the run tests the model that it has in memory, and a run that is computed has nothing left to ask."""
    options = (*DECODER, "--method", "full_finetuning", "--devices", "cpu")
    run = run_recipe("cas-cls", tiny_decoder, *options, "--test", "essai-cls")
    assert run.result["model_name"] is None and list(run.evaluations) == ["essai-cls"]
    assert len(run.evaluations["essai-cls"]["answers"]["texts"]) == N_TEST
    # The same command again, with a task that the run left, as a list that several runs are given has: the run leaves it again, and what
    # it did not keep is not what is wrong
    for _ in range(2):
        again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "essai-cls", "diamed-cls")
        assert again.returncode == 0 and "Traceback" not in again.stderr, again.stdout[-2000:] + again.stderr[-2000:]
        assert "diamed-cls is not tested with a decoder of cas-cls: " in again.stdout and "Fine-tuning" not in again.stdout
    # Once the run is computed, an evaluation that is missing cannot be computed: the run says what keeps the weights, for the task that it would be asked about
    written = evaluation_of(run)
    written.unlink()
    again = started_again(run, tiny_decoder, synthetic_data, *options, "--test", "diamed-cls", "essai-cls", "pxcorpus-cls")
    assert again.returncode == 1 and not written.exists() and "Traceback" not in again.stderr
    assert again.stderr.strip().splitlines()[-1] == (
        "The run kept nothing of what it trained, which cannot be asked about essai-cls: `--keep_model true` keeps it. "
        f"The run is computed again, and tested, once its results are removed: runs/{run.run_files[0].name}")


def test_decoder_is_asked_about_the_same_task_in_another_language(run_recipe, tiny_decoder, synthetic_data):
    """The tasks of one recipe read the same columns and have one file of prompts: a run in French asks about the English and the Italian test sets as about its own."""
    run = run_recipe("e3c-ner_clinical", tiny_decoder, *DECODER, "--shots", "2", "--devices", "cpu", "--test", "e3c-ner_clinical@en", "e3c-ner_clinical@it", "e3c-ner_temporal@en")
    assert run.result["hyperparameters"]["test"] == ["e3c-ner_clinical@en", "e3c-ner_clinical@it"] and sorted(run.evaluations) == ["e3c-ner_clinical@en", "e3c-ner_clinical@it"]
    assert any(line.startswith("e3c-ner_temporal@en is not tested with a model of e3c-ner_clinical: the classes of its corpus (") for line in run.log.splitlines())
    script, prompt = defined(Task("e3c-ner_clinical")), prompts.find(Task("e3c-ner_clinical").config_path)
    for name, subset, language in (("e3c-ner_clinical@en", "English_clinical", "en"), ("e3c-ner_clinical@it", "Italian_clinical", "it")):
        evaluated = run.evaluations[name]
        test = synthetic.test_set(synthetic_data, "e3c", subset)
        assert (evaluated["hyperparameters"]["subset"], evaluated["sources"]["corpus"]["language"]) == (subset, language)
        assert evaluated["shots"] == run.result["shots"] and evaluated["prompt"] == run.result["prompt"]
        # An answer is as long as its sentence: the sentences of the other language are the ones that were asked
        assert evaluated["answers"]["texts"] == ["A" * decoders.max_new_tokens(script, prompt, example) for example in test]
        names = test.features["ner_tags"].feature.names
        assert evaluated["predictions"]["real_labels"] == [[names[tag] for tag in tags] for tags in test["ner_tags"]]


def test_command_tests_the_decoders_that_have_something_of_their_own(tmp_path, synthetic_data, tiny_decoder):
    """The command that trains gives the tasks of `--test` to the runs of a decoder that show examples, and not to the ones that only ask it: from what the files give to a run too."""
    repository = tmp_path / "repository"
    for recipe in ("cas", "essai", "diamed"):
        for name in ("scripts", "yaml", "prompts"):
            shutil.copytree(RECIPES / recipe / name, repository / "recipes" / "fr" / recipe / name, ignore=shutil.ignore_patterns("__pycache__"))
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    os.symlink(synthetic_data, repository / "corpora")

    def train(*arguments, architecture=("--architecture", "decoder"), test=("essai-cls",)):
        return python_m("drbenchmark.train.cli", "--tasks", "cas-cls", "--models", tiny_decoder, *architecture, "--offline", "true", "--devices", "cpu",
                        "--test", *test, *arguments, repository=repository)

    def evaluations():
        return {path.name: read_json(path) for path in sorted((repository / "runs" / "essai-cls").glob("*.json"))} if (repository / "runs" / "essai-cls").is_dir() else {}

    # A run that only asks its model: it is computed, and the command says that it is not tested
    completed = train()
    assert completed.returncode == 0 and "INFO::1 run(s): 1 computed, 0 already computed, 0 failed" in completed.stderr, completed.stderr[-3000:]
    assert completed.stderr.count("that only ask their model (`zero_shot`) are not tested on essai-cls.") == 1 and evaluations() == {}
    # A run that shows examples: its model is tested, and the results of the evaluation are with the runs of the task that is tested
    completed = train("--shots", "2")
    assert completed.returncode == 0 and "only ask their model" not in completed.stderr, completed.stderr[-3000:]
    [(name, evaluated)] = evaluations().items()
    assert name.startswith("DrBenchmark-essai-cls-") and completed.stdout.count(f"Test set of essai-cls: {N_TEST} examples, with the model of cas-cls") == 1
    hyperparameters = evaluated["hyperparameters"]
    assert (hyperparameters["trained_on"], hyperparameters["method"], hyperparameters["shots"], len(evaluated["shots"]["identifiers"])) == ("cas-cls", "few_shot", 2, 2)
    [of_the_run] = [path for path in (repository / "runs" / "cas-cls").glob("*.json") if read_json(path)["hyperparameters"]["method"] == "few_shot"]
    assert evaluated["evaluation"]["run"] == f"../cas-cls/{of_the_run.name}" and read_json(of_the_run)["hyperparameters"]["test"] == ["essai-cls"]
    # The same command again: nothing is computed, and nothing is asked
    completed = train("--shots", "2")
    assert completed.returncode == 0 and "INFO::1 run(s): 0 computed, 1 already computed, 0 failed" in completed.stderr and len(evaluations()) == 1

    # One list for the runs of several tasks has a task that is not one for this run, whose examples its prompt does not read: the run
    # says so and leaves it, each time the command is given, and a job array has no job for it
    with_another = ("essai-cls", "diamed-cls")
    for _ in range(2):
        completed = train("--shots", "2", test=with_another)
        assert completed.returncode == 0 and "INFO::1 run(s): 0 computed, 1 already computed, 0 failed" in completed.stderr, completed.stderr[-3000:]
        assert completed.stdout.count("diamed-cls is not tested with a decoder of cas-cls: the prompt of its run reads `tokens`") == 1 and len(evaluations()) == 1
    (repository / "slurm").mkdir()
    shutil.copy(REPO / "slurm" / "jean-zay.yaml", repository / "slurm")
    completed = train("--shots", "2", "--slurm", "jean-zay", test=with_another)
    assert "INFO::1 run(s): 0 to compute, 1 already computed" in completed.stderr and completed.stderr.strip().splitlines()[-1] == "Every run is computed: there is no job to write."
    assert completed.stderr.count("the model of this run, which is computed, is not evaluated on diamed-cls: its examples do not give what the prompt of the run reads") == 1
    # An evaluation that is missing is a job: the run of the job asks its model again
    [written] = (repository / "runs" / "essai-cls").glob("*.json")
    written.rename(written.with_suffix(".moved"))
    completed = train("--shots", "2", "--slurm", "jean-zay", test=with_another)
    assert completed.returncode == 0 and "INFO::1 run(s): 1 to compute, 0 already computed" in completed.stderr, completed.stderr[-3000:]
    assert completed.stdout.count("--test essai-cls diamed-cls") == 1
    written.with_suffix(".moved").rename(written)

    # The method that `config.yaml` gives to the runs of a decoder is the one of this run, which the command line does not say
    config = (repository / "config.yaml").read_text()
    (repository / "config.yaml").write_text(config + "\nmethod: one_shot\n")
    completed = train()
    assert completed.returncode == 0 and "only ask their model" not in completed.stderr, completed.stderr[-3000:]
    assert sorted(evaluated["hyperparameters"]["method"] for evaluated in evaluations().values()) == ["few_shot", "one_shot"]
    # And so is the architecture: a model that the file alone says to be a decoder, and that is only asked, is not given the tasks to test.
    # Its run is the one that the command computed first, which is not started with what it would refuse
    (repository / "config.yaml").write_text(config + "\narchitecture: decoder\n")
    completed = train(architecture=())
    assert completed.returncode == 0 and "INFO::1 run(s): 0 computed, 1 already computed, 0 failed" in completed.stderr, completed.stderr[-3000:]
    assert completed.stderr.count("that only ask their model (`zero_shot`) are not tested on essai-cls.") == 1 and len(evaluations()) == 2
    (repository / "config.yaml").write_text(config)

    # The tools gather the evaluations of a decoder under what its run did with it, and the task that it asked about first
    completed = run_tool("collect-and-average-scores", repository, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    results = read_json(repository / "reports" / "results.json")
    assert sorted(name.partition(" [")[2] for name in results) == [
        "few_shot 2, trained on cas-cls]", "few_shot 2]", "one_shot, trained on cas-cls]", "one_shot]", "zero_shot]"]
    columns = {name.partition(" [")[2]: sorted(tasks) for name, tasks in results.items()}
    assert columns["few_shot 2, trained on cas-cls]"] == ["essai|cls|1.0"] == columns["one_shot, trained on cas-cls]"] and columns["few_shot 2]"] == ["cas|cls|1.0"]
    # The command that predicts loads the model of an encoder: it says how a decoder is tested
    completed = python_m("drbenchmark.predict.cli", "--task", "cas-cls", "--model", tiny_decoder, "--evaluate", "essai-cls", repository=repository, timeout=300)
    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert completed.stderr.strip().splitlines()[-1] == (
        f"The runs of cas-cls for {tiny_decoder} are the ones of a decoder, which this command does not load. A decoder is tested on another task by the command that trains, "
        f"which does not compute again a run that is computed: `python -m drbenchmark.train.cli --tasks cas-cls --models {tiny_decoder} --test essai-cls`, with the options of its runs.")


def test_small_matrices_are_not_kept_when_it_is_asked(run_recipe, tiny_decoder):
    """`--keep_model false`: the run answers its test set and keeps nothing of its training, as it is asked."""
    from drbenchmark.train import runs

    run = run_recipe("cas-cls", tiny_decoder, *DECODER, "--method", "lora", "--keep_model", "false")
    result = run.result
    assert result["model_name"] is None and list((run.directory / "models").iterdir()) == [] and len(result["answers"]["texts"]) == N_TEST
    read = runs.read_run(str(run.run_files[0]))
    assert (read.model_dir, read.missing) == (None, "not kept (--keep_model false)")
    # It is the run that keeps its matrices: what is kept is not what is computed
    assert run.run_files[0].name == run_recipe("cas-cls", tiny_decoder, *DECODER, "--method", "lora").run_files[0].name


@pytest.mark.parametrize("method, learning_rate", [("lora", "0.02"), ("full_finetuning", "0.005")])
def test_training_of_a_decoder_is_shared_between_processes(method, learning_rate, run_recipe, drawn_decoder, monkeypatch):
    """`--devices 2 --strategy ddp`: two processes train a decoder together, here on the CPU, and the run answers the test set alone, with the weights that they trained."""
    monkeypatch.setenv("DRBENCHMARK_DISTRIBUTED_ON_CPU", "1")
    options = (*DECODER, "--method", method, "--epochs", "2", "--learning_rate", learning_rate, "--gradient_accumulation_steps", "1")
    shared = run_recipe("frenchmedmcqa-mcqa", drawn_decoder, *options, "--devices", "2", "--strategy", "ddp")
    result = shared.result
    alone = run_recipe("frenchmedmcqa-mcqa", drawn_decoder, *options)

    assert result["hardware"] == {"device": "cpu", "gpus": [], "processes": 2, "strategy": "ddp", "dtype": "float32"}
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["method"], hyperparameters["devices"], hyperparameters["strategy"], hyperparameters["batch_size"]) == (method, 2, "ddp", 4)
    # It is the same run as the one of one process, which is not computed twice
    assert shared.run_files[0].name == alone.run_files[0].name and alone.result["hardware"]["processes"] == 1

    # Each process reads half of a batch: the batch is the one of the run, and the weights are updated as often as by one process
    state, reference = result["trainer_state"], alone.result["trainer_state"]
    assert (state["train_batch_size"], reference["train_batch_size"]) == (2, 4)
    assert state["global_step"] == reference["global_step"] == 2 * math.ceil(synthetic.SPLIT_SIZES["train"] / 4)
    # The validation set after each epoch, then once more with the model that is kept: its loss is the one that chose it
    evaluations = [entry for entry in state["log_history"] if "eval_loss" in entry]
    assert [entry["epoch"] for entry in evaluations] == [1.0, 2.0, 2.0]
    assert result["validation"] == {"metric": "loss", "score": state["best_metric"]} and state["best_metric"] == min(entry["eval_loss"] for entry in evaluations)

    # The run says once what it does, and not each of its processes, which show the epochs of their training in one table
    printed = shared.log.splitlines()
    for beginning in ("Configuration: ", f"Fine-tuning ({method}): ", "Training: ", " epoch  train loss    loss", "Fine-tuned: ", "Test set: "):
        assert sum(line.startswith(beginning) for line in printed) == 1, beginning
    assert "Training: 12 examples, 2 epochs, 6 steps" in printed and "Traceback" not in shared.log

    # One process answered the test set: every example once, in the order of the test set
    assert result["predictions"]["identifiers"] == alone.result["predictions"]["identifiers"]
    assert len(result["answers"]["texts"]) == len(result["predictions"]["system_predictions"]) == N_TEST
    # Nothing is left of the training but what the run keeps of it: neither its checkpoints, nor the weights that its processes left to it
    kept = shared.directory / "models" / shared.run_files[0].stem
    if method == "lora":
        assert result["model_name"] == f"../models/{kept.name}" and [path.name for path in (shared.directory / "models").iterdir()] == [kept.name]
        # The small matrices that are kept are the ones that the processes trained: the model answers with them as the run did
        assert answers_of_what_was_kept(shared, drawn_decoder) == result["answers"]["texts"]
    else:
        assert result["model_name"] is None and list((shared.directory / "models").iterdir()) == []

    # The model that answered is the one that the processes trained, and not the one that the run had before it started them: this
    # one, which a run that trains nothing asks, writes other answers
    untrained = run_recipe("frenchmedmcqa-mcqa", drawn_decoder, *DECODER)
    assert result["answers"]["texts"] != untrained.result["answers"]["texts"]
    assert alone.result["answers"]["texts"] != untrained.result["answers"]["texts"]


def test_processes_do_not_say_again_what_the_run_said(run_recipe, tiny_decoder, tmp_path_factory, monkeypatch):
    """The examples that the model cannot read whole are left out of a shared training as of any training: the run says how many, and not each of its processes."""
    monkeypatch.setenv("DRBENCHMARK_DISTRIBUTED_ON_CPU", "1")
    file = tmp_path_factory.mktemp("prompts") / "some.yaml"
    # The questions of 9 and 10 words have a prompt that is longer than what the model reads: 4 of the 12 of the training set
    file.write_text("some:\n  user: \"{{ question }}{% if question.split() | length > 8 %}{{ ' mot' * 5000 }}{% endif %}\"\n", encoding="utf-8")
    run = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--method", "lora", "--prompt", str(file), "--devices", "2", "--strategy", "ddp")
    result, printed = run.result, run.log.splitlines()
    said = [line for line in printed if "examples of the training set are left out" in line]
    assert len(said) == 1 and said[0].endswith("4 of the 12 examples of the training set are left out: the model reads 4096 tokens, and they have more with their answers.")
    assert sum("examples of the validation set are left out" in line for line in printed) == 1
    # The processes share the examples that are left: 8, which are two batches of the run, and one update of the weights
    assert "Training: 8 examples, 1 epochs, 1 steps" in printed and result["hardware"]["processes"] == 2
    assert (result["trainer_state"]["global_step"], result["trainer_state"]["train_batch_size"]) == (1, 2)
    # The run answers the examples of the test set that the model can read whole
    assert result["answers"]["too_long"] == result["answers"]["texts"].count(None) == 3


def test_weights_of_four_bits_are_not_shared_between_gpus(run_recipe, tiny_decoder, monkeypatch):
    """`qlora` loads its weights on one GPU: a run that is given several stops before it loads anything, and says what shares its matrices."""
    monkeypatch.setenv("DRBENCHMARK_DISTRIBUTED_ON_CPU", "1")
    run = run_recipe("cas-cls", tiny_decoder, *DECODER, "--method", "qlora", "--devices", "2", "--strategy", "ddp")
    assert run.returncode != 0 and run.run_files == [] and "Traceback" not in run.log
    assert ("`--strategy ddp` shares a training between several GPUs: a `qlora` run loads the weights of its model in 4 bits on one GPU, and trains it there. "
            "`lora` trains the same matrices on several GPUs.") in run.log


@pytest.fixture(scope="session")
def drawn_llama(tmp_path_factory):
    """A small Llama whose weights are the ones that the library draws: its layers are linear ones, as the ones of most decoders, and every version of peft adds the matrices of `dora` to them."""
    path = tmp_path_factory.mktemp("drawn_llama")
    conftest.build_tiny_decoder(path, answer=None, linear=True)
    return path


def losses_of(run):
    """The loss of the validation set after each epoch of a run."""
    return [entry["eval_loss"] for entry in run.result["trainer_state"]["log_history"] if "eval_loss" in entry][:run.result["hyperparameters"]["epochs"]]


def test_dora_trains_magnitudes_with_the_small_matrices_of_lora(run_recipe, drawn_llama):
    """`dora` is the training of `lora`, with a magnitude for each output of a layer: the values of `lora`, another run, and other weights at the end of each epoch."""
    options = (*DECODER, "--epochs", "4", "--learning_rate", "0.02", "--gradient_accumulation_steps", "1", "--devices", "cpu")
    dora, lora = (run_recipe("frenchmedmcqa-mcqa", drawn_llama, *options, "--method", method) for method in ("dora", "lora"))
    result, hyperparameters = dora.result, dora.result["hyperparameters"]
    assert (hyperparameters["architecture"], hyperparameters["method"], hyperparameters["shots"]) == ("decoder", "dora", None)
    for name in ("epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "lora_r", "lora_alpha", "lora_dropout", "prompt_digest", "seed"):
        assert hyperparameters[name] == lora.result["hyperparameters"][name], name
    assert [hyperparameters[name] for name in ("lora_r", "lora_alpha", "lora_dropout")] == [16, 32, 0.05]
    assert dora.run_files[0].name != lora.run_files[0].name

    # Epoch after epoch, the model learns to write the answers, and the best epoch is the one of the run
    losses = losses_of(dora)
    assert len(losses) == 4 and losses[0] > losses[1] > losses[-1] and result["validation"] == {"metric": "loss", "score": min(losses)}
    assert result["trainer_state"]["global_step"] == 12 and "Training: 12 examples, 4 epochs, 12 steps" in dora.log
    # It is not the training of `lora`: the magnitudes are trained too, and the model of each epoch is another one
    assert all(of_dora != of_lora for of_dora, of_lora in zip(losses, losses_of(lora)))

    # As any run of a decoder, it answers the test set once it is trained, and keeps no model
    prompt = prompts.find(Task("frenchmedmcqa-mcqa").config_path)
    printed = dora.log.splitlines()
    assert f"Fine-tuning (dora): the model learns to write the answers of the training set after the prompt `default` of {prompt.file}" in printed
    assert f"Fine-tuned: {N_TEST} examples of the test set, prompt `default` of {prompt.file}" in printed and "Traceback" not in dora.log
    assert len(result["answers"]["texts"]) == N_TEST
    # Its matrices and its magnitudes are kept, as the matrices of `lora` are: the model answers with them as the run did
    kept = dora.directory / "models" / dora.run_files[0].stem
    assert result["model_name"] == f"../models/{kept.name}" and (kept / "adapter_config.json").is_file()
    assert read_json(kept / "adapter_config.json")["use_dora"] is True and read_json(kept / "drbenchmark.json")["method"] == "dora"
    assert answers_of_what_was_kept(dora, drawn_llama) == result["answers"]["texts"]
    assert result["hardware"] == {"device": "cpu", "gpus": [], "processes": 1, "strategy": None, "dtype": "float32"}


def test_small_matrices_of_a_decoder_are_trained_by_another_optimizer(run_recipe, drawn_llama):
    """`--optimizer muon` for a decoder: the small matrices of `lora` are all that its run trains, and Muon updates them alone, with the values of the run of AdamW."""
    import safetensors.torch
    import torch

    options = (*DECODER, "--epochs", "4", "--learning_rate", "0.02", "--gradient_accumulation_steps", "1", "--devices", "cpu", "--method", "lora")
    lora, muon = run_recipe("frenchmedmcqa-mcqa", drawn_llama, *options), run_recipe("frenchmedmcqa-mcqa", drawn_llama, *options, "--optimizer", "muon")
    if not hasattr(torch.optim, "Muon"):
        # An earlier torch than the one that Muon came with: nothing is trained, and nothing is written
        assert muon.returncode != 0 and muon.run_files == [] and "Traceback" not in muon.log
        assert muon.log.strip().splitlines()[-1].startswith(f"`--optimizer muon`: torch {torch.__version__} has no Muon, which came with torch 2.9 ")
        return
    result, hyperparameters = muon.result, muon.result["hyperparameters"]
    assert (hyperparameters["method"], hyperparameters["optimizer"], lora.result["hyperparameters"]["optimizer"]) == ("lora", "muon", None)
    for name in ("epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "lora_r", "lora_alpha", "lora_dropout", "prompt_digest", "seed"):
        assert hyperparameters[name] == lora.result["hyperparameters"][name], name
    assert muon.run_files[0].name != lora.run_files[0].name

    # From its first epoch to its last one, the model learns to write the answers, and the best epoch is the one of the run
    losses = losses_of(muon)
    assert len(losses) == 4 and losses[0] > losses[-1] and result["validation"] == {"metric": "loss", "score": min(losses)}
    # As many updates as the run of AdamW, of the same matrices: and another model at the end of each epoch
    assert result["trainer_state"]["global_step"] == 12 and "Training: 12 examples, 4 epochs, 12 steps" in muon.log
    assert all(of_muon != of_adamw for of_muon, of_adamw in zip(losses, losses_of(lora)))
    # The run says, once, that Muon updates all that it trains: the matrices that it keeps
    kept = muon.directory / "models" / muon.run_files[0].stem
    matrices = safetensors.torch.load_file(kept / "adapter_model.safetensors")
    assert matrices and all(matrix.ndim == 2 and ("lora_A" in name or "lora_B" in name) for name, matrix in matrices.items())
    said = (f"`muon`: Muon updates {len(matrices)} matrices of the hidden layers of the model ({sum(matrix.numel() for matrix in matrices.values()):,} weights), "
            "which are all the weights that the run trains.")
    assert muon.log.count("Muon updates") == 1 and said in muon.log and "Traceback" not in muon.log
    # And, once, that Muon is slow on the CPU, where it is trained
    assert muon.log.count("this run is trained on the CPU, where the updates of Muon are slow") == 1
    shown = [line.split() for line in muon.log.splitlines() if line.startswith("    optimizer ")]
    assert shown == [["optimizer", "muon", "command", "line"]] and not [line for line in lora.log.splitlines() if "Muon" in line]
    # What is kept says what trained it, and answers as the run did
    assert read_json(kept / "drbenchmark.json")["hyperparameters"]["optimizer"] == "muon" and "\n- optimizer: muon\n" in (kept / "README.md").read_text()
    assert "optimizer" not in read_json(lora.directory / "models" / lora.run_files[0].stem / "drbenchmark.json")["hyperparameters"]
    assert answers_of_what_was_kept(muon, drawn_llama) == result["answers"]["texts"] and len(result["answers"]["texts"]) == N_TEST


def test_training_of_dora_is_shared_between_processes(run_recipe, drawn_llama, monkeypatch):
    """The magnitudes of `dora` are weights that the processes of a shared training leave to the run, with its small matrices: the run answers with them."""
    monkeypatch.setenv("DRBENCHMARK_DISTRIBUTED_ON_CPU", "1")
    options = (*DECODER, "--method", "dora", "--epochs", "2", "--learning_rate", "0.02", "--gradient_accumulation_steps", "1")
    shared = run_recipe("frenchmedmcqa-mcqa", drawn_llama, *options, "--devices", "2", "--strategy", "ddp")
    result, state = shared.result, shared.result["trainer_state"]
    assert result["hardware"] == {"device": "cpu", "gpus": [], "processes": 2, "strategy": "ddp", "dtype": "float32"}
    assert (result["hyperparameters"]["method"], state["train_batch_size"], state["global_step"]) == ("dora", 2, 6)
    assert result["validation"] == {"metric": "loss", "score": state["best_metric"]} and state["best_metric"] == min(losses_of(shared))
    # What is kept is what the processes trained, the matrices with their magnitudes: the model answers with it as the run did
    kept = shared.directory / "models" / shared.run_files[0].stem
    assert result["model_name"] == f"../models/{kept.name}" and [path.name for path in (shared.directory / "models").iterdir()] == [kept.name]
    assert answers_of_what_was_kept(shared, drawn_llama) == result["answers"]["texts"] and "Traceback" not in shared.log
    # The model that answered is the one that the processes trained: the one that a run which trains nothing asks writes other answers
    untrained = run_recipe("frenchmedmcqa-mcqa", drawn_llama, *DECODER)
    assert len(result["answers"]["texts"]) == N_TEST and result["answers"]["texts"] != untrained.result["answers"]["texts"]


def test_dora_on_the_layers_of_a_gpt2(run_recipe, tiny_decoder):
    """A recent peft adds the matrices of `dora` to the layers of a GPT-2. Its first versions that have DoRA fail on them: the run says so in one sentence, and writes nothing."""
    import peft

    run = run_recipe("cas-cls", tiny_decoder, *DECODER, "--method", "dora")
    if conftest.dora_of_gpt2():
        assert run.returncode == 0 and (run.result["hyperparameters"]["method"], run.result["trainer_state"]["epoch"]) == ("dora", 1)
        assert len(run.result["answers"]["texts"]) == N_TEST
    else:
        assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
        said = run.log.strip().splitlines()[-1]
        assert said.startswith(f"`dora`: peft {peft.__version__} cannot add its matrices to the layers of {tiny_decoder}, which are the ones of GPT-2 (")
        assert said.endswith("A later version of peft can: `pip install -U \"peft<1\"`. `lora` trains small matrices on these layers.")


def test_qlora_stops_on_a_machine_that_cannot_load_four_bits(run_recipe, tiny_decoder):
    """The weights of 4 bits need a library and a GPU of NVIDIA: without them the run says so in one sentence, and writes nothing."""
    run = run_recipe("cas-cls", tiny_decoder, *DECODER, "--method", "qlora")
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    said = run.log.strip().splitlines()[-1]
    assert said.startswith("`qlora` loads the weights of the model in 4 bits ") and said.endswith("`lora` trains the same matrices on the weights as they are.")


def test_examples_that_the_model_cannot_read_whole_are_not_learned(run_recipe, tiny_decoder, tmp_path_factory):
    """A training set whose prompts all have more tokens than the model reads leaves nothing to learn: the run says so, and trains nothing."""
    file = tmp_path_factory.mktemp("prompts") / "long.yaml"
    file.write_text("long:\n  user: \"{{ (question ~ ' ') * 400 }}\"\n", encoding="utf-8")
    run = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--method", "lora", "--prompt", str(file))
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    lines = run.log.strip().splitlines()
    assert lines[-1] == "No example of the training set is left to train the model: it reads 4096 tokens, and each of them has more with its answer."
    assert any(line.endswith("12 of the 12 examples of the training set are left out: the model reads 4096 tokens, and they have more with their answers.") for line in lines)


def test_model_without_a_chat_template_continues_a_text(run_recipe, decoder_of):
    """A model that has no chat template is given the prompt as a text, which ends with what begins an answer."""
    result = run_recipe("frenchmedmcqa-mcqa", decoder_of("B", chat_template=None), *DECODER).result
    assert result["prompt"]["chat_template"] is False and result["prompt"]["answer"] == "Réponse :"
    assert result["predictions"]["system_predictions"] == ["b"] * N_TEST


def test_prompt_of_a_run_is_the_one_that_is_asked_for(run_recipe, tiny_decoder, tmp_path_factory):
    """Another prompt is another run of the task: its results have what the prompt has, and the model generates what the prompt allows."""
    file = tmp_path_factory.mktemp("prompts") / "mine.yaml"
    file.write_text("short:\n  user: '{{ question }} A, B, C, D ou E ?'\n  max_new_tokens: 2\n", encoding="utf-8")
    default, short = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER), run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--prompt", str(file))
    result = short.result
    assert result["hyperparameters"]["prompt"] == "short" and result["hyperparameters"]["prompt_digest"] != default.result["hyperparameters"]["prompt_digest"]
    assert result["prompt"] == {
        "name": "short", "file": str(file), "digest": result["hyperparameters"]["prompt_digest"], "system": None,
        "user": "{{ question }} A, B, C, D ou E ?", "answer": "Réponse :", "max_new_tokens": 2, "chat_template": True}
    assert result["answers"]["texts"] == ["AA"] * N_TEST and result["predictions"]["system_predictions"] == ["a"] * N_TEST
    assert short.run_files[0].name != default.run_files[0].name
    # By its name in the file of the task, the first prompt is the run that names none
    named = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--prompt", "default")
    assert named.run_files[0].name == default.run_files[0].name


def test_prompt_that_the_model_cannot_read_whole_has_no_answer(run_recipe, tiny_decoder, tmp_path_factory):
    """A model reads a number of tokens, with the ones that it generates: an example whose prompt is longer has no answer, which is a wrong prediction."""
    file = tmp_path_factory.mktemp("prompts") / "long.yaml"
    file.write_text("long:\n  user: '{{ question }}'\n  max_new_tokens: 4096\n", encoding="utf-8")
    run = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--prompt", str(file))
    result = run.result
    assert result["answers"] == {"texts": [None] * N_TEST, "unread": N_TEST, "too_long": N_TEST}
    assert result["predictions"]["system_predictions"] == [None] * N_TEST and result["metrics"] == {"hamming_score": 0.0, "exact_match": 0.0}
    assert f"{N_TEST} of the {N_TEST} examples have a prompt that the model cannot read whole: it reads 4096 tokens, with the ones of its answer. They have no answer." in run.log
    assert f"Answers that could not be read: {N_TEST} of {N_TEST}" in run.log


def test_number_of_examples_of_a_try(run_recipe, tiny_decoder):
    result = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--max_test_samples", "4", "--max_train_samples", "2").result
    assert len(result["answers"]["texts"]) == len(result["predictions"]["identifiers"]) == 4
    # What limits a training is not used
    assert (result["hyperparameters"]["max_test_samples"], result["hyperparameters"]["max_train_samples"]) == (4, None)


def test_run_of_a_decoder_on_the_cpu(run_recipe, tiny_decoder):
    result = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--devices", "cpu").result
    assert result["hardware"] == {"device": "cpu", "gpus": [], "processes": 1, "strategy": None, "dtype": "float32"}
    assert result["predictions"]["system_predictions"] == ["a"] * N_TEST


def test_run_of_a_decoder_already_computed_shows_what_it_showed_when_it_ended(run_recipe, tiny_decoder, synthetic_data):
    """Started again, a run asks nothing to its model: it writes the scores of its test set as its first run did, with the answers that it could not read."""
    run = run_recipe("cas-cls", tiny_decoder, *DECODER)
    printed = run.log.splitlines()
    first, last = printed.index(f"Test set: {N_TEST} examples"), printed.index(f"Results: runs/{run.run_files[0].name}")
    assert printed[last - 1] == f"Answers that could not be read: {N_TEST} of {N_TEST}"
    written = os.stat(run.run_files[0]).st_mtime_ns

    arguments = ["--data_dir", f"{synthetic_data}/", "--output_dir", f"{run.directory / 'models'}/", "--run_dir", f"{run.directory / 'runs'}/",
                 "--offline", "True", "--seed", "0", "--epochs", "1", *DECODER]
    again = run_command(Task("cas-cls").command(tiny_decoder) + arguments, cwd=run.directory)
    assert again.returncode == 0, again.stdout + again.stderr
    configuration = next(line for line in printed if line.startswith("Configuration: "))
    assert again.stdout.splitlines() == [configuration, f"This configuration was already computed (seed: 0, model: {tiny_decoder}).", "", *printed[first:last + 1]]
    assert "Zero-shot: " not in again.stdout + again.stderr and os.stat(run.run_files[0]).st_mtime_ns == written


def test_prompt_that_names_what_the_task_does_not_give_stops_the_run(run_recipe, tiny_decoder, tmp_path_factory):
    """The column of the right answers is not given to a template: a prompt that names it stops the run, which writes no result."""
    file = tmp_path_factory.mktemp("prompts") / "leak.yaml"
    file.write_text("leak:\n  user: '{{ question }} ({{ correct_answers }})'\n", encoding="utf-8")
    run = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER, "--prompt", str(file))
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    assert run.log.strip().splitlines()[-1] == (
        f"{file}, prompt `leak`: 'correct_answers' is undefined. The template is given `question`, `answer_a`, `answer_b`, `answer_c`, `answer_d`, `answer_e`, `labels`: "
        "the columns that the task gives to read, and the names of its classes.")


def test_results_of_a_decoder_are_read_as_the_ones_of_a_run(run_recipe, tiny_decoder):
    """What reads the runs reads the one of a decoder: it has no model of its own, since it trained nothing, and no score of a validation set."""
    from drbenchmark.train import runs

    run = run_recipe("frenchmedmcqa-mcqa", tiny_decoder, *DECODER)
    read = runs.read_run(str(run.run_files[0]))
    assert (read.task, read.model, read.seed, read.train_ratio) == ("frenchmedmcqa-mcqa", str(tiny_decoder), 0, 1.0)
    assert (read.model_dir, read.missing, read.validation, read.validation_metric, read.limits) == (None, "not trained (zero_shot)", None, None, {})
    assert read.metrics == read_json(run.run_files[0])["metrics"] and runs.best_run([read]) is None
