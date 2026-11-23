"""End-to-end tests of the runs of a decoder: each task that has prompts is answered by a small decoder, on synthetic data.

The script of a task is started as the command that trains starts it. The small decoder always writes
the same token: what a run reads in its answers, and the scores that it computes, are known.
"""

import os

import pytest

import conftest
import synthetic
from helpers import ALL_TASKS, RECIPES, Task, close, load_module, read_json, run_command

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
    assert result["prompt"]["file"] == hyperparameters["prompt_file"] == f"recipes/{task.recipe}/prompts/{task.config_path.name}"
    assert hyperparameters["config"] == f"recipes/{task.recipe}/yaml/{task.config_path.name}"

    # What the model wrote for each example, as it wrote it: the same token, as many times as it may generate
    predictions, answers = result["predictions"], result["answers"]
    assert answers["texts"] == ["A" * 32] * N_TEST and answers["too_long"] == 0
    references, labels = references_of(task, synthetic_data)
    assert predictions["identifiers"] == list(synthetic.test_set(synthetic_data, task.recipe, task.subset)[defined(task).id_column])
    assert predictions["real_labels"] == references
    # `A` is the first answer of a question, and the name of no class
    expected = ["a" if "a" in getattr(defined(task), "letters", ()) else None] * N_TEST
    assert predictions["system_predictions"] == expected and answers["unread"] == expected.count(None)
    assert close(result["metrics"], defined(task).metrics(references, expected, labels))

    # What the run shows: what it asks, then the scores of its test set, as a run that trains
    printed = run.log.splitlines()
    assert f"Zero-shot: {N_TEST} examples of the test set, prompt `default` of {prompt.file}" in printed
    scores = printed.index(f"Test set: {N_TEST} examples")
    assert printed[scores + 3:scores + 5] == [f"Answers that could not be read: {expected.count(None)} of {N_TEST}", f"Results: runs/{run.run_files[0].name}"]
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


def test_task_without_prompts_is_refused_to_a_decoder(run_recipe, tiny_decoder):
    """A task that has no prompt stops the script when its arguments are read: with one sentence, and nothing is loaded."""
    run = run_recipe("cas-pos", tiny_decoder, *DECODER)
    assert run.returncode == 1 and run.run_files == []
    assert run.log.strip() == (
        f"A decoder has no prompt for this task: {RECIPES / 'cas' / 'prompts' / 'pos.yaml'} is not there. The prompts of a task are written in this file, "
        "which gives each of them a name, then its texts, `user` and `system`.")


def test_task_that_no_decoder_answers_is_said_when_it_is_given_prompts(run_recipe, tiny_decoder, tmp_path_factory):
    """Prompts are not enough for a task whose answers nothing reads: the script says that the task has nothing for a decoder."""
    file = tmp_path_factory.mktemp("prompts") / "pos.yaml"
    file.write_text("tags:\n  user: \"{{ tokens | join(' ') }}\"\n", encoding="utf-8")
    run = run_recipe("cas-pos", tiny_decoder, *DECODER, "--prompt", str(file))
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    assert run.log.strip().splitlines()[-1] == "cas-pos has nothing for a decoder to do: its task, Task, names no module of `drbenchmark.model.decoders` (`decoder`)."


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
