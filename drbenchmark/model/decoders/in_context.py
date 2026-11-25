"""The run of a decoder that is not trained: it is asked for its answer to each example of the test set, and its answers are scored.

- `zero_shot`: the model is given the prompt of the run for an example, and nothing else.
- `one_shot`, `few_shot`: the model is first shown examples of the training set, each with its
  answer. One example, or the number that the run gives: the same ones before every example of the
  test set. They are chosen with the seed of the run: another seed shows other examples.

The run reads one prompt, writes what the model is given for each example, reads the prediction
that each answer gives, and computes the scores of its task: the ones that a fine-tuned model has,
on the same test set. An answer that cannot be read is a wrong prediction, and the run says how
many there are. The results of the run have its prompt, the examples that it showed, and every
answer as the model wrote it.
"""

import hashlib
import logging
import sys

from tqdm.auto import tqdm

from . import generation, in_results, max_new_tokens, of, prompts, same, values
from ...train import display, trainer as training

# Where no progress bar is drawn, in the log of a job, the number of the example is written every so many examples
EXAMPLES = 500
# What a run is called, by the number of examples that it shows: several for any other number
NAMES = {None: "Zero-shot", 1: "One-shot"}


def shown_examples(task, train, number, seed):
    """The examples of the training set that a run shows to its model, in the order it shows them: their numbers in the training set.

    The ones whose identifier, hashed with the seed, comes first. The choice does not depend on
    what draws random numbers, on its version or on the machine, and the examples of a run that
    shows fewer of them are the first ones of a run that shows more, with the same seed.
    """
    identifiers = list(train[task.id_column])
    ranked = sorted(range(len(identifiers)), key=lambda index: (hashlib.sha256(f"{seed}|{identifiers[index]}".encode()).hexdigest(), index))
    return ranked[:number]


def answer_of(task, prompt, written, example, labels, features):
    """The answer of an annotated example as a model reads it, or learns to write it: `written` is the template that writes it.

    The run stops when this answer is not read as what should be predicted for the example: the
    model would be shown, or taught, answers that the run does not read in its own.
    """
    reference = task.reference(example, labels, features)
    answer = prompts.rendered(prompt, written, {**prompts.values_of(task, example, labels), "reference": reference, **values(task, example, reference)})
    if not same(task, of(task).read(task, answer, labels, example), reference):
        sys.exit(
            f"{prompt.file}, prompt `{prompt.name}`: the answer of the example {example[task.id_column]} of the training set is written {answer!r}, "
            f"which is not read as {reference!r}. `reference` is how the answer of an example is written for the model.")
    return answer


def shown_to_the_model(task, prompt, train, number, seed, labels):
    """What a run shows to its model before each example of the test set: [{identifier, asked, answer}], for examples of the training set.

    `asked` is what the prompt asks for the example, and `answer` its answer as the prompt writes it,
    or as the kind of the task does. The run stops when the training set does not have this number of
    examples, and when the answer of an example is not read as what it should be: the model would be
    shown answers that the run does not read in its own.
    """
    if number > len(train):
        sys.exit(f"`--shots {number}`: the training set of the task has {len(train)} examples.")
    asked, written = prompts.compiled(prompt), prompts.compiled(prompt, "reference", of(task).REFERENCE)
    shown = []
    for index in shown_examples(task, train, number, seed):
        example = train[index]
        answer = answer_of(task, prompt, written, example, labels, train.features)
        shown.append({"identifier": example[task.id_column], "asked": prompts.rendered(prompt, asked, prompts.values_of(task, example, labels)), "answer": answer})
    return shown


def answers_of(model, tokenizer, prompt, task, examples, labels, shown=()):
    """What the model answers for each example: its text, None for an example whose prompt the model cannot read whole.

    `shown` are the examples that the model reads before each of them, as `shown_to_the_model` gives them.
    """
    template = prompts.compiled(prompt)
    before = [(example["asked"], example["answer"]) for example in shown]
    bar = tqdm(total=len(examples), desc="Test set", unit=" examples", disable=None)
    answers = []
    for number, example in enumerate(examples, start=1):
        asked = prompts.rendered(prompt, template, prompts.values_of(task, example, labels))
        text, add_special_tokens = generation.text_of(tokenizer, asked, prompt.system, prompt.answer, before)
        answers.append(generation.answer_to(model, tokenizer, text, add_special_tokens, max_new_tokens(task, prompt, example)))
        bar.update(1)
        if bar.disable and number % EXAMPLES == 0 and number < len(examples):
            display.write(f"        example {number} of {len(examples)}")
    bar.close()
    return answers


def predictions_of(task, answers, labels, examples=None):
    """The prediction that each answer gives, as the kind of the task reads it: None for an example that has no answer, and for an answer that cannot be read.

    What a model wrote as its thoughts, before its answer, is not read. `examples` are the examples
    that the answers are the ones of: a kind may read an answer with its example, as the labels of
    the words of a sentence.
    """
    kind = of(task)
    examples = [None] * len(answers) if examples is None else examples
    return [None if answer is None else kind.read(task, generation.without_thoughts(answer), labels, example) for answer, example in zip(answers, examples)]


def answer(task, args=None):
    """Ask a decoder for its answer to each example of the test set, with the prompt of the run, and write the results of the run.

    The model is first shown the examples of the training set that the method of the run shows:
    none, one, or the number of the run. `args` are the arguments of the run, when what starts it
    read them: the ones of the command line otherwise.
    """
    run = training.start(task.dataset, task=task, args=args)
    args, dataset = run.args, run.dataset
    try:
        prompt = prompts.of_a_run(args)
    except prompts.PromptError as error:
        sys.exit(str(error))

    labels = task.label_names(dataset)
    run.labels = labels
    test = dataset["test"]
    if args.max_test_samples:
        test = training.at_most(test, args.max_test_samples, "max_test_samples", "test")
    try:
        shown = shown_to_the_model(task, prompt, dataset["train"], args.shots, args.seed, labels) if args.shots else []
    except prompts.PromptError as error:
        sys.exit(str(error))

    tokenizer, model, run.hardware = generation.load(args)
    # Which examples are shown is in the results of the run: an identifier may be as long as a line
    after = f"each after {len(shown)} example{'s' if len(shown) > 1 else ''} of the training set, " if shown else ""
    display.write(f"{NAMES.get(args.shots, 'Few-shot')}: {len(test)} examples of the test set, {after}prompt `{prompt.name}` of {display.shown_path(prompt.file)}")
    # The examples that the model was shown, with their answers as it read them
    shots = {"shots": {"identifiers": [example["identifier"] for example in shown], "answers": [example["answer"] for example in shown]}} if shown else {}
    write_answers(run, task, model, tokenizer, prompt, test, labels, shown, **shots)


def write_answers(run, task, model, tokenizer, prompt, test, labels, shown=(), kept=None, **more):
    """Ask a model for its answer to each example of the test set, read and score its answers, and write the results of the run.

    `shown` are the examples that the model reads before each of them, and `more` what the run has
    of its own in its results: the examples that it showed, or the state of its training. `kept` is
    the directory where a run that trained its model wrote what it trained: what describes it is
    written there, with the scores of the run.
    """
    try:
        answers = answers_of(model, tokenizer, prompt, task, test, labels, shown)
    except prompts.PromptError as error:
        sys.exit(str(error))

    references = [task.reference(example, labels, test.features) for example in test]
    predictions = predictions_of(task, answers, labels, test)
    too_long = sum(answer is None for answer in answers)
    unread = sum(prediction is None for prediction in predictions)
    if too_long:
        logging.warning(
            f"{too_long} of the {len(test)} examples have a prompt that the model cannot read whole: it reads {generation.context_of(model)} tokens, "
            "with the ones of its answer. They have no answer.")

    metrics = task.metrics(references, predictions, labels)
    described = {**prompt.described(), "chat_template": tokenizer.chat_template is not None}
    if kept is not None:
        training.describe_decoder(run, model, described, metrics, kept, validation=more.get("validation"), answers={"examples": len(test), "unread": unread})
    training.write_results(
        run,
        metrics=metrics,
        kept=kept,
        identifiers=list(test[task.id_column]),
        real_labels=[in_results(task, reference, labels) for reference in references],
        system_predictions=[in_results(task, prediction, labels) for prediction in predictions],
        loaded=model,
        answers={"texts": answers, "unread": unread, "too_long": too_long},
        prompt=described,
        **more,
    )
