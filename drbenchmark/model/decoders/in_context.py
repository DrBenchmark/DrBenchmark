"""The run of a decoder that is not trained: it is asked for its answer to each example of the test set, and its answers are scored.

- `zero_shot`: the model is given the prompt of the run for an example, and nothing else.
- `one_shot`, `few_shot`: the model is first shown examples of the training set, each with its
  answer. One example, or the number that the run gives. They are chosen as the run says, see
  `shots`: with its seed, the same ones before every example of the test set, and another seed
  shows other examples; so that they balance the classes; or, for each example of the test set,
  the ones that are the closest to it for an encoder.

The run reads one prompt, writes what the model is given for each example, reads the prediction
that each answer gives, and computes the scores of its task: the ones that a fine-tuned model has,
on the same test set. An answer that cannot be read is a wrong prediction, and the run says how
many there are. The results of the run have its prompt, the examples that it showed, and every
answer as the model wrote it.

A model that may think before its answer is asked for its answer alone, unless the run gives it
tokens to think with, `--thinking`: it then writes its thoughts first, within this number of
tokens, and its answer after them (`generation.answer_after_thoughts`). The results of the run
also have the thoughts of each answer.

A run that shows examples is also asked about the test set of other tasks, `--test`: with its
prompt and after its examples, see `elsewhere`.
"""

import logging
import sys

from tqdm.auto import tqdm

from . import generation, in_results, max_new_tokens, of, prompts, same, shots, values
from .. import methods
from ...train import display, trainer as training

# Where no progress bar is drawn, in the log of a job, the number of the example is written every so many examples
EXAMPLES = 500
# What a run is called, by the number of examples that it shows: several for any other number
NAMES = {None: "Zero-shot", 1: "One-shot"}


def shown_examples(task, train, number, seed, selection=None, labels=None):
    """The examples of the training set that a run shows before every example of its test set, in the order it shows them: their numbers in the training set.

    The ones whose identifier, hashed with the seed, comes first. The choice does not depend on
    what draws random numbers, on its version or on the machine, and the examples of a run that
    shows fewer of them are the first ones of a run that shows more, with the same seed. A run
    that balances the classes takes them in the same order: see `shots.chosen`.
    """
    return shots.chosen(task, train, number, seed, selection, labels)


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


def as_shown(task, prompt, train, labels):
    """What gives an example of the training set as a run shows it to its model, from its number in the training set: {identifier, asked, answer}.

    `asked` is what the prompt asks for the example, and `answer` its answer as the prompt writes it,
    or as the kind of the task does. The run stops when the answer of an example is not read as what
    it should be: the model would be shown answers that the run does not read in its own.
    """
    asked, written = prompts.compiled(prompt), prompts.compiled(prompt, "reference", of(task).REFERENCE)

    def shown(index):
        example = train[index]
        answer = answer_of(task, prompt, written, example, labels, train.features)
        return {"identifier": example[task.id_column], "asked": prompts.rendered(prompt, asked, prompts.values_of(task, example, labels)), "answer": answer}
    return shown


def shown_to_the_model(task, prompt, train, number, seed, labels, selection=None):
    """What a run shows to its model before every example of the test set: [{identifier, asked, answer}], for examples of the training set.

    The ones that its seed draws, or the ones that balance the classes with `selection`: see
    `as_shown` for what each of them is. The run stops when the training set does not have this
    number of examples.
    """
    if number > len(train):
        sys.exit(f"`--shots {number}`: the training set of the task has {len(train)} examples.")
    shown = as_shown(task, prompt, train, labels)
    return [shown(index) for index in shown_examples(task, train, number, seed, selection, labels)]


def shown_to_each(task, prompt, train, test, number, labels, args):
    """What a `semantic` run shows to its model before each example of the test set, and what describes its encoder.

    For each example of the test set, [{identifier, asked, answer}]: the examples of the training set
    that are the closest to it for the encoder of the run, the closest one last. See `shots.closest_examples`,
    which stops the run when the training set does not have this number of examples.
    """
    of_each, encoder = shown_to_each_of(task, prompt, train, [test], number, labels, args)
    return of_each[0], encoder


def shown_to_each_of(task, prompt, train, tests, number, labels, args):
    """`shown_to_each` for several test sets: what is shown before each example of each of them, and what describes the encoder.

    The encoder is loaded once, and what a test set is shown does not depend on the other ones:
    see `shots.closest_examples_of_each`. The test sets of the other tasks that a run is asked
    about, `--test`, are read with its own.
    """
    if number > len(train):
        sys.exit(f"`--shots {number}`: the training set of the task has {len(train)} examples.")
    closest, encoder = shots.closest_examples_of_each(task, train, tests, number, args)
    shown = as_shown(task, prompt, train, labels)
    # An example of the training set is often among the closest ones of several examples: it is written once
    written = {index: shown(index) for index in sorted({index for of_a_set in closest for of_an_example in of_a_set for index in of_an_example})}
    return [[[written[index] for index in of_an_example] for of_an_example in of_a_set] for of_a_set in closest], encoder


def answers_of(model, tokenizer, prompt, task, examples, labels, shown=(), of_each=None, thinking=None, thoughts=None, described="Test set"):
    """What the model answers for each example: its text, None for an example whose prompt the model cannot read whole.

    `shown` are the examples that the model reads before each of them, as `shown_to_the_model` gives
    them: or `of_each` has the ones of each example, as `shown_to_each` gives them.

    `thinking` is the number of tokens that the model is given to think with before each answer,
    for a run that gives it some: the list `thoughts` then gets, for each example, what the model
    wrote before its answer, None when it wrote no thought, and whether its thoughts were ended for it.
    `described` is what the examples are, for what shows how far the model is.
    """
    template = prompts.compiled(prompt)
    bar = tqdm(total=len(examples), desc=described, unit=" examples", disable=None)
    answers = []
    for number, example in enumerate(examples, start=1):
        before = [(one["asked"], one["answer"]) for one in (shown if of_each is None else of_each[number - 1])]
        asked = prompts.rendered(prompt, template, prompts.values_of(task, example, labels))
        text, add_special_tokens = generation.text_of(tokenizer, asked, prompt.system, prompt.answer, before, thinking=bool(thinking))
        if thinking:
            answer, thought, ended_for_it = generation.answer_after_thoughts(model, tokenizer, text, add_special_tokens, max_new_tokens(task, prompt, example), thinking)
            if thoughts is not None:
                thoughts.append((thought, ended_for_it))
        else:
            answer = generation.answer_to(model, tokenizer, text, add_special_tokens, max_new_tokens(task, prompt, example))
        answers.append(answer)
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
    none, one, or the number of the run, chosen as the run says. `args` are the arguments of the
    run, when what starts it read them: the ones of the command line otherwise.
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
    # The examples that the model is shown, as the results of the run have them: the same ones before every example of the test
    # set, with their answers as the model reads them, or the ones of each example, by their identifiers, with the encoder that chose them
    selection, shown, of_each, written = getattr(args, "shot_selection", None), [], None, {}
    examples = f"{args.shots} example{'s' if args.shots and args.shots > 1 else ''} of the training set"
    after = ""
    # What a `semantic` run shows before each example of the test set of the other tasks that it is asked about, `--test`
    elsewhere = None
    try:
        if args.shots and selection == methods.SEMANTIC:
            from . import elsewhere as tested_elsewhere

            # The encoder reads the sets before the model of the run is loaded: it leaves the memory of the device to it. The
            # test sets of the other tasks are read with the one of the run: the encoder is loaded once
            others = tested_elsewhere.examples_of(args, task, labels)
            if others:
                elsewhere, encoder = tested_elsewhere.shown_to_each_of(task, prompt, dataset["train"], {None: test, **others}, args.shots, labels, args)
                of_each = elsewhere.pop(None)
            else:
                of_each, encoder = shown_to_each(task, prompt, dataset["train"], test, args.shots, labels, args)
            elsewhere = tested_elsewhere.Semantic(elsewhere or {}, encoder)
            written = {"shots": {"encoder": encoder, "identifiers": [[example["identifier"] for example in of_one] for of_one in of_each]}}
            after = f"each after the {examples} that {'are' if args.shots > 1 else 'is'} the closest to it for {args.shot_encoder}, "
        elif args.shots:
            shown = shown_to_the_model(task, prompt, dataset["train"], args.shots, args.seed, labels, selection)
            written = {"shots": {"identifiers": [example["identifier"] for example in shown], "answers": [example["answer"] for example in shown]}}
            after = f"each after {examples}{' that balance its classes' if selection == methods.BALANCED else ''}, "
    except prompts.PromptError as error:
        sys.exit(str(error))

    tokenizer, model, run.hardware = generation.load(args)
    thinking = getattr(args, "thinking", None)
    if thinking and tokenizer.chat_template is None:
        sys.exit(f"`--thinking {thinking}`: {args.model} has no chat template, and continues the text that it is given. "
                 "A model is asked to think before its answer by its chat template.")
    # Which examples are shown is in the results of the run: an identifier may be as long as a line
    thoughts = f", after at most {thinking} tokens of thoughts" if thinking else ""
    display.write(f"{NAMES.get(args.shots, 'Few-shot')}: {len(test)} examples of the test set, {after}prompt `{prompt.name}` of {display.shown_path(prompt.file)}{thoughts}")
    write_answers(run, task, model, tokenizer, prompt, test, labels, shown, of_each=of_each, elsewhere=elsewhere, **written)


def read_answers(model, tokenizer, prompt, task, examples, labels, shown=(), of_each=None, thinking=None, described="Test set"):
    """Ask a model for its answer to each example and read its answers: the prediction of each example, and what the results have of the answers.

    A prediction is None for an example that has no answer, and for an answer that cannot be read.
    The results have every answer as the model wrote it, `texts`, the number of the ones that could
    not be read, `unread`, and of the examples whose prompt the model cannot read whole, `too_long`;
    with the thoughts of each answer, for a run that gives its model tokens to think with. The run
    says how many examples have no answer, and how many thoughts were ended for the model.

    `PromptError` for a prompt that cannot be written for an example.
    """
    thoughts = []
    answers = answers_of(model, tokenizer, prompt, task, examples, labels, shown, of_each, thinking, thoughts, described)
    predictions = predictions_of(task, answers, labels, examples)
    too_long = sum(answer is None for answer in answers)
    unread = sum(prediction is None for prediction in predictions)
    of_the_thoughts = {}
    if thinking:
        ended_for_the_model = sum(ended for _, ended in thoughts)
        of_the_thoughts = {"thoughts": [thought for thought, _ in thoughts], "thoughts_ended_for_the_model": ended_for_the_model}
        if ended_for_the_model:
            logging.warning(
                f"{ended_for_the_model} of the {len(examples)} examples have thoughts that the model did not end within their tokens, {thinking} at most: they were "
                "ended for it, and it answered after them. `--thinking` gives them more tokens, and a prompt that is long for the model leaves them fewer.")
    if too_long:
        logging.warning(
            f"{too_long} of the {len(examples)} examples have a prompt that the model cannot read whole: it reads {generation.context_of(model)} tokens, "
            f"with the ones of its {'thoughts and of its ' if thinking else ''}answer. They have no answer.")
    return predictions, {"texts": answers, "unread": unread, "too_long": too_long, **of_the_thoughts}


def write_answers(run, task, model, tokenizer, prompt, test, labels, shown=(), kept=None, of_each=None, elsewhere=None, **more):
    """Ask a model for its answer to each example of the test set, read and score its answers, and write the results of the run.

    `shown` are the examples that the model reads before each of them, or `of_each` the ones of each
    example, and `more` what the run has of its own in its results: the examples that it showed, or
    the state of its training. `kept` is the directory where a run that trained its model wrote what
    it trained: what describes it is written there, with the scores of the run.

    The model is then asked about the test set of the other tasks that the run names, `--test`,
    before the results of the run are written: a run whose results are there is tested. `elsewhere`
    has what a `semantic` run shows before each of their examples. See `elsewhere`.
    """
    from . import elsewhere as tested_elsewhere

    # A run that trains its model teaches it to write its answer after its prompt: only a run that asks a model as it is gives it tokens to think with
    thinking = getattr(run.args, "thinking", None)
    try:
        predictions, of_the_answers = read_answers(model, tokenizer, prompt, task, test, labels, shown, of_each, thinking)
    except prompts.PromptError as error:
        sys.exit(str(error))

    references = [task.reference(example, labels, test.features) for example in test]
    metrics = task.metrics(references, predictions, labels)
    described = {**prompt.described(), "chat_template": tokenizer.chat_template is not None}
    if kept is not None:
        training.describe_decoder(
            run, model, described, metrics, kept, validation=more.get("validation"), answers={"examples": len(test), "unread": of_the_answers["unread"]})
    # What the evaluations of the model on the other tasks show comes after the scores of the run
    shown_after = []
    training.write_results(
        run,
        metrics=metrics,
        kept=kept,
        identifiers=list(test[task.id_column]),
        real_labels=[in_results(task, reference, labels) for reference in references],
        system_predictions=[in_results(task, prediction, labels) for prediction in predictions],
        loaded=model,
        before=tested_elsewhere.during(run, task, model, tokenizer, prompt, labels, shown, elsewhere, shown_after.append),
        answers=of_the_answers,
        prompt=described,
        **more,
    )
    for line in shown_after:
        display.write(line)
