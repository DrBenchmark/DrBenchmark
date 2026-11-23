"""The run of a decoder that is not trained: it is asked for its answer to each example of the test set, and its answers are scored.

- `zero_shot`: the model is given the prompt of the run for an example, and nothing else.

The run reads one prompt, writes what the model is given for each example, reads the prediction
that each answer gives, and computes the scores of its task: the ones that a fine-tuned model has,
on the same test set. An answer that cannot be read is a wrong prediction, and the run says how
many there are. The results of the run have its prompt and every answer as the model wrote it.
"""

import logging
import sys

from tqdm.auto import tqdm

from . import generation, of, prompts
from ...train import display, trainer as training

# Where no progress bar is drawn, in the log of a job, the number of the example is written every so many examples
EXAMPLES = 500


def answers_of(model, tokenizer, prompt, task, examples, labels):
    """What the model answers for each example: its text, None for an example whose prompt the model cannot read whole."""
    template = prompts.compiled(prompt)
    bar = tqdm(total=len(examples), desc="Test set", unit=" examples", disable=None)
    answers = []
    for number, example in enumerate(examples, start=1):
        asked = prompts.rendered(prompt, template, prompts.values_of(task, example, labels))
        text, add_special_tokens = generation.text_of(tokenizer, asked, prompt.system, prompt.answer)
        answers.append(generation.answer_to(model, tokenizer, text, add_special_tokens, prompt.max_new_tokens))
        bar.update(1)
        if bar.disable and number % EXAMPLES == 0 and number < len(examples):
            display.write(f"        example {number} of {len(examples)}")
    bar.close()
    return answers


def predictions_of(task, answers, labels):
    """The prediction that each answer gives, as the kind of the task reads it: None for an example that has no answer, and for an answer that cannot be read.

    What a model wrote as its thoughts, before its answer, is not read.
    """
    kind = of(task)
    return [None if answer is None else kind.read(task, generation.without_thoughts(answer), labels) for answer in answers]


def zero_shot(task, args=None):
    """Ask a decoder for its answer to each example of the test set, with the prompt of the run, and write the results of the run.

    `args` are the arguments of the run, when what starts it read them: the ones of the command line otherwise.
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

    tokenizer, model, run.hardware = generation.load(args)
    display.write(f"Zero-shot: {len(test)} examples of the test set, prompt `{prompt.name}` of {display.shown_path(prompt.file)}")
    try:
        answers = answers_of(model, tokenizer, prompt, task, test, labels)
    except prompts.PromptError as error:
        sys.exit(str(error))

    references = [task.reference(example, labels, test.features) for example in test]
    predictions = predictions_of(task, answers, labels)
    too_long = sum(answer is None for answer in answers)
    unread = sum(prediction is None for prediction in predictions)
    if too_long:
        logging.warning(
            f"{too_long} of the {len(test)} examples have a prompt that the model cannot read whole: it reads {generation.context_of(model)} tokens, "
            "with the ones of its answer. They have no answer.")

    training.write_results(
        run,
        metrics=task.metrics(references, predictions, labels),
        identifiers=list(test[task.id_column]),
        real_labels=references,
        system_predictions=predictions,
        loaded=model,
        answers={"texts": answers, "unread": unread, "too_long": too_long},
        prompt={**prompt.described(), "chat_template": tokenizer.chat_template is not None},
    )
