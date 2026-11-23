"""What a task is: the script of its recipe creates one, to train a model and to predict with it.

A task says what does not depend on the model: its dataset, what an example gives to read, what
should be predicted for it, and the scores of predictions. What an encoder does for a task of its
kind is in `drbenchmark.model.encoders`, which the task names: `encode` and `decode` are the
functions of the module of its kind, unless the task has its own. What a decoder does for it is in
`drbenchmark.model.decoders`, which the task names too. `train` does the run of a script, whatever
its model and its method: `drbenchmark.model.methods` is the one entry of the runs.

This module does not load the libraries that train.
"""


# What separates the labels of an example, when it has several, in a file
SEPARATOR = "|"


class Task:
    """A task of the benchmark, as the script of its recipe defines it.

    The script creates a task with what is specific to it, and trains a model for it:
    `TASK.train()`. `drbenchmark.predict` loads the same script to predict with a model that a run
    kept: what the model reads is built by the same code when it is trained and when it predicts.

    A prediction is what a person reads: the labels of the words of a sentence, the name of a
    class, the names of several classes, a score, or the letters of the right answers.
    """

    #: Name of the kind of task
    kind = None
    #: The module of `drbenchmark.model.encoders` that has what an encoder does for a task of this kind: None when an encoder does nothing for it
    encoder = None
    #: The module of `drbenchmark.model.decoders` that has what a decoder does for a task of this kind: None when a decoder does nothing for it
    decoder = None
    #: The columns of an example that the model reads, in their order: {column: "text" or "words"}
    inputs = {}
    #: The column of an annotated example that has what the model should predict
    reference_column = None
    #: The column that has the identifier of an example
    id_column = "id"
    #: Whether a prediction is one label for each word of the column `tokens`
    word_labels = False
    #: The names of the classes, for a task whose classes are not the ones of a column of its dataset
    labels = None

    @property
    def model_class(self):
        """Class of `transformers` that loads a model which was fine-tuned for the task."""
        return self._encoder().MODEL_CLASS

    def _encoder(self):
        """The module that has what an encoder does for the task: it loads the libraries that train."""
        from ..model import encoders

        return encoders.of(self)

    def train(self):
        """Do the run that the script of the task is started for: what its method does with its model, see `drbenchmark.model.methods`."""
        from ..model import methods

        methods.run(self)

    def encode(self, example, tokenizer, max_length, model_name=None):
        """What is given to the model for an example: its arguments in `inputs`, and what `decode` needs.

        `model_name` is the name of the model that is fine-tuned, as `model_of` gives it.
        """
        return self._encoder().encode(self, example, tokenizer, max_length, model_name)

    def decode(self, logits, encoded, labels):
        """The prediction for an example, from the output of the model for what `encode` returned."""
        return self._encoder().decode(self, logits, encoded, labels)

    def label_names(self, dataset):
        """The names of the labels of the task, in the order of its dataset: None for a task that has none, as a similarity score."""
        return None

    def reference(self, example, labels, features=None):
        """What a model should predict for an annotated example, in the form of a prediction.

        The classes of the example are numbers in a dataset, whose `features` name them, or
        names when the example is read from a file: `labels` are the names of the outputs of the model.
        """
        raise NotImplementedError

    def metrics(self, references, predictions, labels, identifiers=None):
        """The scores of predictions against references: the ones that a run computes on the test set.

        A prediction is None for an example that has none: the answer of a decoder that could not
        be read. It is a wrong prediction.
        """
        raise NotImplementedError


def tokens_of_a_text(tokenizer):
    """The tokens that some tasks write in the text which a model reads: the one that begins it, the one between two of its parts, and the one that ends it.

    The tasks that give a model several texts write them in one text, with the special tokens
    of the tokenizer: `cls_token`, `sep_token` and `eos_token`, as since the first scripts. A
    tokenizer that has no `cls_token` or no `sep_token`, as the one of EuroBERT, has a token that
    begins a text, `bos_token`, and one that ends it, `eos_token`: they are written in their
    place, where the word `None` would be.

    The token that ends the text is `eos_token` as the tokenizer gives it. A BERT tokenizer has
    none: its texts end with the word `None`, as in every run since the first scripts.
    """
    first = tokenizer.cls_token if tokenizer.cls_token is not None else tokenizer.bos_token
    between = tokenizer.sep_token if tokenizer.sep_token is not None else tokenizer.eos_token
    return first, between, tokenizer.eos_token


def model_of(args):
    """Name of the model that a run fine-tunes: the one of the HuggingFace Hub, or else the path of its directory."""
    return args.model


def name_outputs(model, labels):
    """Give the outputs of a model the names of the classes of its task: they are saved with the model."""
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {label: index for index, label in enumerate(labels)}


def class_names(features, column):
    """Names of the classes of a column of a dataset: None when the column is not one of classes, or is not known."""
    feature = features.get(column) if features else None
    if isinstance(feature, list):
        # A list of classes, for datasets<4
        feature = feature[0] if feature else None
    for candidate in (feature, getattr(feature, "feature", None)):
        names = getattr(candidate, "names", None)
        if names is not None:
            return list(names)
    return None


def name_of(value, names):
    """Name of a class that is given by its number, as in a dataset, or by its name, as in a file."""
    if isinstance(value, str):
        if value in names:
            return value
    elif 0 <= int(value) < len(names):
        return names[int(value)]
    raise ValueError(f"Unknown class {value!r}: the classes are {', '.join(repr(name) for name in names)}")
