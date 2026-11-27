"""What each kind of task does with its scores.

For a kind of task, four choices are made here, and nowhere else:

- the scores that are kept of a run, among the ones that it computes on the test set: they are
  collected, averaged and listed with the runs;
- the ones of them that the table of the benchmark shows;
- the score of the validation set that chooses the checkpoint which a run keeps;
- the scores of the validation set that a training shows at each epoch.

The kind of a task is read in its name: `ner` in `cas-ner_neg`.
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Score:
    """A score that is kept of a run."""
    # Its name in the scores that are collected, and in the tables
    name: str
    # Where it is in the metrics that the run wrote: the keys that lead to it
    path: tuple
    # Its name where the runs are listed
    short: str

    def of(self, metrics):
        """The score, in the metrics of a run."""
        value = metrics
        for key in self.path:
            value = value[key]
        return value


@dataclasses.dataclass(frozen=True)
class Kind:
    """A kind of task, by what is done with its scores."""
    # What the name of a task of this kind has: `pos` in `cas-pos`
    words: tuple
    # The scores that are kept of a run
    scores: tuple
    # The names of the ones that the table of the benchmark shows
    table: tuple
    # The score of the validation set that chooses the checkpoint, when the script of a task does not name another one
    checkpoint: str
    # What a run of this kind says of the epoch whose model it keeps, when the runs of the kind did not always keep this one
    kept_epoch: str = None
    # The scores of the validation set that a training shows at each epoch, by their names: every score that it computes when none is named
    validation: tuple = ()


TOKEN_CLASSIFICATION = Kind(
    words=("ner", "pos"),
    scores=(Score("overall_f1", ("overall_f1",), "f1"), Score("overall_accuracy", ("overall_accuracy",), "accuracy")),
    table=("overall_f1",),
    checkpoint="overall_f1",
)
# The model that a run keeps is the one of the epoch whose weighted F1, the score of the table, is the highest on the
# validation set. It was chosen on the accuracy of this set before: a run says which epoch it keeps, and the runs of these
# two choices are other runs, under other names
CLASSIFICATION = Kind(
    words=("cls",),
    scores=(Score("macro_f1", ("macro avg", "f1-score"), "macro_f1"), Score("weighted_f1", ("weighted avg", "f1-score"), "weighted_f1")),
    table=("weighted_f1",),
    checkpoint="weighted_f1",
    kept_epoch="highest weighted_f1",
)
# The name of a task does not say that it has several labels: its scores are the ones of a classification. Its runs always
# kept the epoch of the highest weighted F1 of their labels, which the validation of these tasks names in its own way: they
# say nothing of it, and keep their names
MULTI_LABEL_CLASSIFICATION = dataclasses.replace(CLASSIFICATION, words=(), checkpoint="f1_weighted", kept_epoch=None)
# The tasks of the benchmark whose examples have several labels
SEVERAL_LABELS = ("morfitt-cls", "deft2021-cls")
# The tasks of the benchmark whose questions have one right answer. Their Hamming score is their exact match ratio, the
# accuracy that chose their checkpoint: their runs keep the epoch that they kept, say nothing of it, and keep their names
ONE_ANSWER = ("mediqal-mcqa_mcqu", "medexpqa-mcqa", "frbmedqa-mcqa")
# The model that a run keeps is the one of the epoch whose Hamming score, the first score of the table, is the highest on
# the validation set. It was chosen on the accuracy of the classes that a question is answered with, which is its exact match
# ratio: a run says which epoch it keeps, and the runs of these two choices are other runs, under other names
MULTIPLE_CHOICE = Kind(
    words=("mcqa",),
    scores=(Score("hamming_score", ("hamming_score",), "hamming"), Score("exact_match", ("exact_match",), "exact_match")),
    table=("hamming_score", "exact_match"),
    checkpoint="hamming_score",
    kept_epoch="highest hamming_score",
    validation=("hamming_score", "exact_match"),
)
# The model that a run keeps is the one of the epoch whose EDRM, the first score of the table, is the highest on the
# validation set. It was chosen on the RMSE of this set before: the highest one, which the library that trains took for the
# best, then the lowest one. A run says which epoch it keeps: the runs of these three choices are other runs, under other names
SIMILARITY = Kind(
    words=("regr",),
    scores=(Score("edrm", ("EDRM",), "edrm"), Score("spearman_correlation_coef", ("spearman_correlation_coef",), "spearman")),
    table=("edrm", "spearman_correlation_coef"),
    checkpoint="edrm",
    kept_epoch="highest edrm",
)

# In the order their words are looked for in the name of a task
KINDS = (TOKEN_CLASSIFICATION, CLASSIFICATION, MULTIPLE_CHOICE, SIMILARITY)

# The scores of a validation set whose lowest value is the best one: an error. No kind chooses its checkpoint with one any
# more. The results of the runs of a similarity task that chose it with the RMSE still name it, and the script of a task
# may name one for its checkpoint
LOWER_IS_BETTER = frozenset({"rmse"})


def kind_of(task):
    """The kind of a task, from its name (`cas-ner_neg`) or from what follows its recipe (`ner_neg`): None when it does not say it."""
    detail = task.split("-")[-1]
    for kind in KINDS:
        if any(word in detail for word in kind.words):
            return kind
    return None


def kept_epoch_of(task):
    """What a run that fine-tunes an encoder for a task says of the epoch whose model it keeps: None for a task whose runs always kept the same one.

    The task is named as the benchmark names it, `cas-cls`. A task of one's own whose examples have
    several labels, which its name does not say, is taken for a classification: its runs say that they
    keep the epoch of their highest weighted F1, which is what they do. And the runs of questions of
    one's own say that they keep the epoch of their highest Hamming score, whatever the number of
    their right answers.
    """
    kind = MULTI_LABEL_CLASSIFICATION if task in SEVERAL_LABELS else kind_of(task)
    return None if kind is None or task in ONE_ANSWER else kind.kept_epoch


def scores_of(task, metrics):
    """The scores of a run that are kept for its task: {name: score}. None for a task whose name does not say its kind."""
    kind = kind_of(task)
    return {} if kind is None else {score.name: score.of(metrics) for score in kind.scores}


def shown_scores(metrics):
    """The scores of a run that are kept, by their short names, from its metrics alone: None when they are not the ones of a kind."""
    for kind in KINDS:
        try:
            return {score.short: score.of(metrics) for score in kind.scores}
        except (KeyError, TypeError):
            continue
    return None
