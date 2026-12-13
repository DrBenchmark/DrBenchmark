"""What each kind of task does with its scores.

For a kind of task, four choices are made here, and nowhere else:

- the scores that are kept of a run, among the ones that it computes on the test set: they are
  collected, averaged and listed with the runs;
- the ones of them that the table of the benchmark shows: the main scores of a task;
- the score of the validation set that chooses the checkpoint which a run keeps;
- the scores of the validation set that a training shows at each epoch.

A task may be given another main score, and a run another score for its checkpoint: `main_metric`
and `selection_metric`, among the arguments of a run. This module says which scores they may be:
the ones of the test set that are kept, with a few more of them, and the ones that a training
computes on its validation set.

The kind of a task is read in its name: `ner` in `cas-ner_neg`. Its name does not say everything:
the examples of a classification may have several labels, and questions one right answer or
several. The tasks of the table of the tasks that are such ones are listed here.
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
    # Where it is in the metrics of a run that was computed before the score had its name, for a score that had another one
    earlier: tuple = None

    def of(self, metrics):
        """The score, in the metrics of a run: under its name, or else under the one that it had before."""
        try:
            return self.read(metrics, self.path)
        except (KeyError, TypeError):
            if self.earlier is None:
                raise
            return self.read(metrics, self.earlier)

    @staticmethod
    def read(metrics, path):
        value = metrics
        for key in path:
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
    # The scores of the validation set that a training computes, by their names: each of them may choose the checkpoint of a run
    computed: tuple = ()
    # The scores of the test set that are not kept of a run, and that a task may still be given as its main score
    others: tuple = ()


TOKEN_CLASSIFICATION = Kind(
    words=("ner", "pos"),
    scores=(Score("overall_f1", ("overall_f1",), "f1"), Score("overall_accuracy", ("overall_accuracy",), "accuracy")),
    table=("overall_f1",),
    checkpoint="overall_f1",
    computed=("overall_precision", "overall_recall", "overall_f1", "overall_accuracy", "macro_f1"),
    others=(Score("overall_precision", ("overall_precision",), "precision"), Score("overall_recall", ("overall_recall",), "recall")),
)
# The tasks of the benchmark that label words whose script names the accuracy of the labels for its checkpoint, and not the F1
# of the entities: `metric_for_best_model="overall_accuracy"`
ON_THE_ACCURACY = (
    "deft2019-ner", "deft2021-ner", "e3c-ner_clinical", "e3c-ner_temporal", "mantragsc-ner_emea", "mantragsc-ner_medline", "mantragsc-ner_patents",
    "quaero-ner_emea", "quaero-ner_medline")
# The model that a run keeps is the one of the epoch whose weighted F1, the score of the table, is the highest on the
# validation set. It was chosen on the accuracy of this set before: a run says which epoch it keeps, and the runs of these
# two choices are other runs, under other names
CLASSIFICATION = Kind(
    words=("cls",),
    scores=(Score("macro_f1", ("macro avg", "f1-score"), "macro_f1"), Score("weighted_f1", ("weighted avg", "f1-score"), "weighted_f1")),
    table=("weighted_f1",),
    checkpoint="weighted_f1",
    kept_epoch="highest weighted_f1",
    computed=("accuracy", "weighted_f1", "precision", "recall"),
    others=(Score("accuracy", ("accuracy",), "accuracy"),),
)
# The name of a task does not say that it has several labels: its scores are the ones of a classification. Its runs always
# kept the epoch of the highest weighted F1 of their labels, which the validation of these tasks names in its own way: they
# say nothing of it, and keep their names
MULTI_LABEL_CLASSIFICATION = dataclasses.replace(
    CLASSIFICATION, words=(), checkpoint="f1_weighted", kept_epoch=None, computed=("f1_macro", "f1_micro", "f1_weighted", "accuracy", "roc"))
# The tasks of the benchmark whose examples have several labels
SEVERAL_LABELS = ("morfitt-cls", "deft2021-cls")
# The tasks of the benchmark whose questions have one right answer: the other questions of the benchmark, the ones of
# `frenchmedmcqa-mcqa` and of `mediqal-mcqa_mcqm`, have several
ONE_ANSWER = ("mediqal-mcqa_mcqu", "medexpqa-mcqa", "frbmedqa-mcqa")
# The accuracy of questions: the proportion of the questions whose answer is the right one. It is the exact match ratio of the
# questions, the name under which the results of the runs of before have it
ACCURACY_OF_QUESTIONS = Score("accuracy", ("accuracy",), "accuracy", earlier=("exact_match",))
# The questions that have several right answers. The model that a run keeps is the one of the epoch whose Hamming score, the
# first score of the table, is the highest on the validation set. It was chosen on the accuracy of the classes that a question
# is answered with, which is its exact match ratio: a run says which epoch it keeps, and the runs of these two choices are
# other runs, under other names
MULTIPLE_CHOICE = Kind(
    words=("mcqa",),
    scores=(Score("hamming_score", ("hamming_score",), "hamming"), Score("exact_match", ("exact_match",), "exact_match")),
    table=("hamming_score", "exact_match"),
    checkpoint="hamming_score",
    kept_epoch="highest hamming_score",
    validation=("hamming_score", "exact_match"),
    # The scores of the questions, then the ones of the classes that they are answered with
    computed=("hamming_score", "exact_match") + CLASSIFICATION.computed,
)
# The questions that have one right answer, which the name of a task does not say: their score is their accuracy, on the test
# set and for the checkpoint of a run. An encoder gives one answer to a question: its accuracy, its exact match ratio and its
# Hamming score are one number, and its run keeps the epoch that the runs of these tasks always kept, and says nothing of it:
# the runs of the tasks of the benchmark keep their names, and the ones of the tasks of the other languages, which said that
# they kept the epoch of their highest Hamming score, have other ones. A decoder may name several answers to a question: it
# is a wrong answer for the accuracy, and counts for a part in the Hamming score
ONE_RIGHT_ANSWER = dataclasses.replace(
    MULTIPLE_CHOICE, words=(), scores=(ACCURACY_OF_QUESTIONS,), table=("accuracy",), checkpoint="accuracy", kept_epoch=None, validation=("accuracy",),
    # The accuracy of the questions comes first: it is the one of the classes that they are answered with, which a training computes after it
    computed=("accuracy",) + tuple(score for score in MULTIPLE_CHOICE.computed if score != "accuracy"),
    others=MULTIPLE_CHOICE.scores)
# The model that a run keeps is the one of the epoch whose EDRM, the first score of the table, is the highest on the
# validation set. It was chosen on the RMSE of this set before: the highest one, which the library that trains took for the
# best, then the lowest one. A run says which epoch it keeps: the runs of these three choices are other runs, under other names
SIMILARITY = Kind(
    words=("regr",),
    scores=(Score("edrm", ("EDRM",), "edrm"), Score("spearman_correlation_coef", ("spearman_correlation_coef",), "spearman")),
    table=("edrm", "spearman_correlation_coef"),
    checkpoint="edrm",
    kept_epoch="highest edrm",
    computed=("edrm", "rmse"),
)

# In the order their words are looked for in the name of a task
KINDS = (TOKEN_CLASSIFICATION, CLASSIFICATION, MULTIPLE_CHOICE, SIMILARITY)

# The scores of a validation set whose lowest value is the best one: an error. No kind chooses its checkpoint with one any
# more. The results of the runs of a similarity task that chose it with the RMSE still name it, and the script of a task
# may name one for its checkpoint
LOWER_IS_BETTER = frozenset({"rmse"})
# The loss of the validation set, which every training computes: its lowest value is the best one too
LOSS = "loss"

# The score of the validation set that chooses the checkpoint of each task of the table of the tasks, when its run names none: the
# one of its kind, or the one that its script names. What reads the arguments of a run knows it without loading the script of the
# task: a run that is given this score is the run of the task. A task of one's own is not here, even once it is added to the
# table of the tasks: its script may name another score than the one of its kind, which is only known once it is loaded
CHECKPOINTS = {
    **dict.fromkeys(("cas-pos", "cas-ner_neg", "cas-ner_spec", "essai-pos", "essai-ner_neg", "essai-ner_spec", "pxcorpus-ner", "fracco-ner", "frasimed-ner"),
                    TOKEN_CLASSIFICATION.checkpoint),
    **dict.fromkeys(ON_THE_ACCURACY, "overall_accuracy"),
    **dict.fromkeys(("cas-cls", "essai-cls", "diamed-cls", "frenchmedmcqa-cls", "deft2020-cls", "pxcorpus-cls", "parhaf-cls"), CLASSIFICATION.checkpoint),
    **dict.fromkeys(SEVERAL_LABELS, MULTI_LABEL_CLASSIFICATION.checkpoint),
    **dict.fromkeys(("frenchmedmcqa-mcqa", "mediqal-mcqa_mcqm"), MULTIPLE_CHOICE.checkpoint),
    **dict.fromkeys(ONE_ANSWER, ONE_RIGHT_ANSWER.checkpoint),
    **dict.fromkeys(("clister-regr", "deft2020-regr"), SIMILARITY.checkpoint),
}
# The tasks of the corpora of the other languages, which the table of the tasks has after the ones of the benchmark: their
# scripts name no score, and the one of their kind chooses their checkpoint
OF_OTHER_CORPORA = {
    TOKEN_CLASSIFICATION.checkpoint: (
        "pharmaconer-ner", "cantemist-ner", "distemist-ner", "medprocner-ner", "meddocan-ner", "meddoprof-ner", "meddoprof-ner_class",
        "meddoplace-ner", "ctebmsp-ner_umls", "ctebmsp-ner_cues", "symptemist-ner", "livingner-ner", "multicardioner-ner_disease",
        "multicardioner-ner_drug", "wl-ner", "multiclinai-ner_disease", "multiclinai-ner_symptom", "multiclinai-ner_procedure", "psynit-ner",
        "grascco-ner", "gptnermed-ner"),
    MULTI_LABEL_CLASSIFICATION.checkpoint: (
        "codiesp-cls_diagnoses", "codiesp-cls_procedures", "clefehealth2019-cls"),
    ONE_RIGHT_ANSWER.checkpoint: (
        "headqa-mcqa", "headqav2-mcqa", "medqait-mcqa", "medmcqait-mcqa", "medqadutch-mcqa"),
}
CHECKPOINTS.update({task: score for score, tasks in OF_OTHER_CORPORA.items() for task in tasks})


def of_the_benchmark(task):
    """The task of the table of the tasks that a task is, whatever its language: what is said of `e3c-ner_clinical` is said of `e3c-ner_clinical@en`. See `task.registry`."""
    return task.partition("@")[0]


def kind_of(task):
    """The kind of a task, from its name (`cas-ner_neg`) or from what follows its recipe (`ner_neg`): None when it does not say it."""
    detail = task.split("-")[-1]
    for kind in KINDS:
        if any(word in detail for word in kind.words):
            return kind
    return None


def kind_for(task):
    """The kind of a task by what its runs train on: the one of `kind_of`, and the one of several labels for the tasks of the table that have some."""
    several = SEVERAL_LABELS + OF_OTHER_CORPORA.get(MULTI_LABEL_CLASSIFICATION.checkpoint, ())
    return MULTI_LABEL_CLASSIFICATION if of_the_benchmark(task) in several else kind_of(task)


def one_answer(task):
    """Whether the questions of a task of the table of the tasks have one right answer, whatever the language of the task: `medexpqa-mcqa@es` as `medexpqa-mcqa`."""
    return of_the_benchmark(task) in ONE_ANSWER + OF_OTHER_CORPORA.get(ONE_RIGHT_ANSWER.checkpoint, ())


def scored_as(task):
    """The kind of a task by its scores: the one of `kind_of`, and the one of the questions that have one right answer for the tasks of the table whose questions do.

    The name of a task does not say how many right answers its questions have. Questions of one's
    own are scored as the ones that have several, by their Hamming score and their exact match
    ratio, until the name of their task is in `ONE_ANSWER`.
    """
    return ONE_RIGHT_ANSWER if one_answer(task) else kind_of(task)


def kept_epoch_of(task):
    """What a run that fine-tunes an encoder for a task says of the epoch whose model it keeps: None for a task whose runs always kept the same one.

    The task is named as the benchmark names it, `cas-cls`. A task of one's own whose examples have
    several labels, which its name does not say, is taken for a classification: its runs say that they
    keep the epoch of their highest weighted F1, which is what they do. And the runs of questions of
    one's own say that they keep the epoch of their highest Hamming score, whatever the number of
    their right answers: for questions that have one, it is the epoch of their highest accuracy.
    """
    kind = ONE_RIGHT_ANSWER if one_answer(task) else kind_for(task)
    return None if kind is None else kind.kept_epoch


def checkpoint_of(task):
    """The score of the validation set that chooses the checkpoint of a task of the benchmark, when its run names none: None for a task that is not one of them.

    The one of the kind of the task, or the one that its script names: see `CHECKPOINTS`. The score
    of a task of one's own is the one of its script, which is not known here.
    """
    return CHECKPOINTS.get(of_the_benchmark(task))


def same_score(one, other, one_answer=False):
    """Whether two names are the ones of one score of a validation set: the weighted F1 has another name for the tasks whose examples have several labels.

    `one_answer`: the scores are the ones of questions that have one right answer, which an encoder
    gives one answer to. Their accuracy and their Hamming score are then one number.
    """
    same = [{CLASSIFICATION.checkpoint, MULTI_LABEL_CLASSIFICATION.checkpoint}] + ([{MULTIPLE_CHOICE.checkpoint, ONE_RIGHT_ANSWER.checkpoint}] if one_answer else [])
    return one == other or {one, other} in same


def lower_is_better(score):
    """Whether the lowest value of a score of the validation set is the best one: an error, or the loss."""
    return score in LOWER_IS_BETTER or score == LOSS


def kept_epoch_with(score):
    """What a run says of the epoch whose model it keeps, when a score of its own chooses it: `highest accuracy`, `lowest loss`."""
    return f"{'lowest' if lower_is_better(score) else 'highest'} {score}"


def selections_of(task):
    """The scores that may choose the checkpoint of a run that fine-tunes an encoder for a task, by their names: None for a name that does not say its kind.

    The ones that its training computes on the validation set, then the loss of this set. The name
    of a classification of one's own does not say whether its examples have one class or several
    labels: it may be given the scores of both, and its training says the ones that it computes.
    """
    kind = ONE_RIGHT_ANSWER if one_answer(task) else kind_for(task)
    if kind is None:
        return None
    computed = kind.computed
    if kind is CLASSIFICATION and of_the_benchmark(task) not in CHECKPOINTS:
        computed += tuple(score for score in MULTI_LABEL_CLASSIFICATION.computed if score not in computed)
    return computed + (LOSS,)


def may_be_main(task):
    """The scores of the test set that a task may have as its main score, by their names: the ones that are kept, then a few more. None for a name that does not say its kind."""
    kind = scored_as(task)
    return None if kind is None else tuple(score.name for score in kind.scores + kind.others)


def main_scores_of(task, chosen=None):
    """The main scores of a task, by their names: the one that is chosen for it, or the ones of the table of the benchmark for its kind."""
    if chosen is not None:
        return (chosen,)
    kind = scored_as(task)
    return () if kind is None else kind.table


def scores_of(task, metrics, main=None):
    """The scores of a run that are kept for its task: {name: score}. None for a task whose name does not say its kind.

    `main` is the main score that is chosen for the task: it comes first, and is kept with the
    other ones when it is not one of them.
    """
    kind = scored_as(task)
    if kind is None:
        return {}
    kept = {score.name: score for score in kind.scores}
    if main is not None:
        kept = {main: {score.name: score for score in kind.scores + kind.others}[main], **kept}
    return {name: score.of(metrics) for name, score in kept.items()}


def every_score_of(task, metrics):
    """Every score of a run that may be the main one of its task: {name: score}, the ones that are kept then the other ones."""
    kind = scored_as(task)
    return {} if kind is None else {score.name: score.of(metrics) for score in kind.scores + kind.others}


def shown_scores(metrics, task=None):
    """The scores of a run that are kept, by their short names: the ones of its task, or else the ones of the kind that its metrics are the ones of. None when they are the ones of no kind.

    The metrics of questions do not say how many right answers the questions have: the task does.
    """
    for kind in ((scored_as(task),) if task and scored_as(task) is not None else ()) + KINDS:
        try:
            return {score.short: score.of(metrics) for score in kind.scores}
        except (KeyError, TypeError):
            continue
    return None
