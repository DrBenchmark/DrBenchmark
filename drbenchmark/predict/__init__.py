"""Predict with a model that a run kept: on a sentence, on a file, or on annotated data.

- `cli`: the command, `python -m drbenchmark.predict.cli`
- `predictor`: the runs that kept a model, and a model that is loaded with its task
- `files`: the examples that are read, and the predictions that are written
- `display`: a prediction as it is shown to a person

The functions that a notebook or another program calls are the ones of this package:
`drbenchmark.predict.load(task, model)`, then `model.example(text)` and `model.predict([example])`.
"""

from ..metrics import as_text as scores_as_text  # noqa: F401
from ..train.runs import Run, best_run, is_model, read_run, read_runs  # noqa: F401
from .display import as_html, highlight, shown, spans, words_with_labels  # noqa: F401
from .files import (  # noqa: F401
    EXTENSIONS, FORMATS, Examples, as_text, format_of, read_examples, references_of, write_predictions,
)
from .predictor import (  # noqa: F401
    DESCRIPTION, Model, PredictError, Predictor, chosen_run, list_runs, load, load_task, main_scores, script_for, script_of, split_words, what_is_loaded,
)
