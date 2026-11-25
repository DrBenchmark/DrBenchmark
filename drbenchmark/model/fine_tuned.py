"""The models that the runs kept: the ones that are there, the ones that can be removed, and how one is published.

Each run keeps its best model in `models/fine_tuned/<task>/`, in a directory that has its name:
about 440 MB for a model of the size of BERT base. To predict for a task with a fine-tuned
model, the command that predicts takes one of them: the model of the run with the best score on
the validation set, among the runs on the whole sets of the corpus: neither a part of the
training set (`--train_ratio`), nor a number of examples (`--max_*_samples`).
"""

import os

from ..train.runs import best_run, of_a_decoder


def size_of(directory):
    """Number of bytes of the files of a directory."""
    return sum(
        os.path.getsize(os.path.join(root, name))
        for root, _, names in os.walk(directory) for name in names
        if not os.path.islink(os.path.join(root, name))
    )


def as_size(size):
    for unit in ("bytes", "kB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


def with_their_model(runs):
    """The runs whose kept model is there, in a directory that has the name of the run.

    A run saves its model in such a directory: nothing else is listed or removed, whatever its results say.
    """
    return [run for run in runs if run.model_dir is not None and os.path.basename(run.model_dir) == os.path.splitext(os.path.basename(run.path))[0]]


def taken_to_predict(runs):
    """The results of the runs whose model the command that predicts takes: one for each task and each model."""
    taken = set()
    for name in {(run.task, run.model) for run in runs}:
        best = best_run([run for run in runs if (run.task, run.model) == name])
        if best is not None:
            taken.add(best.path)
    return taken


def models_to_remove(runs, everything):
    """The runs whose kept model is removed, and the ones whose model stays.

    The models that the command which predicts does not take are removed: the ones of the runs of
    an encoder that are not the best of their task for their model. What the run of a decoder
    kept of its training stays, as no command chooses among them: `everything` removes it too.
    """
    kept = with_their_model(runs)
    if everything:
        return kept, []
    taken = taken_to_predict(kept)
    stay = [run for run in kept if run.path in taken or of_a_decoder(run)]
    return [run for run in kept if run not in stay], stay


def publish(directory, repository, private=False, message=None):
    """Publish the directory of a kept model on the HuggingFace Hub, in a repository that is created when it is not there: its address.

    The directory has what the run wrote: the model, its tokenizer, its model card and what
    describes it for the command that predicts.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repository, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(folder_path=directory, repo_id=repository, repo_type="model", commit_message=message or "Model fine-tuned with DrBenchmark")
    return f"https://huggingface.co/{repository}"
