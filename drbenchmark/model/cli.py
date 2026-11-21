"""The models that are evaluated, their copies, and the models that the runs kept.

    python -m drbenchmark.model.cli list
    python -m drbenchmark.model.cli download
    python -m drbenchmark.model.cli download DrBERT-FS almanach/camembert-base
    python -m drbenchmark.model.cli info DrBERT-FS
    python -m drbenchmark.model.cli remove DrBERT-FS --yes
    python -m drbenchmark.model.cli list --fine-tuned
    python -m drbenchmark.model.cli remove --fine-tuned --yes
    python -m drbenchmark.model.cli publish --task cas-pos --model DrBERT-FS --repository <organisation>/<name>

A model is given by its short name of `models.yaml`, by its name on the HuggingFace Hub, or by
the path of its directory.

The models that are fine-tuned:
- `download` saves models of the HuggingFace Hub in `models/pretrained/<organisation>/<model>/`,
  where the runs read them, with or without the network: the models that are given, or else the
  ones of `models.yaml`. A model that is saved is not downloaded again without `--force`.
  `--revision` saves another revision of one model than the last one.
- `list` shows the models of `models.yaml` and the copies that are saved; `info` prints what the
  copy of a model is; `remove` removes copies.

The models that the runs kept, in `models/fine_tuned/<task>/`, with `--fine-tuned`:
- `list --fine-tuned` shows them, with their size and whether the command that predicts takes them;
- `remove --fine-tuned` removes the ones that the command that predicts does not take, and all
  of them with `--all`. The results of the runs stay: their scores and their predictions;
- `publish` sends the model of a run to the HuggingFace Hub, with its model card.

`remove` and `publish` do nothing without `--yes`: they say what they would do.
"""

import argparse
import json
import logging
import os
import shutil
import sys

from . import fine_tuned, store
from .. import paths
from ..train import runs as runs_reader


class ModelError(Exception):
    """What is asked for cannot be done: the message says why."""


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def runs_of(command):
        command.add_argument("--task", type=str, default=None, help="Only the runs of this task: one of the names of `python -m drbenchmark.train.cli --help`.")
        command.add_argument("--model", type=str, default=None, help="Only the runs of this model: the one that was fine-tuned.")

    download = commands.add_parser("download", help="Save models of the HuggingFace Hub where the runs read them.")
    download.add_argument("models", nargs="*", metavar="MODEL", help="Models to save (default: the models of models.yaml).")
    download.add_argument("--revision", default=None, help="Branch, tag or commit to save of one model (default: the last commit of its main branch).")
    download.add_argument("--force", action="store_true", help="Download again the models that are saved.")

    listed = commands.add_parser("list", help="List the models of models.yaml and their copies, or the models that the runs kept.")
    listed.add_argument("--fine-tuned", action="store_true", help="The models that the runs kept, instead of the models that are fine-tuned.")
    runs_of(listed)

    info = commands.add_parser("info", help="Print what the copy of a model is.")
    info.add_argument("model", metavar="MODEL")

    remove = commands.add_parser("remove", help="Remove copies of models, or models that the runs kept.")
    remove.add_argument("models", nargs="*", metavar="MODEL", help="Models whose copy is removed.")
    remove.add_argument("--fine-tuned", action="store_true", help="Remove models that the runs kept: the ones that the command that predicts does not take.")
    runs_of(remove)
    remove.add_argument("--all", action="store_true", help="With --fine-tuned: every kept model, the ones that the command that predicts takes too.")
    remove.add_argument("--yes", action="store_true", help="Remove them: without it, they are only listed.")

    publish = commands.add_parser("publish", help="Send the model that a run kept to the HuggingFace Hub.")
    publish.add_argument("--task", type=str, default=None, help="Task of the run.")
    publish.add_argument("--model", type=str, default=None, help="Model that was fine-tuned.")
    publish.add_argument("--seed", type=int, default=None, help="Seed of the run (default: the run with the best score on the validation set).")
    publish.add_argument("--model-dir", type=str, default=None, metavar="DIR", help="Directory of a kept model, instead of --task and --model.")
    publish.add_argument("--repository", type=str, required=True, metavar="ORGANISATION/NAME", help="Repository of the HuggingFace Hub that gets the model.")
    publish.add_argument("--private", action="store_true", help="Create the repository as a private one.")
    publish.add_argument("--yes", action="store_true", help="Publish: without it, what would be published is only shown.")

    args = parser.parse_args()
    if args.command in ("list", "remove") and not args.fine_tuned and (args.task or args.model or getattr(args, "all", False)):
        parser.error("--task, --model and --all choose runs: they go with --fine-tuned")
    if args.command == "remove" and args.fine_tuned == bool(args.models):
        parser.error("give the models whose copy is removed, or --fine-tuned for the models that the runs kept")
    if args.command == "publish" and (args.model_dir is None) == (args.task is None or args.model is None):
        parser.error("give the model to publish: --task and --model, or --model-dir")
    return args


def table(rows):
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows)


def shown(path):
    """A path as it is printed: from the root of the repository."""
    return store.in_repository(path)


# ---------------------------------------------------------------------------------------------
# The models that are fine-tuned, and their copies
# ---------------------------------------------------------------------------------------------

def of_the_file():
    """The models of `models.yaml`: an empty list, and a word about it, when the file is not there."""
    try:
        return store.models_file()
    except FileNotFoundError:
        return None


def download(names, revision, force):
    if not names:
        models = of_the_file()
        if models is None:
            raise ModelError(f"`{os.path.basename(paths.MODELS_FILE)}` is not in {paths.REPO_DIR}: give the models to save, `download <model> ...`.")
        names = list(models.values())
    if revision is not None and len(names) != 1:
        raise ModelError("--revision is the revision of one model: give this model")
    for name in names:
        model = store.resolve(name)
        if model.hub_name is None:
            logging.info(f">> {name} is a directory: it is read where it is, {model.location}")
        elif os.path.isdir(model.location) and not force:
            logging.info(f">> {model.name} is saved in {model.location}")
        else:
            store.save_locally(model.name, revision)


def copy_row(short, name, directory, manifest):
    revision = (manifest or {}).get("revision")
    return [short, name, "yes", revision[:7] if revision else "unknown", (manifest or {}).get("saved") or "unknown", fine_tuned.as_size(fine_tuned.size_of(directory))]


def list_models():
    """The models of `models.yaml`, then the other copies that are saved: a table."""
    rows = [["short name", "model", "copy", "revision", "saved", "size"]]
    copies = {name: (directory, manifest) for name, directory, manifest in store.saved_copies()}
    for short, reference in (of_the_file() or {}).items():
        model = store.resolve(reference)
        if model.hub_name is None:
            rows.append([short, shown(model.location), "a directory", "-", "-", fine_tuned.as_size(fine_tuned.size_of(model.location))])
        elif model.name in copies:
            rows.append(copy_row(short, model.name, *copies.pop(model.name)))
        else:
            rows.append([short, model.name, "no", "-", "-", "-"])
    rows += [copy_row("-", name, directory, manifest) for name, (directory, manifest) in copies.items()]
    return table(rows)


def info(reference):
    model = store.resolve(reference)
    short = store.short_name(model.name)
    print(model.name + (f" ({short})" if short != model.name else ""))
    if model.hub_name is None:
        print(f"a directory: {model.location}, {fine_tuned.as_size(fine_tuned.size_of(model.location))}")
    elif not os.path.isdir(model.location):
        print(f"no copy: it is read from the HuggingFace Hub. `python -m drbenchmark.model.cli download {model.name}` saves one in {store.local_copy(model.name)}")
    else:
        print(f"copy: {model.location}, {fine_tuned.as_size(fine_tuned.size_of(model.location))}")
        print(json.dumps(store.manifest_of(model.location) or {"name": model.name, "revision": None, "saved": None}, ensure_ascii=False, indent=4))


def remove_copies(names, yes):
    removed, total = [], 0
    for name in names:
        model = store.resolve(name)
        root = os.path.abspath(paths.PRETRAINED_DIR)
        # Only what `download` saved: a directory that is given by its path is somebody's model
        is_copy = model.hub_name is not None and os.path.isdir(model.location) and os.path.commonpath([os.path.abspath(model.location), root]) == root
        if not is_copy:
            raise ModelError(f"{name} has no copy in {paths.PRETRAINED_DIR}: the copies are listed by `python -m drbenchmark.model.cli list`")
        removed.append(model)
    for model in removed:
        size = fine_tuned.size_of(model.location)
        total += size
        print(f"{model.location}  {fine_tuned.as_size(size)}  (the copy of {model.name})")
        if yes:
            shutil.rmtree(model.location)
            # The directory of an organisation that has no model left
            parent = os.path.dirname(model.location)
            if os.path.abspath(parent) != os.path.abspath(paths.PRETRAINED_DIR) and not os.listdir(parent):
                os.rmdir(parent)
    copies = f"{len(removed)} cop{'ies' if len(removed) != 1 else 'y'}"
    print(f"{copies} removed, {fine_tuned.as_size(total)}." if yes else f"{copies} to remove, {fine_tuned.as_size(total)}. Nothing was removed: give --yes to remove them.")


# ---------------------------------------------------------------------------------------------
# The models that the runs kept
# ---------------------------------------------------------------------------------------------

def described(run):
    part = "" if run.fewshot == 1.0 else f", {run.fewshot:g} of the training set"
    return f"({run.task}, {run.model}, seed {run.seed}{part})"


def list_fine_tuned(task, model):
    runs = fine_tuned.with_their_model(runs_reader.read_runs(task, model))
    if not runs:
        return (f"No run kept its model in {os.path.join(paths.FINE_TUNED_DIR, task or '*')}"
                + (f" for the task {task}" if task else "") + (f" for the model {model}" if model else "") + ".")
    taken = fine_tuned.taken_to_predict(runs)
    few_shot = any(run.fewshot != 1.0 for run in runs)
    rows = [["task", "model", "seed"] + (["train"] if few_shot else []) + ["validation", "size", "taken to predict", "directory"]]
    for run in runs:
        validation = "-" if run.validation is None else f"{run.validation:.4f}" + (f" ({run.validation_metric})" if run.validation_metric else "")
        rows.append([run.task, run.model, str(run.seed)] + ([f"{run.fewshot:g}"] if few_shot else [])
                    + [validation, fine_tuned.as_size(fine_tuned.size_of(run.model_dir)), "yes" if run.path in taken else "no", shown(run.model_dir)])
    return table(rows)


def remove_fine_tuned(task, model, everything, yes):
    removed, kept = fine_tuned.models_to_remove(runs_reader.read_runs(task, model), everything)
    total = 0
    for run in removed:
        size = fine_tuned.size_of(run.model_dir)
        total += size
        print(f"{run.model_dir}  {fine_tuned.as_size(size)}  {described(run)}")
        if yes:
            shutil.rmtree(run.model_dir)

    models = f"{len(removed)} model{'s' if len(removed) != 1 else ''}"
    stay = f"{len(kept)} model{'s' if len(kept) != 1 else ''} stay{'s' if len(kept) == 1 else ''}"
    if not removed:
        print(f"No model to remove: {stay}.")
    elif yes:
        print(f"{models} removed, {fine_tuned.as_size(total)}: {stay}.")
    else:
        print(f"{models} to remove, {fine_tuned.as_size(total)}: {stay}. Nothing was removed: give --yes to remove them.")


def publish(args):
    # The run is found as the command that predicts finds it: its errors say what is missing
    from ..predict import predictor
    from ..train.run import DESCRIPTION

    if args.model_dir is not None:
        directory = args.model_dir
        if not os.path.isfile(os.path.join(directory, "config.json")):
            raise ModelError(f"{directory} is not the directory of a model: it has no config.json")
        what = f"the model of {directory}"
    else:
        try:
            run, _ = predictor.chosen_run(args.task, args.model, args.seed)
        except predictor.PredictError as error:
            raise ModelError(str(error))
        directory, what = run.model_dir, f"{run.model} fine-tuned on {run.task}, seed {run.seed}"

    files = sorted(os.listdir(directory))
    print(f"{what}: {directory}, {fine_tuned.as_size(fine_tuned.size_of(directory))}")
    print(f"    {', '.join(files)}")
    description = os.path.join(directory, DESCRIPTION)
    if os.path.isfile(description):
        with open(description, encoding="utf-8") as f:
            fine_tuned_from = str(json.load(f).get("model") or "")
        if os.path.isabs(fine_tuned_from):
            # What is published is read by everyone
            print(f"    {DESCRIPTION} names the model that was fine-tuned by its path on this machine, which is published with it: {fine_tuned_from}")
    address = f"https://huggingface.co/{args.repository}"
    if not args.yes:
        print(f"To publish in {address} ({'private' if args.private else 'public'}). Nothing was published: give --yes to publish it.")
        return
    try:
        fine_tuned.publish(directory, args.repository, args.private, f"{what[0].upper()}{what[1:]}, with DrBenchmark")
    except Exception as error:
        raise ModelError(f"The model was not published in {address}: {error}")
    print(f"Published in {address} ({'private' if args.private else 'public'}).")


def main():
    args = arguments()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO
    )
    if args.command == "download":
        download(args.models, args.revision, args.force)
    elif args.command == "list":
        print(list_fine_tuned(args.task, args.model) if args.fine_tuned else list_models())
    elif args.command == "info":
        info(args.model)
    elif args.command == "remove":
        if args.fine_tuned:
            remove_fine_tuned(args.task, args.model, args.all, args.yes)
        else:
            remove_copies(args.models, args.yes)
    elif args.command == "publish":
        publish(args)


if __name__ == '__main__':
    try:
        main()
    except (ModelError, store.ModelsFileError) as error:
        sys.exit(str(error))
