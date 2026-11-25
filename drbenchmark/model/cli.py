"""The models that are evaluated, their copies, and the models that the runs kept.

    python -m drbenchmark.model.cli list
    python -m drbenchmark.model.cli download
    python -m drbenchmark.model.cli download DrBERT-FS almanach/camembert-base
    python -m drbenchmark.model.cli info DrBERT-FS
    python -m drbenchmark.model.cli verify
    python -m drbenchmark.model.cli remove DrBERT-FS --yes
    python -m drbenchmark.model.cli list --fine-tuned
    python -m drbenchmark.model.cli remove --fine-tuned --yes
    python -m drbenchmark.model.cli publish --task cas-pos --model DrBERT-FS --repository <organisation>/<name>

A model is given by its short name of `models.yaml`, by its name on the HuggingFace Hub, or by
the path of its directory.

The models that are fine-tuned:
- `download` saves models of the HuggingFace Hub in `models/pretrained/<organisation>/<model>/`,
  where the runs read them, with or without the network: the models that are given, or else the
  ones of `models.yaml`. A copy is the files that the Hub has for a model at one commit, as they
  are. A model that is saved is not downloaded again without `--force`: only a copy that lost
  a file is, as the commit that its manifest says. `--revision` saves another revision of one
  model than the last one.
- `list` shows the models of `models.yaml` and the copies that are saved; `info` prints what the
  copy of a model is; `verify` compares the files of the copies with what was saved, and ends
  with the status 1 when one of them changed; `remove` removes copies.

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
from .. import dependencies, paths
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
    download.add_argument("--revision", default=None,
                          help="Branch, tag or commit to save of one model (default: the last commit of its main branch; for a copy that lost a file, the commit that it was).")
    download.add_argument("--force", action="store_true",
                          help="Save again the models that are saved, as the last commit of their main branch, and replace what is where a copy would be.")

    listed = commands.add_parser("list", help="List the models of models.yaml and their copies, or the models that the runs kept.")
    listed.add_argument("--fine-tuned", action="store_true", help="The models that the runs kept, instead of the models that are fine-tuned.")
    runs_of(listed)

    info = commands.add_parser("info", help="Print what the copy of a model is.")
    info.add_argument("model", metavar="MODEL")

    verify = commands.add_parser("verify", help="Compare the files of the copies of models with the sizes and the digests that were saved with them.")
    verify.add_argument("models", nargs="*", metavar="MODEL", help="Models whose copy is checked (default: every copy that is saved).")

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
    not_saved = []
    for name in names:
        model = store.resolve(name)
        if model.hub_name is None or store.is_elsewhere(model):
            if store.damaged(model) is not None:
                # Neither saved again, since it is not where the copies are, nor read where it is: a run stops with the same words
                logging.warning(f">> {store.damaged(model)}")
            else:
                logging.info(f">> {name} is a directory: it is read where it is, {model.location}")
            continue
        place = store.local_copy(model.name)
        # What a download of this model that was killed left next to its copy, whether the copy is there or not
        for where in {place, store.place_of(place)}:
            store.remove_leftovers(where)
        state, problem = store.state_of(model.location)
        if state in (store.WHOLE, store.BY_HAND) and not force:
            logging.info(f">> {model.name} is saved in {model.location}")
            continue
        if state == store.EARLIER and not force:
            # It is not replaced without being asked: the runs of a model do not all start from the same weights before and after
            logging.warning(f">> {store.earlier(model)}")
            continue
        of_the_copy = None
        try:
            if os.path.isfile(place) and not force:
                # A file is not a copy either, and `is_filled` only looks at directories: it is not removed without being asked
                raise store.CopyError(
                    f"{place} is a file, not the copy of a model: "
                    f"`python -m drbenchmark.model.cli download {model.name} --force` replaces it by the copy of {model.name}.")
            if store.is_filled(place) and not force:
                # What somebody put there is not removed without being asked
                raise store.CopyError(
                    f"{place} is not the copy of a model, it has neither config.json nor {store.MANIFEST}, and it is not empty: "
                    f"`python -m drbenchmark.model.cli download {model.name} --force` replaces this directory, and what it has, by the copy of {model.name}.")
            if state == store.DAMAGED:
                # As the commit that it was, unless another one is asked: the runs of a model read the same files before and after
                of_the_copy = None if force or revision else (store.manifest_of(model.location) or {}).get("revision")
                # A manifest that somebody wrote may have anything there: only a text names a commit, the last one is saved without it
                of_the_copy = of_the_copy if isinstance(of_the_copy, str) and of_the_copy else None
                logging.info(f">> The copy of {model.name} in {model.location} is damaged, {problem}: it is saved again"
                             + (f", as the commit that it was, {of_the_copy}" if of_the_copy else ""))
            store.save_locally(model.name, revision or of_the_copy)
        except store.CopyError as error:
            said = str(error)
            if of_the_copy and store.lacks_the_revision(error):
                # The history of the repository was rewritten: the command that is given for a damaged copy cannot save its commit again
                said += (f" It is the commit of the damaged copy: `python -m drbenchmark.model.cli download {model.name} --force` "
                         "saves the last commit of the main branch instead.")
            if len(names) == 1:
                raise ModelError(said)
            # The other models are still saved
            logging.error(f">> {said}")
            not_saved.append(model.name)
        else:
            if state == store.EARLIER:
                # Their names do not depend on the copy: the command that trains finds them, and the tools read them with the next
                # ones, which they average together unless their results differ, by the revision of the model for instance
                logging.warning(f">> The runs of {model.name} that read its earlier copy are kept: the command that trains does not compute again "
                                f"a run whose results are in {shown(paths.RUNS_DIR)}/. To compute them from the new copy, move their results away (see docs/model.md)")
    if not_saved:
        raise ModelError(f"{len(not_saved)} of the {len(names)} models were not saved: {', '.join(not_saved)}")


COPY = {store.WHOLE: "yes", store.BY_HAND: "by hand", store.EARLIER: "earlier version", store.DAMAGED: "damaged"}
REMARKS = {
    store.BY_HAND: "by hand: a model that was put there without `download`. Nothing says which revision it is, nor lists its files. "
                   "`download <model> --force` replaces it by the files of the HuggingFace Hub.",
    store.EARLIER: "earlier version: a copy that may not be the files of the HuggingFace Hub, see docs/model.md. `download <model> --force` saves it again.",
    store.DAMAGED: "damaged: a file of the copy is missing or was cut, `info <model>` says which one. `download <model>` saves the copy again.",
}


def named(model):
    """What names the copy of a model in a table or in a line: its model, with its directory when it is not the place of the copy of this model.

    A model may have several copies: the one of its place, one that is kept next to it under
    another name, one that is somewhere else. Their rows would be the same.
    """
    # A model that is a directory, as one that was put by hand where the copies are and is given by its path, is named by this path
    return f"{model.name} ({shown(model.location)})" if model.hub_name is not None and store.is_elsewhere(model) else model.name


def copy_row(short, name, directory, manifest):
    revision = (manifest or {}).get("revision")
    state = store.state_of(directory)[0]
    return [short, name, COPY[state], revision[:7] if revision else "unknown", (manifest or {}).get("saved") or "unknown", fine_tuned.as_size(fine_tuned.size_of(directory))], state


def list_models():
    """The models of `models.yaml`, then the other copies that are saved: a table, and a word about the copies that are not whole."""
    rows = [["short name", "model", "copy", "revision", "saved", "size"]]
    # The copies that are saved, by their directories: a model may have several of them
    copies = {directory: store.Model(name, directory, name) for name, directory, _ in store.saved_copies()}
    states = set()

    def add(short, model):
        row, state = copy_row(short, named(model), model.location, store.manifest_of(model.location))
        rows.append(row)
        states.add(state)

    for short, reference in (of_the_file() or {}).items():
        model = store.resolve(reference)
        if model.hub_name is None:
            rows.append([short, shown(model.location), "a directory", "-", "-", fine_tuned.as_size(fine_tuned.size_of(model.location))])
        elif os.path.isdir(model.location) and store.is_copy(model.location):
            # The copy that is read for it: the one of its place, or the directory that the file gives, wherever it is
            for directory in [directory for directory in copies if os.path.samefile(directory, model.location)]:
                del copies[directory]
            add(short, model)
        else:
            rows.append([short, model.name, "no", "-", "-", "-"])
    for model in copies.values():
        add("-", model)
    return "\n".join([table(rows)] + [remark for state, remark in REMARKS.items() if state in states])


def info(reference):
    model = store.resolve(reference)
    short = store.short_name(model.name)
    print(model.name + (f" ({short})" if short != model.name else ""))
    if model.hub_name is None:
        print(f"a directory: {model.location}, {fine_tuned.as_size(fine_tuned.size_of(model.location))}")
        if store.damaged(model) is not None:
            # The copy of a model, somewhere else, whose manifest does not say which model it is any more: what a run says of it
            print(store.damaged(model))
    elif not os.path.isdir(model.location):
        place, command = store.local_copy(model.name), f"`python -m drbenchmark.model.cli download {model.name}"
        if os.path.isfile(place):
            # `download` does not replace a file without being asked either
            print(f"no copy: it is read from the HuggingFace Hub. {place} is a file, not the copy of a model: "
                  f"{command} --force` replaces it by the copy of the model")
        elif store.is_filled(place):
            # `download` does not replace what somebody put there without being asked
            print(f"no copy: it is read from the HuggingFace Hub. {place} has neither config.json nor {store.MANIFEST}: "
                  f"{command} --force` replaces this directory, and what it has, by the copy of the model")
        else:
            print(f"no copy: it is read from the HuggingFace Hub. {command}` saves one in {place}")
    else:
        print(f"copy: {model.location}, {fine_tuned.as_size(fine_tuned.size_of(model.location))}")
        state, problem = store.state_of(model.location)
        if state == store.DAMAGED:
            print(f"damaged: {problem}. {store.how_to_save_again(model, state)}.")
        elif state == store.EARLIER:
            print(f"saved by an earlier version: it may not be the files that the HuggingFace Hub has for this model, see docs/model.md. {store.how_to_save_again(model, state)}.")
        elif state == store.BY_HAND:
            print("copied by hand: it has no manifest, and nothing says which revision of the model it is.")
        manifest = store.manifest_of(model.location) or {"name": model.name, "revision": None, "saved": None}
        if isinstance(manifest.get("not_copied"), list):
            # The manifest has all of them: the files that a training left are sometimes more than a hundred
            manifest = {**manifest, "not_copied": store.some_of(manifest["not_copied"])}
        print(json.dumps(manifest, ensure_ascii=False, indent=4))


def copy_of(name):
    """The model that a name gives, when its copy is in the directory of the copies: `ModelError` otherwise."""
    model = store.resolve(name)
    root = os.path.abspath(paths.PRETRAINED_DIR)
    # Only what is in the directory of the copies: another directory, given by its path, is somebody's model
    if not (store.is_copy(model.location) and os.path.commonpath([os.path.abspath(model.location), root]) == root):
        raise ModelError(f"{name} has no copy in {paths.PRETRAINED_DIR}: the copies are listed by `python -m drbenchmark.model.cli list`")
    return model


def copy_to_verify(name):
    """The copy that `verify` reads for a name: the one of the directory of the copies, or a copy that is given by its path, wherever it is."""
    model = store.resolve(name)
    if model.hub_name is not None and os.path.isdir(model.location) and store.manifest_of(model.location) is not None:
        return model
    if model.hub_name is None and store.damaged(model) is not None:
        # A directory whose manifest cannot be read, somewhere else than where the copies are: as a run says it
        raise ModelError(store.damaged(model))
    return copy_of(name)


def verify(names):
    """Compare the copies with their manifests, file by file: the number of the ones that are not as they were saved.

    A model that was put there by hand, or a copy that an earlier version saved, has no list of
    its files: it cannot be compared, which is said, and it is not counted as a copy that changed.
    """
    # A model may have several copies, which may not give the same answer: each line has the directory of a copy that is not the one of its place
    models = [copy_to_verify(name) for name in names] if names else [store.Model(name, directory, name) for name, directory, _ in store.saved_copies()]
    copies = [(named(model), model.location) for model in models]
    changed, not_compared = 0, 0
    for model, (name, directory) in zip(models, copies):
        state = store.state_of(directory)[0]
        if state in (store.BY_HAND, store.EARLIER):
            not_compared += 1
            print(f"{name}: cannot be compared, nothing lists its files: {'it was put there by hand' if state == store.BY_HAND else 'an earlier version saved it'}")
            continue
        problems = store.verify(directory)
        changed += bool(problems)
        print(f"{name}: {'as it was saved' if not problems else 'NOT AS IT WAS SAVED'}")
        for problem in problems:
            print(f"    {problem}")
        if problems:
            # What saves it again, as the commit that it was. A plain `download` does for a copy that lost a file, and takes a copy
            # whose files only changed for one that is whole
            print(f"    {store.how_to_save_again(model, store.DAMAGED if state == store.DAMAGED else store.CHANGED)}.")
    print(f"{len(copies)} cop{'ies' if len(copies) != 1 else 'y'}, {changed} not as {'they were' if len(copies) != 1 else 'it was'} saved"
          + (f", {not_compared} that cannot be compared" if not_compared else ""))
    return changed


def remove_copies(names, yes):
    removed, total = [copy_of(name) for name in names], 0
    for model in removed:
        if os.path.islink(model.location):
            # The directory that it leads to may be the copy of other people
            raise ModelError(f"{model.location} is a link, to {os.path.realpath(model.location)}: `remove` does not follow it. "
                             "Remove the link, or the directory that it leads to, by hand.")
    for model in removed:
        size = fine_tuned.size_of(model.location)
        total += size
        print(f"{model.location}  {fine_tuned.as_size(size)}  (the copy of {model.name})")
        if yes:
            shutil.rmtree(model.location)
            # What a download of this model that was killed left next to it
            store.remove_leftovers(model.location)
            # The directory of an organisation that has no model left
            parent = os.path.dirname(model.location)
            if os.path.abspath(parent) != os.path.abspath(paths.PRETRAINED_DIR) and not os.listdir(parent):
                os.rmdir(parent)
    copies = f"{len(removed)} cop{'ies' if len(removed) != 1 else 'y'}"
    print(f"{copies} removed, {fine_tuned.as_size(total)}." if yes else f"{copies} to remove, {fine_tuned.as_size(total)}. Nothing was removed: give --yes to remove them.")


# ---------------------------------------------------------------------------------------------
# The models that the runs kept
# ---------------------------------------------------------------------------------------------

def model_of(run):
    """The model of a run where the kept models are listed: with what the run of a decoder trained of it, `model [lora]`."""
    return f"{run.model} [{run.hyperparameters.get('method')}]" if runs_reader.of_a_decoder(run) else run.model


def described(run):
    part = "" if run.train_ratio == 1.0 else f", {run.train_ratio:g} of the training set"
    if run.limits:
        part += f", max examples: {runs_reader.described_limits(run.limits)}"
    return f"({run.task}, {model_of(run)}, seed {run.seed}{part})"


def list_fine_tuned(task, model):
    runs = fine_tuned.with_their_model(runs_reader.read_runs(task, model))
    if not runs:
        return (f"No run kept its model in {os.path.join(paths.FINE_TUNED_DIR, task or '*')}"
                + (f" for the task {task}" if task else "") + (f" for the model {model}" if model else "") + ".")
    taken = fine_tuned.taken_to_predict(runs)
    # The part of its corpus that a run read: a proportion of the training set, or the numbers of examples that a try was given
    parts, tries = any(run.train_ratio != 1.0 for run in runs), any(run.limits for run in runs)
    rows = [["task", "model", "seed"] + (["train"] if parts else []) + (["max examples"] if tries else [])
            + ["validation", "size", "taken to predict", "directory"]]
    for run in runs:
        validation = "-" if run.validation is None else f"{run.validation:.4f}" + (f" ({run.validation_metric})" if run.validation_metric else "")
        part = ([f"{run.train_ratio:g}"] if parts else []) + ([runs_reader.described_limits(run.limits) or "-"] if tries else [])
        rows.append([run.task, model_of(run), str(run.seed)] + part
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
    decoders = sum(runs_reader.of_a_decoder(run) for run in kept)
    if decoders:
        # No command chooses among them: they are only removed when everything is
        stay += f", {decoders} of them the weights that a decoder trained (--all removes them too)"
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
        if not any(os.path.isfile(os.path.join(directory, name)) for name in runs_reader.KEPT_FILES):
            raise ModelError(f"{directory} is not the directory of a model: it has neither config.json nor adapter_config.json")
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
            written = json.load(f)
        fine_tuned_from = str(written.get("model") or "")
        if os.path.isabs(fine_tuned_from):
            # What is published is read by everyone
            print(f"    {DESCRIPTION} names the model that was fine-tuned by its path on this machine, which is published with it: {fine_tuned_from}")
        limits = runs_reader.limits_of(written.get("hyperparameters") or {})
        if limits:
            print(f"    {DESCRIPTION} says that it is the model of a try, which was given a number of examples ({runs_reader.described_limits(limits)}): "
                  "its scores, which are published with it, are not the ones of its task")
    address = f"https://huggingface.co/{args.repository}"
    if not args.yes:
        print(f"To publish in {address} ({'private' if args.private else 'public'}). Nothing was published: give --yes to publish it.")
        return
    try:
        fine_tuned.publish(directory, args.repository, args.private, f"{what[0].upper()}{what[1:]}, with DrBenchmark")
    except Exception as error:
        raise ModelError(f"The model was not published in {address}: {error}")
    print(f"Published in {address} ({'private' if args.private else 'public'}).")


@dependencies.said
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
    elif args.command == "verify":
        sys.exit(1 if verify(args.models) else 0)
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
