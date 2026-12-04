"""Move the runs, the corpora and the models of the earlier layout of the repository to the one of the toolkit.

Before the package `drbenchmark`, each recipe had its data, its results and its kept models:

    recipes/<recipe>/data/local_hf_<subset>/          ->  corpora/<corpus>/<subset>/
    recipes/<recipe>/runs/<run>.json                  ->  runs/<task>/<run>.json
    recipes/<recipe>/save_models/<run>_best_model/    ->  models/fine_tuned/<task>/<run>/
    models/<organisation>_<model>/                    ->  models/pretrained/<organisation>/<model>/

A run is named after what it computes: its task, its model, its seed and its hyper-parameters.
Its earlier name also depended on where its files were and on the offline mode. A run that is
moved is read by the tools where it is: its scores are collected, and its model predicts.
Its results say which model it fine-tuned (`model`) and where they were (`migrated_from`).
It was trained with the order of the examples and the dropout of one seed, whatever its own, and
does not say what its seed draws: it gets the name of such a run, a run of before, and the run of
today, which the command that trains computes, is another one. In the same way, the run of a task
whose checkpoint is now chosen on another score does not say which epoch it kept.

The YAML file of a recipe of your own that still gives the three directories of the earlier
layout loses these lines: the directories are now the ones of the repository.

The recipes of the benchmark are now in the directory of their language, `recipes/fr/<recipe>/`.
What the earlier layout left in `recipes/<recipe>/` is moved from there, and this directory is
removed once it has nothing left but what nothing reads: the bytecode of the scripts that it
had, and what a file browser writes. A recipe of your own is not moved, and is read where it
is: see `docs/migration.md`.

Nothing is moved without `--move`: what would be moved is listed. Nothing is replaced: what
is already at its new place stays where it is, and is listed with what is left.
"""

import argparse
import dataclasses
import datetime
import json
import os
import re
import shutil
from glob import glob

from ... import paths
from ...corpus import registry as corpus_registry, sources as corpus_sources, store as corpus_store
from ...model import store as model_store
from ...task.registry import FRENCH
from ...train.run import create_run_name

# The file that listed the models to evaluate, one per line
EARLIER_MODELS_FILE = "models.txt"
# The three directories of a recipe, as its YAML file gave them
DIRECTORIES_OF_A_RECIPE = {"output_dir": "../save_models", "run_dir": "../runs", "data_dir": "../data"}
# The values of the options that the first runs did not have
DEFAULTS = {"gradient_accumulation_steps": 1, "max_train_samples": None, "max_val_samples": None, "max_test_samples": None}
# The first YAML files gave these numbers as `1e-5`, which YAML reads as a text
NUMBERS = ("learning_rate", "weight_decay")


@dataclasses.dataclass
class Move:
    """Something that is moved: what it is, from where and to where, and how."""
    source: str
    target: str
    do: object
    note: str = ""
    # For the copy of a model: the name of the model
    model: str = None


def shown(path):
    """A path as it is printed: from the root of the repository."""
    return model_store.in_repository(path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def earlier_results():
    """The results of the runs of the earlier layout: [(path, what it has)]. Another JSON file is not one."""
    found = []
    for path in sorted(glob(os.path.join(paths.RECIPES_DIR, "*", "runs", "*.json"))):
        try:
            results = read_json(path)
        except (OSError, ValueError):
            continue
        hyperparameters = results.get("hyperparameters") if isinstance(results, dict) else None
        if isinstance(hyperparameters, dict) and "task" in hyperparameters and "model_name" in hyperparameters:
            found.append((path, results))
    return found


def earlier_models_file():
    """The models of the `models.txt` of the earlier layout, when it is still there: one per line, but the comments."""
    path = os.path.join(paths.REPO_DIR, EARLIER_MODELS_FILE)
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    return [line for line in lines if line and not line.startswith("#")]


def earlier_copies():
    """The copies of models of the earlier layout: the directories of `models/` that have a model."""
    kept_apart = {os.path.basename(paths.PRETRAINED_DIR), os.path.basename(paths.FINE_TUNED_DIR)}
    names = sorted(os.listdir(paths.MODELS_DIR)) if os.path.isdir(paths.MODELS_DIR) else []
    return [os.path.join(paths.MODELS_DIR, name) for name in names
            if name not in kept_apart and os.path.isfile(os.path.join(paths.MODELS_DIR, name, "config.json"))]


def names_on_the_hub(results):
    """{name of the copy of a model: its name on the HuggingFace Hub}.

    The copies had their names in lower case: the names are the ones of `models.yaml` and of the
    `models.txt` that it replaces, then the ones that the runs wrote, then the ones that the
    copies were loaded with.
    """
    try:
        names = model_store.models_to_evaluate()
    except FileNotFoundError:
        names = []
    names += earlier_models_file()
    names += [written["hyperparameters"]["hub_model_name"] for _, written in results if written["hyperparameters"].get("hub_model_name")]
    for directory in earlier_copies():
        try:
            name = read_json(os.path.join(directory, "config.json")).get("_name_or_path")
        except (OSError, ValueError):
            continue
        if isinstance(name, str) and model_store.earlier_copy_name(name) == os.path.basename(directory):
            names.append(name)
    hub_names = {}
    for name in names:
        hub_names.setdefault(model_store.earlier_copy_name(name), name)
    return hub_names


# ---------------------------------------------------------------------------------------------
# The runs, with the models that they kept
# ---------------------------------------------------------------------------------------------

def model_of(hyperparameters, scripts_dir, hub_names):
    """The name that the model of an earlier run has now, as `model.store.resolve` gives it: None when it is not known."""
    if hyperparameters.get("model"):
        return hyperparameters["model"]
    if hyperparameters.get("hub_model_name"):
        return hyperparameters["hub_model_name"]
    written = hyperparameters["model_name"]
    if model_store.earlier_copy(written) is not None:
        # The copy of a model of the Hub, in offline mode, by scripts that did not write its name
        return hub_names.get(model_store.earlier_copy(written))
    is_path = os.path.isabs(written) or written.startswith(".") or "hub_model_name" in hyperparameters
    if is_path or os.path.exists(os.path.join(scripts_dir, written)):
        # A directory: the scripts ran in the directory of the scripts of their recipe
        return model_store.in_repository(os.path.normpath(os.path.join(scripts_dir, written)))
    # A name of the Hub, as the first scripts wrote it
    return written


def arguments_now(hyperparameters, model):
    """The arguments that an earlier run would have now: its name is built from them."""
    arguments = {**DEFAULTS, **hyperparameters, "model": model}
    if arguments["gradient_accumulation_steps"] is None:
        arguments["gradient_accumulation_steps"] = DEFAULTS["gradient_accumulation_steps"]
    for name in NUMBERS:
        if isinstance(arguments.get(name), str):
            try:
                arguments[name] = float(arguments[name])
            except ValueError:
                pass
    return arguments


def kept_model_of(path, results):
    """The directory of the model that an earlier run kept: None when it is not there.

    The results name it from the scripts of their recipe. When it is not where they say, as for
    results that were copied from another machine with their whole paths, it is looked for where
    the earlier layout kept it: in the recipe, under the name of the run.
    """
    written = results.get("model_name")
    if not written:
        return None
    recipe = os.path.dirname(os.path.dirname(path))
    name = os.path.splitext(os.path.basename(path))[0]
    for directory in (os.path.normpath(os.path.join(recipe, "scripts", written)), os.path.join(recipe, "save_models", f"{name}_best_model")):
        if os.path.isfile(os.path.join(directory, "config.json")):
            return directory
    return None


def runs_to_move(results, hub_names):
    """The runs that are moved, and the ones that are left with the reason: ([Move], [(path, reason)])."""
    moves, left, sources = [], [], {}
    for path, written in results:
        hyperparameters = written["hyperparameters"]
        recipe = os.path.dirname(os.path.dirname(path))
        model = model_of(hyperparameters, os.path.join(recipe, "scripts"), hub_names)
        if model is None:
            left.append((path, f"its model, {hyperparameters['model_name']}, is the copy of a model whose name on the HuggingFace Hub "
                               f"is not known: add this name to {os.path.basename(paths.MODELS_FILE)}"))
            continue
        task = hyperparameters["task"]
        name = create_run_name(arguments_now(hyperparameters, model))
        target = os.path.join(paths.RUNS_DIR, task, f"{name}.json")
        if target in sources or os.path.exists(target):
            left.append((path, f"it is the same run as {shown(sources.get(target, target))}"))
            continue
        sources[target] = path

        model_target = os.path.join(paths.FINE_TUNED_DIR, task, name)
        kept = kept_model_of(path, written)
        # Only a model of the recipe is moved: one that the run was asked to keep somewhere else stays there
        moved = kept is not None and os.path.dirname(kept) == os.path.join(recipe, "save_models") and not os.path.exists(model_target)
        if written.get("model_name") is None:
            model_name, note = None, "its model was not kept"
        elif kept is not None and not moved:
            model_name, note = kept, f"its model stays in {shown(kept)}"
        else:
            # From the directory of the results, as a run writes it
            model_name = os.path.relpath(model_target, os.path.dirname(target)).replace(os.sep, "/")
            note = f"with its model, {shown(model_target)}" if moved or os.path.exists(model_target) else "its model is not there any more"

        def do(path=path, written=written, target=target, model=model, model_name=model_name, kept=kept if moved else None, model_target=model_target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if kept is not None:
                os.makedirs(os.path.dirname(model_target), exist_ok=True)
                shutil.move(kept, model_target)
            written = dict(written, model_name=model_name, hyperparameters=dict(written["hyperparameters"], model=model), migrated_from=shown(path))
            with open(target, "w", encoding="utf-8") as f:
                json.dump(written, f, ensure_ascii=False, indent=4)
            os.remove(path)

        moves.append(Move(path, target, do, note))
    return moves, left


# ---------------------------------------------------------------------------------------------
# The corpora
# ---------------------------------------------------------------------------------------------

def corpora_to_move():
    """The datasets that the earlier layout saved in the recipes: ([Move], [(path, reason)])."""
    moves, left = [], []
    for path in sorted(glob(os.path.join(paths.RECIPES_DIR, "*", "data", "local_hf_*"))):
        if not os.path.isfile(os.path.join(path, "dataset_dict.json")):
            continue
        recipe = os.path.basename(os.path.dirname(os.path.dirname(path)))
        subset = os.path.basename(path)[len("local_hf_"):]
        subset = None if subset == "None" else subset
        corpus = corpus_registry.CORPORA.get(recipe)
        name = corpus.name if corpus is not None else recipe
        target = corpus_store.directory(name, subset)
        if os.path.exists(os.path.join(target, corpus_store.DATASET)) or corpus_store.is_saved(target):
            left.append((path, f"{shown(target)} is already saved"))
            continue
        # The earlier layout did not write where a corpus came from: only what is certain is written
        if corpus is not None and isinstance(corpus.source, corpus_sources.Hub):
            source = {"type": corpus.source.kind, "repository": corpus.source.repository, "revision": None}
        elif corpus is not None and corpus.source is None:
            source = {"type": "files", "converter": corpus.converter, "directory": None}
        else:
            source = {"type": "unknown"}
        saved = datetime.date.fromtimestamp(os.path.getmtime(os.path.join(path, "dataset_dict.json"))).isoformat()

        def do(path=path, target=target, name=name, subset=subset, source=source, saved=saved):
            corpus_store.adopt(path, target, name, subset, source, saved)

        moves.append(Move(path, target, do))
    return moves, left


# ---------------------------------------------------------------------------------------------
# The copies of the models
# ---------------------------------------------------------------------------------------------

def copies_to_move(hub_names):
    """The copies of models of the HuggingFace Hub, which get their names back: ([Move], [(path, reason)])."""
    moves, left = [], []
    for path in earlier_copies():
        name = hub_names.get(os.path.basename(path))
        if name is None:
            left.append((path, f"the name of this model on the HuggingFace Hub is not known: add it to {os.path.basename(paths.MODELS_FILE)}"))
            continue
        target = model_store.local_copy(name)
        if os.path.exists(target):
            left.append((path, f"{shown(target)} is already saved"))
            continue

        def do(path=path, target=target, name=name):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.move(path, target)
            with open(os.path.join(target, model_store.MANIFEST), "w", encoding="utf-8") as f:
                # The earlier layout did not write which revision of the model it downloaded, nor when
                json.dump({"name": name, "revision": None, "saved": None}, f, ensure_ascii=False, indent=4)
                f.write("\n")

        moves.append(Move(path, target, do, f"the copy of {name}", name))
    return moves, left


# ---------------------------------------------------------------------------------------------
# The YAML files of the recipes
# ---------------------------------------------------------------------------------------------

def yaml_files_to_change():
    """The YAML files that give the directories of the earlier layout: ([Move], [(path, reason)])."""
    moves, left = [], []
    for path in sorted(glob(os.path.join(paths.RECIPES_DIR, "*", "yaml", "*.yaml"))):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        found = {name: value.strip().strip("'\"").rstrip("/") for name, value in re.findall(r"^(output_dir|run_dir|data_dir):(.*)$", text, re.M)}
        if not found:
            continue
        others = sorted(name for name, value in found.items() if value != DIRECTORIES_OF_A_RECIPE[name])
        if others:
            left.append((path, f"{', '.join(others)}: not the {'directory' if len(others) == 1 else 'directories'} of the earlier layout. A path of a YAML "
                               "file is read from the directory of this file; `data_dir` is now the directory of the corpora"))
            continue

        def do(path=path, text=text):
            with open(path, "w", encoding="utf-8") as f:
                f.write(re.sub(r"^(output_dir|run_dir|data_dir):.*\n?", "", text, flags=re.M))

        moves.append(Move(path, path, do, f"{', '.join(found)} removed"))
    return moves, left


def has_nothing_left(directory):
    """Whether a directory only has what nothing reads: the bytecode of scripts, and what a file browser writes.

    A script is something, a link too, and so is a directory that cannot be read.
    """
    not_read = []
    for where, directories, files in os.walk(directory, onerror=not_read.append):
        if "__pycache__" in os.path.relpath(where, directory).split(os.sep):
            continue
        if any(file != ".DS_Store" for file in files) or any(os.path.islink(os.path.join(where, name)) for name in directories):
            return False
    return not not_read


def left_by_the_recipes():
    """The directories that the recipes of the benchmark had before they were in the directory of their language, and that have nothing left.

    Git moved the files of a recipe that it tracks. The directory that the recipe had may still
    be there, with what Git does not track: what the earlier layout kept in it, which is moved,
    and the bytecode of its scripts. A recipe that is not in the directory of its language is
    someone's own: its directory is not one of them.
    """
    found = []
    for directory in sorted(glob(os.path.join(paths.RECIPES_DIR, "*"))):
        of_today = os.path.join(paths.RECIPES_DIR, FRENCH, os.path.basename(directory))
        if os.path.isdir(directory) and not os.path.islink(directory) and os.path.isdir(of_today) and has_nothing_left(directory):
            found.append(directory)
    return found


def remove_empty_directories():
    """Remove the directories of the earlier layout that have nothing left, and the ones that the recipes of the benchmark left.

    ([the latter], [(one of them that could not be removed, why)]): the bytecode of a script
    may be someone else's.
    """
    for name in ("runs", "save_models", "data"):
        for directory in glob(os.path.join(paths.RECIPES_DIR, "*", name)):
            if os.path.isdir(directory) and not os.listdir(directory):
                os.rmdir(directory)
    removed, kept = [], []
    for directory in left_by_the_recipes():
        try:
            shutil.rmtree(directory)
        except OSError as error:
            kept.append((directory, error))
        else:
            removed.append(directory)
    return removed, kept


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--move", action="store_true", help="Move the files: without it, what would be moved is only listed.")
    return parser.parse_args()


def main():
    args = arguments()
    results = earlier_results()
    hub_names = names_on_the_hub(results)
    kinds = {
        "runs": runs_to_move(results, hub_names),
        "corpora": corpora_to_move(),
        "copies of models": copies_to_move(hub_names),
        "YAML files": yaml_files_to_change(),
    }

    for kind, (moves, _) in kinds.items():
        if moves:
            print(f"{kind}:")
        for move in moves:
            where = shown(move.source) if move.source == move.target else f"{shown(move.source)} -> {shown(move.target)}"
            print(f"  {where}" + (f" ({move.note})" if move.note else ""))
            if args.move:
                move.do()
    left = [(path, reason) for _, of_the_kind in kinds.values() for path, reason in of_the_kind]
    if earlier_models_file():
        missing = [model for model in earlier_models_file() if model not in model_store.short_names()]
        left.append((os.path.join(paths.REPO_DIR, EARLIER_MODELS_FILE), (
            f"it is not read any more: the models to evaluate are in {os.path.basename(paths.MODELS_FILE)}, with their short names"
            + (f". It does not have {', '.join(missing)}" if missing else ", which has all of its models"))))
    if left:
        print("left where they are:")
        for path, reason in left:
            print(f"  {shown(path)}: {reason}")
    # What the recipes of the benchmark left where they were, once what the earlier layout kept there is moved
    emptied, not_removed = remove_empty_directories() if args.move else (left_by_the_recipes(), [])

    counts = ", ".join(f"{len(moves)} {kind}" for kind, (moves, _) in kinds.items())
    if not any(moves for moves, _ in kinds.values()):
        print("Nothing to move: no run, corpus or model of the earlier layout" + (", but what is left where it is." if left else "."))
    elif args.move:
        print(f"Moved: {counts}.")
    else:
        print(f"To move: {counts}. Nothing was moved: give --move to move them.")
    if emptied:
        names, of_today = ", ".join(shown(directory) for directory in emptied), shown(os.path.join(paths.RECIPES_DIR, FRENCH))
        print(f"Removed {names}: nothing was left there, and these recipes are in {of_today}/." if args.move else
              f"Nothing is left in {names} but what nothing reads, as the bytecode of scripts: these recipes are in {of_today}/. "
              "Give --move to remove these directories.")
    for directory, error in not_removed:
        print(f"{shown(directory)} has nothing left, and could not be removed: {error}")
    if kinds["copies of models"][0]:
        # They are read as they are: nothing says how they were saved, nor which revision of their models they are.
        # The command names them: without a name, it only saves the models of `models.yaml`
        names = " ".join(move.model for move in kinds["copies of models"][0])
        print(f"The copies of models are the ones that the earlier scripts saved: they may not be the files that the HuggingFace Hub has for these models "
              f"(see docs/model.md). `python -m drbenchmark.model.cli download {names} --force` saves them again, {model_store.HUB}.")


if __name__ == '__main__':
    main()
