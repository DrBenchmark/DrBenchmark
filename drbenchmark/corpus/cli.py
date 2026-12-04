"""The corpora of the catalogue, and the ones of your own.

    python -m drbenchmark.corpus.cli download
    python -m drbenchmark.corpus.cli download QUAERO CAS
    python -m drbenchmark.corpus.cli download E3C --languages en it
    python -m drbenchmark.corpus.cli list
    python -m drbenchmark.corpus.cli catalogue --languages es
    python -m drbenchmark.corpus.cli catalogue FRACCO
    python -m drbenchmark.corpus.cli info QUAERO medline
    python -m drbenchmark.corpus.cli verify
    python -m drbenchmark.corpus.cli prepare DEFT2019 --from <directory of its distribution>
    python -m drbenchmark.corpus.cli import --name mycorpus --format conll --train train.conll --validation dev.conll --test test.conll
    python -m drbenchmark.corpus.cli export QUAERO medline --format conll --output exported/

A corpus is saved in `corpora/<corpus>/<subset>/`, in one format whatever it comes from: its
splits, and a manifest, `corpus.json`, which says where it comes from, its language, the size of its
splits, its columns, the names of its classes and a fingerprint of its examples. The runs read the
corpora there.

- `download` saves the corpora of the catalogue that are downloaded, from the HuggingFace Hub or
  from where their authors distribute them: the ones that are named, or the ones of the
  benchmark, which is in French. A corpus that is saved is not downloaded again without
  `--force`. `--revision` saves another revision of one corpus of the Hub than the last one.
  `--languages` saves the subsets that a corpus has in other languages than its own, which the
  tasks named `<task>@<language>` read, and, when no corpus is named, what every corpus of
  the catalogue has in these languages: `--languages es` saves the Spanish corpora too.
- `list` shows the corpora, their subsets, their language and whether they are saved; `info`
  prints the manifest of a corpus; `verify` checks that the saved corpora are as their manifests say.
- `catalogue` shows what the catalogue says of the corpora, saved or not: what each of them is,
  its languages, how it is obtained and where it comes from. A corpus that is named is
  described whole, with its subsets, its page and the files that it is made of.
- `prepare` saves a corpus from the files of its distribution, which are on the disk: DEFT-2019,
  whose access is restricted, or a corpus that is read where its authors distribute it.
  `--languages` saves the subsets of its other languages, as for `download`.
- `import` saves a corpus of your own, from one file for each split: CoNLL for the labels of words,
  CSV, TSV or JSON lines for the other tasks. The files may be the ones of an archive of the web (`--url`).
- `export` writes the splits of a saved corpus in files of these formats.
"""

import argparse
import json
import logging
import os
import sys

from . import base, formats, registry, sources, store
from .. import dependencies, paths


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    names = ", ".join(corpus.name for corpus in registry.CORPORA.values())

    download = commands.add_parser("download", help="Save corpora that are downloaded: from the HuggingFace Hub, or from where their authors distribute them.")
    download.add_argument("corpora", nargs="*", metavar="CORPUS",
                          help=f"Corpora to save (default: the ones of the benchmark that are downloaded, which are in {registry.FRENCH}, or with --languages what "
                               f"every corpus has in these languages). The corpora: {names}. "
                               "Another dataset of the Hub is given by the name of its repository: `organisation/dataset`.")
    download.add_argument("--subset", default=None, help="Subset to save of a dataset that is not a corpus of the catalogue (default: it has none).")
    download.add_argument("--languages", nargs="+", default=None, metavar="LANGUAGE",
                          help="Languages to save of the corpora, by their codes: `--languages en it` (default: the language of each corpus, fr for the ones of the benchmark). "
                               f"The corpora that have other languages: {other_languages()}. For a dataset that is not a corpus of the catalogue: the language that it is in.")
    download.add_argument("--revision", default=None, help="Branch, tag or commit to save of one corpus of the Hub (default: the last commit of its main branch).")
    download.add_argument("--force", action="store_true", help="Download again the corpora that are saved: the subsets of their own language, or the ones of --languages.")

    listing = commands.add_parser("list", help="List the corpora, their subsets, their language and whether they are saved.")
    catalogue = commands.add_parser(
        "catalogue", help="Show what the catalogue says of the corpora: what each of them is, its languages, how it is obtained and where it comes from.")
    catalogue.add_argument("corpora", nargs="*", metavar="CORPUS",
                           help="Corpora to describe whole, with their subsets, their page and their files (default: one line for each corpus).")
    for command, shown in ((listing, "subsets, saved or not, that are"), (catalogue, "corpora that have a subset")):
        command.add_argument("--languages", nargs="+", default=None, metavar="LANGUAGE", help=f"Only the {shown} in these languages, by their codes: fr, en, es...")
        command.add_argument("--access", default=None, choices=base.ACCESS,
                             help="Only the corpora that are obtained in this way: downloaded as they are, downloaded by an account that accepted "
                                  "their conditions, or prepared from files that are asked for.")

    info = commands.add_parser("info", help="Print the manifest of a saved corpus.")
    info.add_argument("corpus", metavar="CORPUS")
    info.add_argument("subset", nargs="?", default=None, metavar="SUBSET", help="One subset (default: all the ones that are saved).")

    verify = commands.add_parser("verify", help="Check that the saved corpora are as their manifests say.")
    verify.add_argument("corpora", nargs="*", metavar="CORPUS", help="Corpora to check (default: all the ones that are saved).")

    prepare = commands.add_parser("prepare", help="Save a corpus from the files of its distribution, which are on the disk.")
    prepare.add_argument("corpus", metavar="CORPUS")
    prepare.add_argument("--from", dest="directory", required=True, metavar="DIRECTORY", help="Directory of the files of the corpus.")
    prepare.add_argument("--languages", nargs="+", default=None, metavar="LANGUAGE",
                         help="Languages to save of the corpus, by their codes, as for `download`: `--languages it nl` (default: the language of the corpus).")

    imported = commands.add_parser("import", help="Save a corpus of your own, from one file for each split.")
    imported.add_argument("--name", required=True, help="Name of the corpus: the one that the YAML file of a task gives as its dataset.")
    imported.add_argument("--subset", default=None, help="Subset of the corpus that the files are (default: the corpus has none).")
    imported.add_argument("--language", default=None, metavar="LANGUAGE", help="Language of the corpus, by its code: fr, en, it... (default: its manifest does not say it).")
    imported.add_argument("--format", default=None, choices=formats.FORMATS, help="Format of the files (default: from the end of their names).")
    for split in sources.SPLITS:
        without = "" if split in sources.REQUIRED else " A corpus may have none: the model that a run keeps is then the one of its last epoch."
        imported.add_argument(f"--{split}", required=split in sources.REQUIRED, default=None, metavar="FILE", help=f"File of the {split} set.{without}")
    imported.add_argument("--url", default=None, help="Address of an archive that has the files: they are then given by their paths in it.")
    imported.add_argument("--sha256", default=None, help="SHA-256 that the archive of --url has to have.")
    imported.add_argument("--tags-column", default="ner_tags", metavar="NAME", help="CoNLL: name of the column of the labels of the words (default: ner_tags).")
    imported.add_argument("--class-column", action="append", default=[], metavar="NAME", help="Column that has one class for an example.")
    imported.add_argument("--labels-column", action="append", default=[], metavar="NAME", help="Column that has several labels, separated by `|`.")
    imported.add_argument("--score-column", action="append", default=[], metavar="NAME", help="Column that has a number.")
    imported.add_argument("--words-column", action="append", default=[], metavar="NAME", help="Column that has the words of a sentence, separated by spaces.")
    imported.add_argument("--force", action="store_true", help="Replace a corpus that is saved with this name.")

    export = commands.add_parser("export", help="Write the splits of a saved corpus in files.")
    export.add_argument("corpus", metavar="CORPUS")
    export.add_argument("subset", nargs="?", default=None, metavar="SUBSET")
    export.add_argument("--format", required=True, choices=formats.FORMATS)
    export.add_argument("--output", default=".", metavar="DIRECTORY", help="Directory of the files (default: the current one).")
    export.add_argument("--tags-column", default=None, metavar="NAME", help="CoNLL: column of the labels of the words (default: the one that has them).")
    return parser.parse_args()


def corpus_of(name, of_the_catalogue=False):
    """A corpus of the catalogue, by its name whatever its case, or a dataset of the HuggingFace Hub, by the name of its repository."""
    corpus = registry.find(name)
    if corpus is None or (of_the_catalogue and not registry.is_of_the_catalogue(name)):
        raise store.CorpusError(
            f"{name} is not a corpus of the catalogue. Its corpora are: {', '.join(corpus.name for corpus in registry.CORPORA.values())}"
            + ("" if of_the_catalogue else ". Another dataset of the HuggingFace Hub is given by the name of its repository: `organisation/dataset`"))
    return corpus


def named(corpus, subset):
    return corpus + (f" ({subset})" if subset else "")


def other_languages():
    """The corpora of the catalogue that have other languages than their own, with them: a text."""
    return ", ".join(f"{corpus.name} ({', '.join(corpus.languages()[1:])})" for corpus in registry.CORPORA.values() if corpus.others)


def to_save(asked, are_named, only_subset, languages):
    """What is saved of each corpus that is asked for: [(corpus, its subsets to save, the language that is given for them)].

    Without languages, the subsets of the language of each corpus: the French ones, for a
    corpus of the benchmark. With languages, the subsets that a corpus of the catalogue has in
    them: a corpus that is named has to have each of them, and when no corpus is named, the
    ones that have none of them have nothing to save. A dataset that is not a corpus of the
    catalogue is in the one language that is given.
    """
    if languages is None:
        return [(corpus, corpus.subsets if only_subset is None else (only_subset,), None) for corpus in asked]
    languages = list(dict.fromkeys(store.code_of(language) for language in languages))
    others = f". The corpora that have other languages than their own: {other_languages()}"
    saved = []
    for corpus in asked:
        if not registry.is_of_the_catalogue(corpus.name):
            if len(languages) != 1:
                raise store.CorpusError(f"{corpus.name} is not a corpus of the catalogue: --languages is then the one language that it is in")
            saved.append((corpus, corpus.subsets if only_subset is None else (only_subset,), languages[0]))
            continue
        missing = [language for language in languages if language not in corpus.languages()]
        if missing and are_named:
            raise store.CorpusError(f"{corpus.name} has no subset in {', '.join(missing)}: its subsets are in {', '.join(corpus.languages())}" + others)
        saved.append((corpus, corpus.in_languages(languages), None))
    nowhere = [language for language in languages if not any(language in corpus.languages() for corpus, _, _ in saved)]
    if nowhere and not are_named:
        raise store.CorpusError(f"No corpus of the catalogue has a subset in {', '.join(nowhere)}" + others)
    return saved


def saved_without_a_name(languages=None):
    """The corpora that are saved when none is named, among the ones that are downloaded: the ones of the benchmark, which are in French.

    With languages, every corpus of the catalogue: what each of them has in these languages
    is saved, and the corpora of another language are among them.
    """
    return [corpus for corpus in registry.CORPORA.values() if corpus.source is not None and (languages is not None or corpus.language == registry.FRENCH)]


def download(names, force, only_subset=None, revision=None, languages=None):
    asked = [corpus_of(name) for name in names] or saved_without_a_name(languages)
    if only_subset is not None and (len(asked) != 1 or registry.is_of_the_catalogue(asked[0].name)):
        raise store.CorpusError("--subset is the subset of one dataset that is not a corpus of the catalogue: the subsets that its corpora have in their own language are all saved, "
                                "and the ones of other languages with --languages")
    if revision is not None and len(names) != 1:
        raise store.CorpusError("--revision is the revision of one corpus: give this corpus")
    for corpus, subsets, language in to_save(asked, bool(names), only_subset, languages):
        if corpus.source is None:
            raise store.CorpusError(f"{corpus.name}: " + store.how_to_save(corpus.name, None))
        if revision is not None:
            if not isinstance(corpus.source, sources.Hub):
                raise store.CorpusError(f"--revision is the revision of a corpus of the HuggingFace Hub: the files of {corpus.name} are the ones that their SHA-256 say")
            corpus = corpus.with_source(sources.Hub(corpus.source.repository, revision))
        # The files that several subsets of the corpus are made of are downloaded once, and kept from one subset to the next
        with sources.several_subsets(corpus.source):
            for subset in subsets:
                path = store.directory(corpus.name, subset)
                if store.is_saved(path) and not force:
                    logging.info(f">> {named(corpus.name, subset)} is saved in {path}")
                    continue
                logging.info(f">> Downloading {named(corpus.name, subset)}")
                store.fetch(corpus, subset, path, language=language)
        # What is downloaded again is what the command saves: the subsets of the other languages are the ones of `--languages`
        for subset in corpus.in_languages(corpus.languages()[1:]) if force and languages is None else ():
            if store.is_saved(store.directory(corpus.name, subset)):
                logging.info(f">> {named(corpus.name, subset)} is left as it is saved: `--languages {corpus.language_of(subset)}` downloads it again")


def in_columns(table):
    """The lines of a table whose columns are aligned: its first row has their names."""
    widths = [max(len(row[column]) for row in table) for column in range(len(table[0]))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in table]


def chosen(languages=None, access=None):
    """The corpora of the catalogue that have a subset in one of the languages and that are obtained in a way, and the codes of these languages: every corpus, without a language and without a way."""
    languages = None if languages is None else list(dict.fromkeys(store.code_of(language) for language in languages))
    return [corpus for corpus in registry.CORPORA.values()
            if access in (None, corpus.access) and (languages is None or set(languages) & set(corpus.languages()))], languages


def place_of(corpus):
    """Where a corpus comes from, in a few words: a corpus that has no source is prepared from its files."""
    return corpus.source.where if corpus.source is not None else "its files (prepare)"


def listed(languages=None, access=None):
    """The corpora of the catalogue, then the other ones that are saved: a table, and the other languages that can be saved.

    The subsets of a corpus of the catalogue are the ones of its own language, saved or not, then
    the ones of its other languages that are saved. With languages, the subsets are the ones that the
    corpora have in these languages, saved or not; with a way to obtain a corpus, the corpora
    are the ones of the catalogue that are obtained in this way.
    """
    saved = {(corpus, subset): manifest for corpus, subset, manifest in store.saved_corpora()}
    corpora, languages = chosen(languages, access)
    rows = []
    for corpus in corpora:
        source = corpus.source.label if corpus.source is not None else "its files (prepare)"
        subsets = corpus.subsets if languages is None else corpus.in_languages([language for language in corpus.languages() if language in languages])
        for subset in subsets:
            manifest = saved.pop((registry.name_of(corpus.name), subset or store.DEFAULT), None)
            rows.append((corpus.name, subset or "-", corpus.language_of(subset), source, manifest))
        for subset in corpus.in_languages(corpus.languages()[1:]) if languages is None else ():
            manifest = saved.pop((registry.name_of(corpus.name), subset), None)
            if manifest is not None:
                rows.append((corpus.name, subset, store.language_of(manifest), source, manifest))
    for (corpus, subset), manifest in saved.items():
        # What is saved and is not a subset that the catalogue names: it says its language. A subset of a corpus of the catalogue is
        # obtained as its corpus, and nothing says how another corpus was
        obtained = getattr(registry.CORPORA.get(corpus), "access", None)
        if access in (None, obtained) and (languages is None or store.language_of(manifest) in languages):
            rows.append((manifest.get("corpus") or corpus, manifest.get("subset") or "-", store.language_of(manifest), (manifest.get("source") or {}).get("type", "?"), manifest))

    table = [["corpus", "subset", "language", "source", "saved", "train", "validation", "test"]]
    for corpus, subset, language, source, manifest in rows:
        sizes = [str((manifest or {}).get("splits", {}).get(split, "-")) for split in sources.SPLITS]
        table.append([corpus, subset, language or "-", source, manifest["saved"] if manifest else "no", *sizes])
    return "\n".join(in_columns(table) + ["", f"Other languages, which `download <corpus> --languages <language> ...` saves: {other_languages()}."])


def catalogue(names=(), languages=None, access=None):
    """What the catalogue says of the corpora: one line for each of them, or the whole description of the ones that are named."""
    if names and (languages is not None or access is not None):
        raise store.CorpusError("--languages and --access choose corpora of the catalogue: the corpora that are named are described whatever their languages and the way they are obtained")
    if names:
        return "\n\n".join(described(corpus_of(name, of_the_catalogue=True)) for name in names)
    corpora, _ = chosen(languages, access)
    table = [["corpus", "languages", "access", "licence", "source", "what it is"]]
    table += [[corpus.name, ", ".join(corpus.languages()), corpus.access, corpus.licence or "-", place_of(corpus), corpus.description or "-"] for corpus in corpora]
    return "\n".join(in_columns(table))


def described(corpus):
    """The whole description of a corpus of the catalogue: what its class says, and what is saved of it."""
    subsets = [f"{language}: {', '.join(subset or '-' for subset in corpus.in_languages([language]))}" for language in corpus.languages()]
    files = [f"{name}  {sha256}  {url}" + (f"  ({subset})" if subset else "")
             for subset, of_the_subset in getattr(corpus.source, "files", {}).items() for name, (url, sha256) in of_the_subset.items()]
    saved = [f"{subset} ({manifest['saved']})" for name, subset, manifest in store.saved_corpora() if name == registry.name_of(corpus.name)]
    lines = [
        ("module", type(corpus).__module__),
        ("page", corpus.homepage or "-"),
        ("access", corpus.access),
        ("licence", corpus.licence or ("the one that the HuggingFace Hub gives" if isinstance(corpus.source, sources.Hub) else "-")),
        ("source", place_of(corpus)),
        *(("subsets" if number == 0 else "", line) for number, line in enumerate(subsets)),
        *(("files" if number == 0 else "", line) for number, line in enumerate(files)),
        ("saved", ", ".join(saved) if saved else "no. " + store.how_to_save(corpus.name, None)),
    ]
    width = max(len(name) for name, _ in lines)
    return "\n".join([f"{corpus.name}: {corpus.description or '-'}"] + [f"    {name.ljust(width)}  {value}" for name, value in lines])


def saved_subsets(name, subset=None):
    """The directories where a corpus is saved, for a subset or for all of them."""
    key = registry.name_of(name)
    found = [(saved_subset, os.path.join(paths.CORPORA_DIR, corpus, saved_subset))
             for corpus, saved_subset, _ in store.saved_corpora() if corpus == key and subset in (None, saved_subset)]
    if not found and subset is None and len(getattr(registry.find(name), "subsets", ())) > 1:
        # No subset is asked for, and the corpus has several: none of them is saved
        raise store.CorpusError(f"No subset of the corpus {name} is saved in {os.path.join(paths.CORPORA_DIR, key)}.\n" + store.how_to_save(name, None))
    if not found:
        raise store.CorpusError(store.not_saved(name, subset))
    return found


def info(name, subset):
    for _, path in saved_subsets(name, subset):
        print(path)
        print(json.dumps(store.manifest_of(path), ensure_ascii=False, indent=4))


def verify(names):
    """Check the saved corpora: the number of the ones that are not as their manifests say."""
    checked = [(corpus, subset) for corpus, subset, _ in store.saved_corpora() if not names or corpus in {registry.name_of(name) for name in names}]
    missing = [name for name in names if registry.name_of(name) not in {corpus for corpus, _ in checked}]
    if missing:
        raise store.CorpusError(f"{', '.join(missing)}: not saved in {paths.CORPORA_DIR}")
    changed = 0
    for corpus, subset in checked:
        problems = store.verify(os.path.join(paths.CORPORA_DIR, corpus, subset))
        changed += bool(problems)
        print(f"{named(corpus, None if subset == store.DEFAULT else subset)}: {'as it was saved' if not problems else 'CHANGED'}")
        for problem in problems:
            print(f"    {problem}")
    print(f"{len(checked)} saved, {changed} changed")
    return changed


def prepare(name, directory, languages=None):
    corpus = corpus_of(name, of_the_catalogue=True)
    if corpus.converter is None:
        raise store.CorpusError(f"{corpus.name} is on the HuggingFace Hub: it is saved with `python -m drbenchmark.corpus.cli download {corpus.name}`")
    # The subsets of the language of the corpus, or the ones that it has in the languages that are asked for, as `download` saves them
    [(_, subsets, _)] = to_save([corpus], True, None, languages)
    for subset in subsets:
        try:
            dataset = corpus.convert(directory, subset)
        except FileNotFoundError as error:
            raise store.CorpusError(str(error))
        path = store.directory(corpus.name, subset)
        source = {"type": "files", "converter": corpus.converter, "directory": os.path.abspath(directory)}
        manifest = store.save(dataset, path, corpus.name, subset, source, getattr(corpus.source, "licence", None))
        print(f"{named(corpus.name, subset)} is saved in {path}: " + ", ".join(f"{size} {split}" for split, size in manifest["splits"].items()))


def format_of(args):
    """The format of the files of an import: the one that is given, or the one that the ends of their names say."""
    if args.format is not None:
        return args.format
    found = {formats.EXTENSIONS.get(os.path.splitext(getattr(args, split))[1].lower()) for split in sources.SPLITS if getattr(args, split)}
    if len(found) != 1 or None in found:
        raise store.CorpusError("Give the format of the files with --format: the ends of their names do not say one format")
    return found.pop()


def import_corpus(args):
    file_format = format_of(args)
    language = store.code_of(args.language) if args.language else None
    path = store.directory(args.name, args.subset)
    if store.is_saved(path) and not args.force:
        raise store.CorpusError(f"{named(args.name, args.subset)} is already saved in {path}: give --force to replace it")
    if registry.is_of_the_catalogue(args.name):
        raise store.CorpusError(f"{args.name} is the name of a corpus of the catalogue: give another name to yours")
    # A corpus that has no validation set has no file for it
    files = {split: getattr(args, split) for split in sources.SPLITS if getattr(args, split)}

    def reader(file):
        return formats.read(file, file_format, args.tags_column)

    source = sources.Url(files, file_format, args.url, args.sha256, reader) if args.url else sources.Files(files, file_format, reader)
    try:
        examples = source.examples()
    except sources.SourceError as error:
        raise store.CorpusError(str(error))
    dataset = store.build(
        examples, tags_column=args.tags_column if file_format == "conll" else None, class_columns=args.class_column,
        labels_columns=args.labels_column, score_columns=args.score_column, words_columns=args.words_column,
    )
    manifest = store.save(dataset, path, args.name, args.subset, source.describe()[0], language=language)
    print(f"{named(args.name, args.subset)} is saved in {path}: " + ", ".join(f"{size} {split}" for split, size in manifest["splits"].items()))
    for column, names in manifest["classes"].items():
        print(f"    {column}: {len(names)} classes ({', '.join(names[:8])}{', ...' if len(names) > 8 else ''})")


def readable(dataset):
    """The examples of a split as they are written in a file: the classes by their names."""
    features = dataset.features
    classes = {column: store.class_names(feature) for column, feature in features.items() if store.class_names(feature) is not None}
    examples = []
    for example in dataset:
        row = dict(example)
        for column, names in classes.items():
            value = row[column]
            row[column] = [names[index] for index in value] if isinstance(value, list) else names[value]
        examples.append(row)
    return examples


def export(args):
    (subset, path), = saved_subsets(args.corpus, args.subset)[:1] if args.subset else saved_subsets(args.corpus)[:1]
    if args.subset is None and len(saved_subsets(args.corpus)) > 1:
        raise store.CorpusError(f"{args.corpus} has several subsets: give one of {', '.join(name for name, _ in saved_subsets(args.corpus))}")
    dataset = store.load_saved(path)
    manifest = store.manifest_of(path)
    os.makedirs(args.output, exist_ok=True)
    name = registry.name_of(args.corpus) + ("" if subset == store.DEFAULT else f"-{subset}")
    features = dataset[sources.SPLITS[0]].features
    lists_of_words = [column for column, kind in manifest["columns"].items() if kind == "list of string"]
    tags = args.tags_column or next((column for column, kind in manifest["columns"].items() if kind == "list of class"), None)
    for split in dataset:
        examples = readable(dataset[split])
        target = os.path.join(args.output, f"{name}-{split}.{args.format}")
        if args.format == "conll":
            if "tokens" not in features or tags is None or manifest["columns"].get(tags) != "list of class":
                raise store.CorpusError(f"{args.corpus} does not label words: its examples are not written in a CoNLL file. Its columns are {', '.join(manifest['columns'])}")
            formats.write_conll(target, examples, "tokens", tags)
        elif args.format == "jsonl":
            formats.write_jsonl(target, examples)
        else:
            # The words of a sentence are separated by spaces, the labels of an example by `|`
            formats.write_table(target, examples, list(features), "," if args.format == "csv" else "\t", {column: " " for column in lists_of_words})
        print(f"{target}: {len(examples)} examples")


@dependencies.said
def main():
    args = arguments()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO
    )
    if args.command == "download":
        download(args.corpora, args.force, args.subset, args.revision, args.languages)
    elif args.command == "list":
        print(listed(args.languages, args.access))
    elif args.command == "catalogue":
        print(catalogue(args.corpora, args.languages, args.access))
    elif args.command == "info":
        info(args.corpus, args.subset)
    elif args.command == "verify":
        sys.exit(1 if verify(args.corpora) else 0)
    elif args.command == "prepare":
        prepare(args.corpus, args.directory, args.languages)
    elif args.command == "import":
        import_corpus(args)
    elif args.command == "export":
        export(args)


if __name__ == '__main__':
    try:
        main()
    except store.CorpusError as error:
        sys.exit(str(error))
