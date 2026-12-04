# Corpora

A corpus is a dataset with the splits of a task, `train` and `test`, and `validation` when it has a validation set, or several of them: its subsets. The runs and the tools read every corpus in one format, where it is saved, whatever it comes from: the HuggingFace Hub, the files that its authors distribute, files that you have, or an archive of the web.

```bash
python -m drbenchmark.corpus.cli list                    # the corpora, their subsets, their language and whether they are saved
python -m drbenchmark.corpus.cli catalogue               # what each corpus is, its languages, how it is obtained and where it comes from
python -m drbenchmark.corpus.cli download                # save the corpora of the benchmark that are downloaded: the French ones
python -m drbenchmark.corpus.cli download QUAERO CAS     # or some of them
python -m drbenchmark.corpus.cli download E3C --languages en it   # the English and Italian subsets of a corpus that has other languages
python -m drbenchmark.corpus.cli info QUAERO medline     # the manifest of a saved corpus
python -m drbenchmark.corpus.cli verify                  # are the saved corpora as their manifests say?
```

## The format

A subset of a corpus is saved in `corpora/<corpus>/<subset>/`:

- `dataset/`: its splits, as the library `datasets` saves them. The classes of a column have their names there;
- `corpus.json`: its manifest.

```json
{
    "format": 1,
    "corpus": "QUAERO",
    "subset": "medline",
    "language": "fr",
    "source": {"type": "hub", "repository": "DrBenchmark/QUAERO", "revision": "7e6fcf07b38b751309784a9152d17675cc6f9f44"},
    "licence": "other",
    "saved": "2026-11-20",
    "splits": {"train": 833, "validation": 832, "test": 833},
    "columns": {"id": "string", "document_id": "string", "tokens": "list of string", "ner_tags": "list of class"},
    "classes": {"ner_tags": ["O", "B-LIVB", "I-LIVB", "B-PROC", "..."]},
    "fingerprint": "sha256:1b317daa11b3d4c39c63f4af7bbbabcc983c032815c38d5d8710d706f3587cba"
}
```

- The source of a corpus of the Hub has the commit of its repository that was saved, and the licence is the one that the Hub gives.
- The source of a corpus that is read where its authors distribute it has the address and the SHA-256 of each of its files, and the name of the corpus of the [catalogue](#the-catalogue) whose class read them: `{"type": "web", "converter": ..., "files": {...}}`. The licence is the one that its authors give.
- `<corpus>` is the name of the dataset in lower case, without `DrBenchmark/`: `quaero`. The dataset of another organisation keeps its organisation, `someone__quaero`: it is not the corpus of the benchmark that has the same name.
- `<subset>` is `default` for a corpus that has no subset. The only subset of MORFITT and of CLISTER, `source`, is the one that is meant when none is given.
- The language is the one of the examples, by its ISO 639 code: `fr` for the subsets of the benchmark, the code of [another language](#other-languages) for the subsets that `download --languages` saves, and the one that `import --language` gives to a corpus of your own, which may not say it (`null`). A corpus that was saved before the manifests said the language is read with the one of its subset. The results of a run say the language of the corpus that it read, with its source and its fingerprint, and the card of the model that it keeps has it (`language: en`): a corpus that does not say its language gives none to the card.
- The fingerprint is the SHA-256 of the examples of the splits, in their order, with the names of their classes: it does not depend on the version of `datasets`. `verify` computes it again, and says which corpora are not as their manifests say.
- A corpus is written next to its directory, which then gets it at once: a corpus that is there is whole, even when several runs save it at the same time, as the jobs of a job array do.

## Where a corpus comes from

| Source                         | How it is saved                                                                                         |
|:-------------------------------|:--------------------------------------------------------------------------------------------------------|
| The HuggingFace Hub            | `download`, or the first run that reads it when the network is used (`offline: False`, `--offline false`) |
| Where its authors distribute it | `download`, or the first run that reads it when the network is used: its files are downloaded, checked and converted |
| The files of its distribution  | `prepare DEFT2019 --from <directory>`: DEFT-2019, whose access is restricted ([its README](../recipes/fr/deft2019/README.md)) |
| Files of your own              | `import --name <name> --train ... --validation ... --test ...` (`--validation` for a corpus that has one) |
| An archive of the web          | `import ... --url <address> --sha256 <digest>`: the files are then the ones of the archive               |

With `offline: True` in `config.yaml`, the default value, nothing is downloaded: a corpus has to be saved already. A run is the same one with and without the network: it reads the same directory, and has the same name.

**A corpus that is read where its authors distribute it** is not in the organisation of the benchmark on the Hub: its files are in the repository of its authors, or in an archive. The class of the corpus, in the [catalogue](#the-catalogue), has the address of each file and the SHA-256 that the file has to have: the corpus is always made of the same files, and a file that changed since is refused. The same class makes the three splits of these files. On a machine without the network, the corpus is carried in its directory of `corpora/`, or made of its files with `prepare <corpus> --from <directory>`: the directory has the files under the names that the class gives them, with the archives unpacked. `prepare <corpus> --from <directory> --languages it nl` makes the subsets that the corpus has in other languages, as `download --languages` saves them.

`download` also saves a dataset of the Hub that is not a corpus of the catalogue, by the name of its repository: `download Someone/Dataset --subset fr`. `--revision` saves another revision of one corpus of the Hub than the last one: a branch, a tag or a commit of its repository. The manifest says which commit was saved. `--force` downloads again a corpus that is saved: the subsets of its own language, French for a corpus of the benchmark, or the ones of the languages of `--languages`. The command says which saved subsets of [other languages](#other-languages) it leaves.

## The catalogue

What the toolkit knows of a corpus is in one place: its module of [drbenchmark/corpus/catalogue/](../drbenchmark/corpus/catalogue/), which has the name of the corpus in lower case and defines its class. The module is in the directory of the language of the corpus, by its ISO 639 code: [fr/](../drbenchmark/corpus/catalogue/fr/) has the corpora in French, the ones of the benchmark, and `fr/fracco.py` is the module of FRACCO; [es/](../drbenchmark/corpus/catalogue/es/) has the Spanish ones, which [languages.md](./languages.md) lists with the ones of the other languages. The corpora are the ones of the modules: a corpus is added by its module, and there is no list to add it to.

```python
class FRACCO(Corpus):
    source = Zenodo(17284817, {"FRACCO.zip": "bdd1c949eaa7b2c90a1d9ffe39f0ef2537ef711b9dbc926485c3c84954d772a2"})
    licence = "cc-by-4.0"

    def convert(self, directory, subset=None):
        ...
```

| What the class gives         | What it is                                                                                                                                  |
|:-----------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------|
| `source`                     | Where the corpus comes from: see below. Without it, the corpus is prepared from files that have to be acquired first, as DEFT-2019          |
| `subsets`                    | Its subsets. Without them, a corpus has none, or the ones of its files when it is read where its authors distribute it                      |
| `others`                     | The same subsets in the [other languages](#other-languages) that it has, by language: the tasks in these languages follow from it           |
| `licence`                    | Its licence, for a corpus that is read from files: the Hub gives the one of a corpus that is read there                                     |
| `access`                     | How it is obtained, when it is not downloaded as it is: `CONDITIONS` for a dataset of the Hub whose conditions are to accept first          |
| `homepage`                   | The page where its authors describe it, or distribute it                                                                                    |
| `convert(directory, subset)` | What makes the splits of a subset of the files of a directory, for a corpus that is read from files: the files as they are distributed      |

| Source                               | Where the corpus is                                                                                                              |
|:-------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------|
| `Hub("DrBenchmark/CAS")`             | A dataset of the HuggingFace Hub that has the splits and the columns that the runs read: the library `datasets` loads it          |
| `Zenodo(record, files)`              | Files of a record of Zenodo, by their names. A record is one version of what is deposited, and does not change. `unpacked=` says which files of an archive are unpacked, for one that has much more than the corpus |
| `HubFiles(repository, commit, files)` | Files of a repository of the HuggingFace Hub, by their paths, at one of its commits: the class makes the corpus of them           |
| `GitHub(repository, commit, files)`  | Files of a repository of GitHub, by their paths, at one of its commits. A file that is stored with Git LFS is not read there      |

- `files` gives the SHA-256 of each file, `{name: SHA-256}`, or the files of each subset of a corpus whose subsets have their own, `{subset: {name: SHA-256}}`.
- The name of a corpus is the one of its class, and the one of its module whatever its case: `FRACCO` in `fr/fracco.py`. A class may give another one, `name`. Two corpora do not have the same name, whatever their languages.
- **The language of a corpus is the one of its directory**: its class does not say it, and a class that says another one is refused. A corpus that has several languages has one module, in the directory of the language of its subsets: E3C and MantraGSC are in `fr/`, with their French subsets, and name the subsets of their other languages (`others`). A corpus in Spanish is a module of `es/`: the directory of a language has the code of the language as its name and an `__init__.py`, as the one of French. The toolkit says which directory lacks one of the two, rather than leave its corpora out. A class that is written somewhere else and is made of the class of a corpus of the catalogue is in the language of this corpus, unless it says another one (`language`).
- The docstring of the module describes the corpus: what it is, where it is read, and what its class does of its files. Its first line is the name of the corpus as its authors write it, a colon and what the corpus is, in a sentence: `FRACCO: clinical cases of oncology in French, annotated by hand with the entities of the ICD-O classification.`
- **The module of a corpus loads no library when it is imported.** Every command reads the catalogue, and starts with any Python to say the library that it lacks: the libraries are imported where they are used, in `convert`.
- A module or a directory whose name begins with an underscore is not the one of a corpus, or of a language: what several corpora share.

```bash
python -m drbenchmark.corpus.cli catalogue                          # one line for each corpus
python -m drbenchmark.corpus.cli catalogue --languages es it        # the corpora that have a subset in Spanish or in Italian
python -m drbenchmark.corpus.cli catalogue --access request         # the ones whose files are asked for
python -m drbenchmark.corpus.cli catalogue FRACCO E3C               # these corpora, whole
python -m drbenchmark.corpus.cli list --languages en                # the English subsets, saved or not
```

`catalogue` shows what the classes say, whether the corpora are saved or not, and asks nothing to the network: the languages of a corpus, how it is obtained, its licence, where it comes from and what it is. A corpus that is named is described whole: its page, its subsets by language, the address and the SHA-256 of each of its files, and what is saved of it. `--languages` and `--access` choose the corpora, and the rows of `list`: with languages, `list` shows the subsets of these languages, saved or not.

| Access       | How the corpus is obtained                                                                                                                         |
|:-------------|:---------------------------------------------------------------------------------------------------------------------------------------------------|
| `open`       | It is downloaded as it is                                                                                                                          |
| `conditions` | It is on the HuggingFace Hub with conditions: they are accepted on its page, with an account, and the corpus is downloaded with a token of this account |
| `request`    | Its files are asked for to its authors: the corpus has no source, and is prepared from them with `prepare <corpus> --from <directory>`           |

**The token of an account.** The files of a corpus whose class says `CONDITIONS` are asked for with the token that the library `huggingface_hub` sends with its own requests: the one of the variable `HF_TOKEN`, or the one that was saved when the account was logged in, unless `HF_HUB_DISABLE_IMPLICIT_TOKEN` says to send none, or the library is set for another address than the Hub (`HF_ENDPOINT`). The token is given to `https://huggingface.co` alone: neither to the host that the Hub redirects to for a large file, nor to an address that has the name of the Hub somewhere. When the Hub refuses a file of such a corpus, the command says that its conditions are to accept on its page. The files of the other corpora are asked for without a token, as any address of the web, and a dataset that the library `datasets` loads itself (`Hub`) is asked for by this library, with its own rules.

## Other languages

The benchmark is in French: the subsets of its corpora are the French ones, and they are what `download` saves. The catalogue also has corpora in other languages, which are not corpora of the benchmark: [languages.md](./languages.md) lists them. Such a corpus is saved when it is named, `download PharmaCoNER`, in its own language.

Three corpora of the benchmark have other languages. E3C and MantraGSC have the same annotations in them, in other subsets of their dataset of the Hub, and MedExpQA has its questions in them, in other files of the repository of its authors:

| Corpus    | Languages                                             | Tasks                                                                                                         |
|:----------|:------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|
| E3C       | Basque `eu`, English `en`, Italian `it`, Spanish `es` | `e3c-ner_clinical`, `e3c-ner_temporal`                                                                        |
| MantraGSC | German `de`, English `en`, Spanish `es`, Dutch `nl`   | `mantragsc-ner_emea`, `mantragsc-ner_medline` (no English subset), `mantragsc-ner_patents` (German and English) |
| MedExpQA  | English `en`, Spanish `es`, Italian `it`              | `medexpqa-mcqa`                                                                                               |

```bash
python -m drbenchmark.corpus.cli download E3C --languages en it   # the English and Italian subsets of E3C
python -m drbenchmark.corpus.cli download E3C --languages fr en   # French is a language as the other ones: the subsets of the benchmark
python -m drbenchmark.corpus.cli download --languages es          # the Spanish subsets of every corpus that has some, and the Spanish corpora
```

`--languages` names languages by their ISO 639 codes. A corpus that is named has to have each of them, and without a corpus the ones that have none of them are left. The subsets are saved as the French ones are, in `corpora/e3c/English_clinical/`, with their language in their manifests: `list` shows the ones that are saved after the French subsets of their corpus, and ends with the languages that can be saved.

The class of a corpus says the subsets that it has in other languages, in the order of its own, with `None` for the one that a language does not have: `"en": ("en_emea", None, "en_patents")` for the English subsets of MantraGSC, which has no titles of Medline in English. The tasks in other languages follow from it, for a task whose line of the table of the tasks gives its subset, as the ones of E3C and of MantraGSC, and for the task of a corpus that has one subset. The YAML file of a task, which gives its subset too, is not read for this: a task whose corpus has several subsets and other languages is refused until its line of the table gives its subset.

A task reads such a subset under the name of the task of the table of the tasks, followed by the language: `e3c-ner_clinical@en`. So does the task of a corpus of another language that has several: its name alone is the task in the language of the corpus. It is trained and tested as any task, and a model that was trained in French is tested in another language with `--test e3c-ner_clinical@en`: see [train.md](./train.md). With the network, the first run of such a task saves its subset, as for any corpus.

For a dataset of the Hub that is not a corpus of the catalogue, `--languages` is the one language that it is in: `download Someone/Dataset --subset en --languages en`. `import --language` says the one of a corpus of your own.

## A corpus of your own

```bash
python -m drbenchmark.corpus.cli import --name mycorpus --train train.conll --validation dev.conll --test test.conll
python -m drbenchmark.corpus.cli import --name mycorpus --subset v2 --train train.csv --validation dev.csv --test test.csv --class-column label
# A corpus that has no validation set
python -m drbenchmark.corpus.cli import --name mycorpus --subset v3 --train train.csv --test test.csv --class-column label
# A corpus in Italian: its manifest says its language
python -m drbenchmark.corpus.cli import --name mycorpus --subset it --language it --train train.conll --validation dev.conll --test test.conll
```

**A corpus without a validation set** is a training set and a test set: `--validation` is not given, or the dataset of the Hub has no split `validation`. The model that a run keeps is chosen on the validation set of its corpus: without one, a run evaluates nothing while it trains, and keeps the model of its last epoch ([train.md](./train.md)). The number of epochs is then what decides when the training stops: the one of the YAML file of the task, or `--epochs`. A set that has another name, as the split `dev` of a dataset of the Hub, is not read as a validation set: what saves the corpus says so.

| Format                     | What a file has                                                                                                       |
|:---------------------------|:----------------------------------------------------------------------------------------------------------------------|
| `conll`                    | One word per line with its label at the end of the line, an empty line after each sentence: the columns `tokens` and `ner_tags` (`--tags-column` gives another name) |
| `csv`, `tsv`               | A first line that names the columns, then one example per line                                                         |
| `jsonl`                    | One JSON object per line, with the columns of an example                                                               |

The format is the one that the names of the files say, or the one of `--format`. The columns that are named get their types:

| Option              | What the column has                                                                                                   |
|:--------------------|:----------------------------------------------------------------------------------------------------------------------|
| `--class-column`    | One class for an example: its classes are the values that it has in the files, in alphabetical order                   |
| `--labels-column`   | Several labels, separated by `\|`. A column `<name>_one_hot` is added, with 0 or 1 for each label                       |
| `--score-column`    | A number                                                                                                               |
| `--words-column`    | The words of a sentence, separated by spaces                                                                           |

An example gets an identifier, `id`, when the files give none. The manifest has the SHA-256 of each file. The YAML file of a task then names the corpus: `dataset: "mycorpus"`. [adding_a_task.md](./adding_a_task.md) makes a task of such a corpus.

`export` writes the splits of a saved corpus in files of these formats, with the names of the classes:

```bash
python -m drbenchmark.corpus.cli export QUAERO medline --format conll --output exported/
```

## In Python

```python
from drbenchmark import load_corpus

corpus = load_corpus("QUAERO", "medline")
corpus["test"][0]
```

The modules are in [drbenchmark/corpus/](../drbenchmark/corpus/): `catalogue` (the corpora, one module for each of them, in the directory of its language), `base` (what a corpus is), `registry` (the corpora that the catalogue has, and the corpus of a dataset), `sources` (where a corpus comes from), `store` (the format, and what reads and saves a corpus), `formats` (the files) and `cli` (the command).
