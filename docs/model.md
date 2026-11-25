# Models

Two kinds of models: the ones that are fine-tuned, which `models.yaml` lists, and the ones that the runs kept. `python -m drbenchmark.model.cli` manages both.

## The models to evaluate

```yaml
# models.yaml: in the part of its architecture, a short name, then the name of the model on the HuggingFace Hub, or the path of its directory
encoders:
  CamemBERT: almanach/camembert-base
  DrBERT-FS: Dr-BERT/DrBERT-7GB
  Mine: /path/to/my_model
decoders:
  Mistral-7B: mistralai/Mistral-7B-Instruct-v0.3
```

- Without `--models`, the command that trains evaluates the models of this file.
- **The architecture of a model** is the one of its part of the file: `encoders:` for BERT and the models that were built after it, `decoders:` for the models that generate a text. A file without parts, as the ones that were written before, lists encoders, and a model that the file does not have is an encoder, unless the run says that it is a decoder (`--architecture decoder`). A short name stands for one model, and a model has one architecture. The architecture says what a run can do with the model, its methods: see [train.md](./train.md), and [decoders.md](./decoders.md) for the models that generate a text. The file of the repository lists no decoder yet.
- **The short name** of a model is its name in the tables and the figures. It also names the model on a command line, whatever its case: `--models drbert-fs`.
- **The name of a model of the file is the one of the file**, whatever the case that is typed. The HuggingFace Hub answers for `dr-bert/drbert-7gb` as for `Dr-BERT/DrBERT-7GB`: typed in lower case, the model is the one of the file, with its copy and its runs, and not a second model. Runs that took the name that was typed, before a name was read so, are read as the runs of the model of the file; the command that trains does not take them for runs that are already computed, since the name of a run is made of the name of its model. For a model that the file does not have, `download` says how the Hub writes a name that is typed in another case: its copy and its runs keep the name that is typed.
- **A model is given** by its short name, by its name on the Hub, or by the path of its directory: from the current directory, or from the root of the repository. [drbenchmark/model/store.py](../drbenchmark/model/store.py) is the one place that says what a model is and where it is read (`resolve`): the runs, the command that predicts and the tools call it.
- **A run names its model**, in its results and in its name: the name on the Hub, or the path of a directory, which is written from the root of the repository when it is in it. Neither the short name nor where the model is read are part of it: renaming a model in the file renames no run.

### The models of the file

`models.yaml` has the eight models of the paper, in its order, then sixteen models that were added since:

| Short name                                                  | Model on the HuggingFace Hub                                  | Architecture | Language     |
|:------------------------------------------------------------|:--------------------------------------------------------------|:-------------|:-------------|
| DoctoBERT                                                   | `doctolib-lab/doctobert-fr-base`                              | RoBERTa      | French       |
| DoctoModernBERT-base, DoctoModernBERT-large                 | `doctolib-lab/doctomodernbert-fr-base`, `-large`              | ModernBERT   | French       |
| ModernCamemBERT-BIO-base, ModernCamemBERT-BIO-large         | `almanach/ModernCamemBERT-bio-base`, `-large`                 | ModernBERT   | French       |
| ModernCamemBERT-BIO-v2-base, ModernCamemBERT-BIO-v2-large   | `almanach/ModernCamemBERT-bio-v2-base`, `-large`              | ModernBERT   | French       |
| ModernCamemBERT                                             | `almanach/moderncamembert-base`                               | ModernBERT   | French       |
| CamemBERTv2                                                 | `almanach/camembertv2-base`                                   | RoBERTa      | French       |
| ModernBERT-BIO                                              | `almanach/ModernBERT-bio-base`                                | ModernBERT   | English      |
| TransBERT-BIO                                               | `jknafou/TransBERT-bio-fr`                                    | RoBERTa      | French       |
| AliBERT                                                     | `quinten-datalab/AliBERT-7GB`                                 | RoBERTa      | French       |
| EuroBERT-210m, EuroBERT-610m                                | `EuroBERT/EuroBERT-210m`, `EuroBERT/EuroBERT-610m`            | EuroBERT     | 15 languages |
| ModernBERT                                                  | `answerdotai/ModernBERT-base`                                 | ModernBERT   | English      |
| BioClinical-ModernBERT                                      | `thomas-sounack/BioClinical-ModernBERT-base`                  | ModernBERT   | English      |

- **They need recent libraries.** The versions that the tests are run with, the ones of `constraints.txt`, load all of them. With the lowest versions that `requirements.txt` allows, transformers 4.40 and tokenizers 0.19, only CamemBERTv2, TransBERT-BIO and AliBERT are loaded: `transformers` knows ModernBERT since 4.48, and the tokenizers of DoctoBERT and of EuroBERT are written as a later `tokenizers` writes them. A run says so, see below.
- **EuroBERT has the code of its own classes** before transformers 5: `config.yaml` names its two models in `trust_remote_code`, see below.
- **Five of them have a byte-level tokenizer**, ModernBERT, ModernBERT-BIO, BioClinical-ModernBERT and the two EuroBERT: [task.md](./task.md) says how the words of a sentence are given to such a tokenizer.
- Their copies are 15 GB in all, from 0.45 GB for TransBERT-BIO or CamemBERTv2 to 3 GB for EuroBERT-610m.

## Copies, for a machine without network access

```bash
python -m drbenchmark.model.cli download                  # the models of models.yaml
python -m drbenchmark.model.cli download DrBERT-FS almanach/camembert-base
python -m drbenchmark.model.cli download DrBERT-FS --revision <commit>
python -m drbenchmark.model.cli list                      # the models of the file, and the copies that are saved
python -m drbenchmark.model.cli info DrBERT-FS
python -m drbenchmark.model.cli verify                    # are the copies still what was saved?
python -m drbenchmark.model.cli remove DrBERT-FS --yes
```

The copy of a model is in `models/pretrained/<organisation>/<model>/`, under its name: `models/pretrained/Dr-BERT/DrBERT-7GB/`. **It is the files that the HuggingFace Hub has for the model at one commit, as they are**: the weights with every head of the model, and the files of the tokenizer. Nothing is loaded and saved again: a run that reads the copy starts from what a run that reads the Hub starts from, and a tool that fills masks has the head that the Hub has for the model.

Its manifest, `model.json`, says which model it is, the commit of its repository that was saved, when, and its files with their sizes and their digests:

```json
{
    "format": 1,
    "name": "Dr-BERT/DrBERT-7GB",
    "revision": "<commit of the repository>",
    "saved": "2026-11-21",
    "files": {
        "config.json": {"size": 641, "sha256": "..."},
        "pytorch_model.bin": {"size": 442693931, "sha256": "..."}
    },
    "not_copied": ["optimizer.pt", "scheduler.pt"]
}
```

- **What is not copied** is what no load of PyTorch reads: the weights of other libraries (`tf_model.h5`, `flax_model.msgpack`, ONNX and other exports), what a training left next to the model (its states and its checkpoints, `optimizer.pt` and the other `.pt` and `.pth` files, and the logs), code that a directory would run without asking (`custom_generate/`), the files and the directories whose names begin with a dot, as the files of Git itself (`.gitattributes`, `.gitignore`), and the pickle `pytorch_model.bin` when the model has `model.safetensors`, which is then the file that is read. The manifest lists them (`not_copied`). Every other file is copied: which files a tokenizer reads depends on its class. No file of a copy has a name that begins with a dot: a copy that is carried with `cp -r <copy>/* <there>/` is whole.
- **The files are checked.** `download` asks the Hub for the sizes and the digests of the files of the commit, and compares each file with them: a file that a transfer cut or damaged is downloaded again, and nothing is saved when it stays wrong. The copy takes its place whole, at once: a download that fails leaves the copy that was there.
- **The files are downloaded in the cache of the Hub first** (`~/.cache/huggingface/hub`, or where `HF_HOME` or `HF_HUB_CACHE` say), then copied: a model is twice on the disk of the machine that downloads it. The files that the cache has when a download is interrupted are not downloaded again by the next one. The copy does not need the cache: it is carried as it is to the machine that has no network.
- **A recent model** needs recent libraries: `transformers` knows an architecture from the version that added it, ModernBERT since 4.48, and an older `tokenizers` does not read the file of a tokenizer that a later one wrote. A run or a tool then stops and says so, with the command that installs the last versions that the benchmark allows, in place of an error of the library that says neither.
- **A model that has the code of its own classes** is only loaded when `config.yaml` names it in `trust_remote_code`. EuroBERT is such a model before transformers 5: its repository has `modeling_eurobert.py`, and loading the model executes this code. For a model that is not named, a run, the command that predicts and the tool that fills masks stop, with the files to read and the lines to add to `config.yaml`: the library is never left to ask whether to execute the code, which would stop a run until somebody answers. The code that is executed is the one of the copy of the model, which `download` saved at one commit. A run compares each file of code of the copy with the digest of the manifest, and stops when one changed or was added; it never executes code that the library would download when the model is loaded. The model that a run keeps has this code next to it: predicting with it needs the model to be named too.
- A copy is read whenever it is there, with or without the network. With `offline: True`, the default value, a model of the Hub has to have its copy: a run says which command saves it when it does not.
- A model that is saved is not downloaded again without `--force`, whatever `--revision` asks for: `info` prints the revision of a copy. `--force` saves the last commit of the main branch, or the revision that `--revision` gives.
- **A copy that lost a file**, or where a file was cut, is `damaged`: a run stops, with the command that saves it again, `download <model>`. It is then saved as the commit that its manifest says, not as the last one: the runs of the model read the same files before and after. The last commit is saved when the manifest names no commit, as when it was cut, since nothing says which commit the copy was, and with `--force`, which the command gives when the Hub does not have this commit any more. A run only looks at the sizes of the files.
- `verify` reads every file of the copies and compares it with the manifest: after a copy was carried to another machine, for instance. It ends with the status 1 when a copy is not as it was saved, and gives the command that saves this copy again as the commit that it was: `download <model> --force --revision <commit>` when its files changed without their sizes, since a plain `download` takes such a copy for one that is whole. A copy without a list of its files cannot be compared: it says so, and does not count it as a copy that changed.
- **A model that is put by hand** in `models/pretrained/<organisation>/<model>/`, without `download`, is read as the copy of this model. It has no manifest: `list` shows it as `by hand`, nothing says which revision it is, and `download <model> --force` replaces it by the files of the Hub. A directory that has neither `config.json` nor a manifest is not a copy: `download` does not replace what it has without `--force`.
- The copy that is given by its path is the model whose copy it is: its runs are the ones of this model. `download` only writes the copy of a model in its place, `models/pretrained/<organisation>/<model>/`: it does not save again a copy that is in another directory.
- A copy may be a link to a directory of another disk: `download` saves the copy where the link leads, and `remove` does not follow the link.
- `remove` only removes copies: a directory that is given by its path is somebody's model. Nothing is removed without `--yes`.
- **Weights that are a pickle.** Five of the models of `models.yaml` have no `model.safetensors` on the Hub, only `pytorch_model.bin` (FlauBERT, PubMedBERT, DrBERT-FS, DrBERT-CP and AliBERT): their copies have this file, which is what a run reads with the network too. Recent versions of `transformers` only load a pickle with `torch>=2.6`.

### Copies that an earlier version saved

`list` shows them as `earlier version`, and a run or a tool that reads one says so. Their manifest does not list their files: nothing says that they are the files of the Hub.

Since February 2025, `download_models_locally.py`, then the first `download`, saved what `AutoModel` loads, not the files of the Hub. Such a copy:

- **has no head that predicts masked words.** `probe-biases-with-mask-filling` predicted from such a copy with a head that was drawn at random: its words meant nothing, and changed from one time to the next. For FlauBERT only the bias of the head was lost: its words did not change from one time to the next, but their scores were not the ones of the model. The tool now leaves such a copy out, and says so; what it wrote while such copies were read (`reports/bias.json`, `reports/bias.tex`) is to be computed again.
- **has a pooler that was drawn at random** when the model on the Hub has none. It changes what a run starts from for one model of `models.yaml`, DrBERT-CP (`Dr-BERT/DrBERT-4GB-CP-PubMedBERT`), on the tasks that classify or score texts (`cls`, `mcqa` and `regr`): a BERT model reads its pooler for these tasks. These runs are fine-tunings as valid as the other ones, but not the ones that the same seed gives from the Hub, and all the seeds of one copy share one pooler. The tasks that label words (`pos`, `ner`), and the other models, start from the same weights from such a copy as from the Hub.
- **has the files of its tokenizer written again** by the version of `transformers` that saved it. A copy of FlauBERT that `transformers` 4.40 saved does not put its texts in lower case any more: its `tokenizer_config.json` has no `"do_lowercase": true`, and every run that read it read other tokens. A copy that a recent version saved may not be read by an older one.

A run that read a copy names it in its results: `hyperparameters.model_name` starts with `models/pretrained/`, or with `../../../models/` for the earlier scripts.

```bash
python -m drbenchmark.model.cli download --force          # saves the models of models.yaml again, as the Hub has them
python -m drbenchmark.model.cli download <model> --force  # the copy of a model that is not in models.yaml
```

A copy is not replaced without `--force`: for the model and the tasks above, the runs before and after are not the same experiment.

**The runs that read the earlier copy are kept.** The command that trains does not compute again a run whose results are in `runs/<task>/`, and the name of a run does not depend on the copy that it read: these runs stay, and `collect-and-average-scores` averages them with the runs of the new copy, unless it finds a difference between their results: another revision of the model (`model_revision`), for instance. To compute them from the new copy, move their results out of `runs/<task>/` before any run reads the new copy: until then, they are the runs of the model whose `hyperparameters.model_name` starts with `models/pretrained/`, or with `../../../models/` for the runs of the earlier scripts. Afterwards the runs of the new copy start with `models/pretrained/` too, and only `sources.model.revision` may tell them from the runs of the toolkit that read the earlier copy: when this copy had no revision (`null`, as a copy that `migrate-layout` moved) or another commit.

## The models that the runs kept

Each run that fine-tunes an encoder keeps its best model in `models/fine_tuned/<task>/<run>/`: about 440 MB for a model of the size of BERT base, with the names of its classes, a description (`drbenchmark.json`) and a model card (`README.md`). The run of a decoder that trains small matrices (`lora`, `qlora`, `dora`) keeps them there too, without the weights of its model, and one that trains all its weights keeps them when it is given `--keep_model true`: see [decoders.md](./decoders.md). They are listed with the other ones, as `model [lora]`; the command that predicts does not take them, and `remove --fine-tuned` leaves them unless it is given `--all`.

```bash
python -m drbenchmark.model.cli list --fine-tuned
python -m drbenchmark.model.cli remove --fine-tuned               # lists the models that the command that predicts does not take
python -m drbenchmark.model.cli remove --fine-tuned --yes         # removes them
python -m drbenchmark.model.cli remove --fine-tuned --task cas-cls --all --yes
```

For a task and a model, the command that predicts takes the model of the run with the best score on the validation set, among the runs on the whole training set. A run that was given a number of examples (`--max_train_samples`, `--max_val_samples`, `--max_test_samples`) is a try: its model is not taken either, and `list --fine-tuned` shows these numbers. The card of its model says that it is one, and `publish --model-dir`, which is the only way to publish it, says so too. `remove --fine-tuned` removes the other ones, and `--all` every one. The results of the runs stay: their scores and their predictions. `--keep_model false` does not keep the model of a run at all.

```bash
python -m drbenchmark.model.cli publish --task cas-pos --model DrBERT-FS --repository <organisation>/<name>
python -m drbenchmark.model.cli publish --task cas-pos --model DrBERT-FS --repository <organisation>/<name> --private --yes
```

`publish` sends the directory of the model of a run to the HuggingFace Hub, in a repository that is created when it is not there. Without `--yes` it shows what it would send. It needs a token of the Hub (`huggingface-cli login`). `--model-dir` gives a directory instead of a run.

## What a run was computed from

The results of a run say which model and which corpus they are of (`sources`): the commit of the model on the Hub, when it is known, and the source, the revision and the fingerprint of the corpus. `collect-and-average-scores` does not average runs that did not read the same examples or the same revision of a model: see [tools.md](./tools.md).
