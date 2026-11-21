# Models

Two kinds of models: the ones that are fine-tuned, which `models.yaml` lists, and the ones that the runs kept. `python -m drbenchmark.model.cli` manages both.

## The models to evaluate

```yaml
# models.yaml: a short name, then the name of the model on the HuggingFace Hub, or the path of its directory
CamemBERT: almanach/camembert-base
DrBERT-FS: Dr-BERT/DrBERT-7GB
Mine: /path/to/my_model
```

- Without `--models`, the command that trains evaluates the models of this file.
- **The short name** of a model is its name in the tables and the figures. It also names the model on a command line, whatever its case: `--models drbert-fs`.
- **A model is given** by its short name, by its name on the Hub, or by the path of its directory: from the current directory, or from the root of the repository. [drbenchmark/model/store.py](../drbenchmark/model/store.py) is the one place that says what a model is and where it is read (`resolve`): the runs, the command that predicts and the tools call it.
- **A run names its model**, in its results and in its name: the name on the Hub, or the path of a directory, which is written from the root of the repository when it is in it. Neither the short name nor where the model is read are part of it: renaming a model in the file renames no run.

## Copies, for a machine without network access

```bash
python -m drbenchmark.model.cli download                  # the models of models.yaml
python -m drbenchmark.model.cli download DrBERT-FS almanach/camembert-base
python -m drbenchmark.model.cli download DrBERT-FS --revision <commit>
python -m drbenchmark.model.cli list                      # the models of the file, and the copies that are saved
python -m drbenchmark.model.cli info DrBERT-FS
python -m drbenchmark.model.cli remove DrBERT-FS --yes
```

The copy of a model is in `models/pretrained/<organisation>/<model>/`, under its name: `models/pretrained/Dr-BERT/DrBERT-7GB/`. Its manifest, `model.json`, says which model it is, the commit of its repository that was saved, and when:

```json
{"name": "Dr-BERT/DrBERT-7GB", "revision": "<commit of the repository>", "saved": "2026-11-20"}
```

- A copy is read whenever it is there, with or without the network. With `offline: True`, the default value, a model of the Hub has to have its copy: a run says which command saves it when it does not.
- A model that is saved is not downloaded again without `--force`.
- The copy that is given by its path is the model whose copy it is: its runs are the ones of this model.
- `remove` only removes copies: a directory that is given by its path is somebody's model. Nothing is removed without `--yes`.

## The models that the runs kept

Each run keeps its best model in `models/fine_tuned/<task>/<run>/`: about 440 MB for a model of the size of BERT base, with the names of its classes, a description (`drbenchmark.json`) and a model card (`README.md`).

```bash
python -m drbenchmark.model.cli list --fine-tuned
python -m drbenchmark.model.cli remove --fine-tuned               # lists the models that the command that predicts does not take
python -m drbenchmark.model.cli remove --fine-tuned --yes         # removes them
python -m drbenchmark.model.cli remove --fine-tuned --task cas-cls --all --yes
```

For a task and a model, the command that predicts takes the model of the run with the best score on the validation set, among the runs on the whole training set. `remove --fine-tuned` removes the other ones, and `--all` every one. The results of the runs stay: their scores and their predictions. `--keep_model false` does not keep the model of a run at all.

```bash
python -m drbenchmark.model.cli publish --task cas-pos --model DrBERT-FS --repository <organisation>/<name>
python -m drbenchmark.model.cli publish --task cas-pos --model DrBERT-FS --repository <organisation>/<name> --private --yes
```

`publish` sends the directory of the model of a run to the HuggingFace Hub, in a repository that is created when it is not there. Without `--yes` it shows what it would send. It needs a token of the Hub (`huggingface-cli login`). `--model-dir` gives a directory instead of a run.

## What a run was computed from

The results of a run say which model and which corpus they are of (`sources`): the commit of the model on the Hub, when it is known, and the source, the revision and the fingerprint of the corpus. `collect-and-average-scores` does not average runs that did not read the same examples or the same revision of a model: see [tools.md](./tools.md).
