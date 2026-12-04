# CLEF eHealth 2019 - Task 1

The corpus of the first task of CLEF eHealth 2019 has non-technical summaries of animal experiments that were carried out in Germany, in German, as the database AnimalTestInfo publishes them: a title, the goals of the experiment, what it does to the animals, and how the principles of replacement, reduction and refinement are applied. Experts gave each summary the codes of the ICD-10 that its experiment is about: chapters, as `II`, or groups of diseases, as `C00-C97`, of the German modification of 2016.

## Data

The corpus is distributed on the HuggingFace Hub, under the licence CC BY-NC-ND 4.0: [heliumind/clef_ehealth_2019](https://huggingface.co/datasets/heliumind/clef_ehealth_2019), in one CSV file for each split. **The splits are the ones of the task**:

|           | Train | Validation | Test |
|:----------|------:|-----------:|-----:|
| Summaries | 5,854 |        654 |  314 |

- **A summary has several codes**: 2.6 on average, among 233. The classes of the model are the codes that a summary of any split has, in alphabetical order: three of them are in no summary of the training set. The summaries that have no code are not in these files.
- **A model reads the title and the goals of a summary**, the column `text`. Its other parts are kept in their own columns, `harms`, `replacement`, `reduction` and `refinement`, and are not read.
- The codes are in the column `specialities`, the one that the tasks whose examples have several labels read, and in `specialities_one_hot`.

The corpus is saved in `corpora/clefehealth2019/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download CLEFeHealth2019`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The files are downloaded from the HuggingFace Hub, at one commit of the repository, and checked against their SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks clefehealth2019-cls --models "SCAI-BIO/bio-gottbert-base"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/de/clefehealth2019/scripts/run_cls.sh "SCAI-BIO/bio-gottbert-base"
```

## Multi-label Classification (CLS)

- **Launcher**: `run_cls.sh` (configuration: `yaml/cls.yaml`)
- **Metric**: weighted F1

The corpus is in German: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in German: `prompts/cls.yaml`.

## Citing the dataset

```bibtex
@Misc{openagrar_mods_00046540,
  author={Neves, Mariana and Butzke, Daniel and D{\"o}rendahl, Antje and Leich, Nora and Grune, Barbara and Sch{\"o}nfelder, Gilbert},
  title={Non-technical Summaries (NTS) of Animal Experiments Indexed with ICD-10 Codes (Version 1.0)},
  year={2019},
  publisher={Open Agrar Repository},
  doi={10.17590/20190118-134645-0},
  url={https://doi.org/10.17590/20190118-134645-0}
}

@Misc{openagrar_mods_00049062,
  author={Neves, Mariana and Butzke, Daniel and D{\"o}rendahl, Antje and Leich, Nora and Grune, Barbara and Sch{\"o}nfelder, Gilbert},
  title={Test set of Non-technical Summaries (NTS) of Animal Experiments Indexed with ICD-10 Codes (Version 1.0)},
  year={2019},
  publisher={Open Agrar Repository},
  doi={10.17590/20190506-101759},
  url={https://doi.org/10.17590/20190506-101759}
}
```
