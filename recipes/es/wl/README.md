# Chilean Waiting List

The Chilean Waiting List corpus (WL) has medical and dental referrals for a consultation with a specialist, from the waiting list of the public hospitals of Chile, in Spanish: short texts that say what a patient is suspected of, and why. They are annotated by hand with clinical entities.

## Data

The corpus is distributed by its authors on the HuggingFace Hub: [plncmm/wl](https://huggingface.co/datasets/plncmm/wl), in CoNLL files. **Its licence is CC BY-NC-SA 4.0**, as the record of the corpus on Zenodo says ([7555181](https://zenodo.org/records/7555181)): the loading script of this repository, which has no card, says CC BY 4.0, and the stricter one is given here. The task is the recognition of the eleven entities of these files, of which the record counts ten:

| Entity                      | What it is                | Entities |
|:----------------------------|:--------------------------|---------:|
| `Disease`                   | A disease                 |    9,617 |
| `Medication`                | A drug                    |      700 |
| `Abbreviation`              | An abbreviation           |    7,784 |
| `Body_Part`                 | A part of the body        |    1,428 |
| `Family_Member`             | A relative of the patient |      289 |
| `Sign_or_Symptom`           | A sign or a symptom       |    6,257 |
| `Laboratory_or_Test_Result` | The result of a test      |    1,672 |
| `Clinical_Finding`          | A clinical finding        |    2,020 |
| `Diagnostic_Procedure`      | A diagnostic procedure    |      645 |
| `Laboratory_Procedure`      | A laboratory procedure    |      348 |
| `Therapeutic_Procedure`     | A therapeutic procedure   |    1,772 |

- **The entities of the corpus are nested, and these files have one label for each word**, in the IOB2 format: the task reads them as they are.
- **An example is a sentence of a referral**, with its words as the files have them. The files do not say which sentences are the ones of a referral, and their splits are not made of whole referrals: a referral may have sentences in two of them.

**The splits are the ones of the corpus.**

|           | Train | Validation | Test |
|:----------|------:|-----------:|-----:|
| Sentences | 7,987 |        887 |  987 |

The corpus is saved in `corpora/wl/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download WL`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The files are downloaded from the HuggingFace Hub, at one commit of the repository, and checked against their SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks wl-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/wl/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@inproceedings{baez-etal-2020-chilean,
  title={The {C}hilean Waiting List Corpus: a new resource for clinical Named Entity Recognition in {S}panish},
  author={B{\'a}ez, Pablo and Villena, Fabi{\'a}n and Rojas, Mat{\'i}as and Dur{\'a}n, Manuel and Dunstan, Jocelyn},
  booktitle={Proceedings of the 3rd Clinical Natural Language Processing Workshop},
  year={2020},
  address={Online},
  publisher={Association for Computational Linguistics},
  url={https://aclanthology.org/2020.clinicalnlp-1.32/},
  doi={10.18653/v1/2020.clinicalnlp-1.32},
  pages={291--300}
}
```
