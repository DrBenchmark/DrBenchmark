# MantraGSC

We selected text units from different parallel corpora (Medline abstract titles, drug labels, biomedical patent claims) in English, French, German, Spanish, and Dutch. Three annotators per language independently annotated the biomedical concepts, based on a subset of the Unified Medical Language System and covering a wide range of semantic groups.

The benchmark uses the French part of the corpus. The other languages are tasks of their own, named with their language: [see below](#other-languages).

## Data

The corpus is hosted on the HuggingFace Hub: [DrBenchmark/MANTRAGSC](https://huggingface.co/datasets/DrBenchmark/MANTRAGSC). The recipe uses the three French subsets, one per source. Each subset is randomly split into 70% for training, 10% for validation and 20% for test:

| Subset       | Source                    | Train | Validation | Test |
|:-------------|:--------------------------|------:|-----------:|-----:|
| `fr_emea`    | Drug labels (EMEA)        |    70 |         10 |   20 |
| `fr_medline` | Medline abstract titles   |    70 |         10 |   20 |
| `fr_patents` | Biomedical patent claims  |    35 |          5 |   10 |

The subsets are saved in `corpora/mantragsc/<subset>/`, at the root of the repository, where the runs read them: by `python -m drbenchmark.corpus.cli download MANTRAGSC`, or by the first run that reads them when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: they have to be saved first.

## Run Training

The launcher can be run from any directory: it finds its files from its own location. Its second argument is the subset.

```bash
cd recipes/fr/mantragsc/
bash run_ner.sh "Dr-BERT/DrBERT-7GB" "fr_emea"
bash run_ner.sh "Dr-BERT/DrBERT-7GB" "fr_medline"
bash run_ner.sh "Dr-BERT/DrBERT-7GB" "fr_patents"
```

Or, from the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks mantragsc-ner_emea mantragsc-ner_medline mantragsc-ner_patents --models "Dr-BERT/DrBERT-7GB"
```

## Other languages

The dataset of the Hub has subsets in German, English, Spanish and Dutch. Each of them is a task, named with the code of its language after the name of the French task: it has the script and the YAML file of this recipe, and its runs, its models and its scores are its own.

| Source                   | Tasks                                                                                            | Subsets                                            |
|:-------------------------|:-------------------------------------------------------------------------------------------------|:---------------------------------------------------|
| Drug labels (EMEA)       | `mantragsc-ner_emea@de`, `mantragsc-ner_emea@en`, `mantragsc-ner_emea@es`, `mantragsc-ner_emea@nl` | `de_emea`, `en_emea`, `es_emea`, `nl_emea`         |
| Medline abstract titles  | `mantragsc-ner_medline@de`, `mantragsc-ner_medline@es`, `mantragsc-ner_medline@nl`               | `de_medline`, `es_medline`, `nl_medline`           |
| Biomedical patent claims | `mantragsc-ner_patents@de`, `mantragsc-ner_patents@en`                                           | `de_patents`, `en_patents`                         |

The card of the dataset gives them the sizes of the French subsets: 70, 10 and 20 examples, and 35, 5 and 10 for the patents. It has no English subset of Medline, and neither a Spanish nor a Dutch one of the patents. These subsets are not saved with the French ones: `python -m drbenchmark.corpus.cli download MANTRAGSC --languages de en` saves the German and the English ones.

**The entities are not the same ones in every language**, as the card of the dataset lists them. The subsets of EMEA have the same classes in the five languages. The ones of Medline do not: `I-DEVI` is a class of the French subset alone, and `I-PHEN` and `I-OBJC` are classes of some of the other ones (`I-PHEN` in Spanish and in Dutch, `I-OBJC` in German and in Dutch). The German subset of the patents has neither `I-ANAT` nor `I-DEVI`, which the French and the English ones have. A model that is trained in one language and tested in another one, `--test`, is scored on the classes by their names: a class that it does not have is never predicted and counts as an error, and the evaluation says which classes are not shared ([docs/train.md](../../../docs/train.md)).

```bash
# A model that is trained in French, and tested in French and in German
python -m drbenchmark.train.cli --tasks mantragsc-ner_medline --models "Dr-BERT/DrBERT-7GB" --test mantragsc-ner_medline@de
```

A decoder is asked the prompts of this recipe, `prompts/ner.yaml`, which are written in French and say that the texts are French: a prompt for another language is added to this file under another name, and chosen with `--prompt`.

## Named-Entity Recognition

The entities are annotated in the IOB2 format with UMLS Semantic Groups.

**Entities** : `O`, and `B-` / `I-` for `ANAT`, `CHEM`, `DEVI`, `DISO`, `LIVB`, `OBJC`, `PHEN`, `PHYS` and `PROC`. The subset `fr_medline` also contains `GEOG`.

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: SeqEval F1
- **Reference results** for `Dr-BERT/DrBERT-7GB` (average of 4 runs, reported in Table 6 of the [DrBenchmark paper](https://hal.science/hal-04470938)):

| Subset       | SeqEval F1 |
|:-------------|-----------:|
| `fr_emea`    |      66.23 |
| `fr_medline` |      42.38 |
| `fr_patents` |      57.34 |

## Citing the dataset

```bibtex
@article{10.1093/jamia/ocv037,
	author = {Kors, Jan A and Clematide, Simon and Akhondi,
	Saber A and van Mulligen, Erik M and Rebholz-Schuhmann, Dietrich},
	title = "{A multilingual gold-standard corpus for biomedical concept recognition: the Mantra GSC}",
	journal = {Journal of the American Medical Informatics Association},
	volume = {22},
	number = {5},
	pages = {948-956},
	year = {2015},
	month = {05},
	abstract = "{Objective To create a multilingual gold-standard corpus for biomedical concept recognition.Materials
	and methods We selected text units from different parallel corpora (Medline abstract titles, drug labels,
	biomedical patent claims) in English, French, German, Spanish, and Dutch. Three annotators per language
	independently annotated the biomedical concepts, based on a subset of the Unified Medical Language System and
	covering a wide range of semantic groups. To reduce the annotation workload, automatically generated
	preannotations were provided. Individual annotations were automatically harmonized and then adjudicated, and
	cross-language consistency checks were carried out to arrive at the final annotations.Results The number of final
	annotations was 5530. Inter-annotator agreement scores indicate good agreement (median F-score 0.79), and are
	similar to those between individual annotators and the gold standard. The automatically generated harmonized
	annotation set for each language performed equally well as the best annotator for that language.Discussion The use
	of automatic preannotations, harmonized annotations, and parallel corpora helped to keep the manual annotation
	efforts manageable. The inter-annotator agreement scores provide a reference standard for gauging the performance
	of automatic annotation techniques.Conclusion To our knowledge, this is the first gold-standard corpus for
	biomedical concept recognition in languages other than English. Other distinguishing features are the wide variety
	of semantic groups that are being covered, and the diversity of text genres that were annotated.}",
	issn = {1067-5027},
	doi = {10.1093/jamia/ocv037},
	url = {https://doi.org/10.1093/jamia/ocv037},
	eprint = {https://academic.oup.com/jamia/article-pdf/22/5/948/34146393/ocv037.pdf},
}
```
