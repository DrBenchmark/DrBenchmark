# Tasks

A task of the benchmark is a Python script and a YAML file in the recipe of its corpus, with a line in the table of the tasks. The recipes are in `recipes/fr/`, the directory of the language of the benchmark, which is in French.

| What                                                   | Where                                                                                          |
|:-------------------------------------------------------|:-----------------------------------------------------------------------------------------------|
| The table of the tasks                                 | `TASKS`, in [drbenchmark/task/registry.py](../drbenchmark/task/registry.py)                    |
| The script of a task                                   | `recipes/fr/<recipe>/scripts/<task>.py`: `pos.py`, `cls.py`, `ner.py`, `regr.py`, `mcqa.py`    |
| Its hyper-parameters, its name and its dataset         | `recipes/fr/<recipe>/yaml/<task>.yaml`                                                         |
| Its launcher, a shortcut for a shell                   | `recipes/fr/<recipe>/scripts/run_<task>.sh`                                                    |
| The description of the corpus and of its tasks         | `recipes/fr/<recipe>/README.md`, and the table of [recipes/README.md](../recipes/README.md)    |

- **A task is named `<recipe>-<task>`**: `cas-pos`, `quaero-ner_medline`. The name says its kind: `pos` and `ner` label words, `cls` gives a class or several labels, `regr` a similarity score, `mcqa` the answers of a question.
- **A script only states what is specific to its task**, in a line `TASK = ...`: the dataset, the columns, the text that the model reads. The code that trains and evaluates is in the package, with one module for each kind of task.
- **A task says what does not depend on the model**: its dataset, what an example gives to read, what should be predicted for it, and the scores of predictions. What a model does for a task depends on its architecture: for an encoder, BERT and the models that were built after it, it is in [drbenchmark/model/encoders/](../drbenchmark/model/encoders/), with one module for each kind of task too. For a decoder, a model that generates a text, it is in [drbenchmark/model/decoders/](../drbenchmark/model/decoders/), and the task has prompts in its recipe: see [decoders.md](./decoders.md).
- **The same script trains and predicts**: the command that predicts loads it, and builds what the model reads with the same function.

| Kind of task                         | Module of [drbenchmark/task/](../drbenchmark/task/)   | What an encoder does for it, in [drbenchmark/model/encoders/](../drbenchmark/model/encoders/) | What a decoder answers, in [drbenchmark/model/decoders/](../drbenchmark/model/decoders/) |
|:-------------------------------------|:------------------------------------------------------|:-------------------------------------------------|:-------------------------------------------------|
| A label for each word (POS, NER)     | `token_classification`                                | `token_classification`                           | `token_classification`: each word with its label |
| One class for a text                 | `sequence_classification`                             | `sequence_classification`                        | `sequence_classification`: the name of the class |
| Several labels for a text            | `multi_label_classification`                          | `multi_label_classification`                     | `multi_label_classification`: the names of the classes |
| A similarity score for two sentences | `regression`                                          | `regression`                                     | `regression`: a score                            |
| The right answers of a question      | `multiple_choice`                                     | `sequence_classification`: a class is a set of answers | `multiple_choice`: the letters of the answers |

**The words of a sentence are split as in the sentence.** A task that labels words gives the words of a sentence to the tokenizer, which says the word of each sub-token. Most tokenizers split a word that is given alone as they split it in a text. A byte-level one, as the ones of ModernBERT and of EuroBERT, writes the space that is before a word in the first sub-token of this word, `Ġpatient`, and splits `patient` alone otherwise: each word but the first one is given with its space, and the sub-tokens are the ones of the sentence that the words make. The tokenizer of FlauBERT does not say the word of a sub-token: it is given the words one by one.

**The label of a word is the one of its first sub-token.** A word gives its label to its first sub-token, which is the one that learns it. With FlauBERT, each sub-token of a word learns the label of the word in the training set. In both cases a run scores one label per word, the one that the model gives to its first sub-token, on its validation and test sets, and the command that predicts shows the same one; a word that the model did not read, after the place where a sentence is cut, has the label `O`. The runs of FlauBERT scored one label per sub-token until they did: see [train.md](./train.md).

**Several texts are given as one.** The tasks that give a model several texts, the two sentences of CLISTER and of DEFT-2020 and a question with its answers or its candidates (FrenchMedMCQA, MediQAl, MedExpQA, FrBMedQA), write them in one text with the special tokens of the tokenizer: the one that begins a text, the one between two texts and the one that ends a text, `<s> ... </s> ... </s>` for CamemBERT. A tokenizer that has neither `[CLS]` nor `[SEP]`, as the one of EuroBERT, gives the tokens that begin and end its texts in their place. A tokenizer that has no token to end a text has the word `None` at the end of these texts, as in the runs of the paper. The tokenizers of FlauBERT, PubMedBERT and DrBERT-CP are such tokenizers, and, among the models that were added since, the ones of ModernBERT, ModernBERT-BIO and BioClinical-ModernBERT.

`base` has what a task is for the package (`Task`): what a model should predict for an annotated example (`reference`) and its scores (`metrics`), then what an encoder does for it, which are the functions of the module that the task names (`Task.encoder`) unless the task has its own: how an example is given to the model (`encode`), how its output is read (`decode`), and its fine-tuning (`train`). A task also names what a decoder does for it (`Task.decoder`), when a decoder answers it: the module that reads an answer.

[adding_a_task.md](./adding_a_task.md) adds a task in seven steps, from a template recipe. The scores of each kind of task are in [metrics.md](./metrics.md).
