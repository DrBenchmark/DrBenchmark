# Decoders

A decoder is a model that generates a text, as the large language models: Mistral, Llama, Qwen. The benchmark evaluates it on the same tasks as an encoder, with the same test sets and the same scores. Nothing is added to the model for a task: a run asks it something for each example, and reads the prediction in what it answers.

```bash
# A model that models.yaml does not have: the run says that it is a decoder
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa cas-cls --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder
# A prompt of the task, by its name in the file of its prompts
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --prompt default
# Five examples of the training set before each question, drawn with each of four seeds
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --shots 5 --nb-run 4
# The models of models.yaml: the encoders on every task, and the decoders of its part `decoders:` on the tasks that have prompts
python -m drbenchmark.train.cli --tasks all
```

## What a run does with a decoder

| Input of a run        | Option           | What it is                                                                                           |
|:----------------------|:-----------------|:-----------------------------------------------------------------------------------------------------|
| The model             | `--models`       | A short name of `models.yaml`, a name of the HuggingFace Hub, or the path of a directory             |
| Its architecture      | `--architecture` | `encoder` or `decoder`: the one of the part of `models.yaml` that has the model                       |
| The method            | `--method`       | What the run does with the model: `full_finetuning` for an encoder; `zero_shot`, `one_shot` or `few_shot` for a decoder |
| The examples          | `--shots`        | For a decoder, the number of examples of the training set that it is shown before each example of the test set |
| The prompt            | `--prompt`       | For a decoder, what the model is asked: a prompt of the task, by its name                            |

- **One entry for every run.** The script of a task does not know what its model is: `TASK.train()` gives the run to [drbenchmark/model/methods.py](../drbenchmark/model/methods.py), which gives it to what does its method for a model of its architecture: [drbenchmark/model/encoders/](../drbenchmark/model/encoders/) or [drbenchmark/model/decoders/](../drbenchmark/model/decoders/).
- **The architecture of a model** is the one of its part of `models.yaml`, `encoders:` or `decoders:`. A model that the file does not have is an encoder, unless `--architecture decoder` is given. What the file says of a model cannot be said otherwise.
- **The methods of a decoder** train nothing. The model answers one example of the test set at a time, and always in the same way: the token that it gives its highest score to is taken at each step, and nothing is drawn.

| Method      | What the model is given for an example of the test set                                    | `--shots`              |
|:------------|:------------------------------------------------------------------------------------------|:-----------------------|
| `zero_shot` | The prompt of the run, and nothing else: the method of a run that names none              | 0                      |
| `one_shot`  | One example of the training set with its answer, then the prompt                          | 1                      |
| `few_shot`  | Several examples of the training set with their answers, then the prompt                  | 2 or more: 5 by default |

- **The examples that a run shows** are examples of the training set, the same ones before every example of the test set. `--shots` gives their number, and names the method of a run that names none: `--shots 3` is `--method few_shot --shots 3`. They are chosen with the seed of the run, by their identifiers: the same ones on every machine, and the examples of a run that shows fewer of them are the first ones of a run that shows more, with the same seed. Another seed shows other examples: `--nb-run 4` gives four runs, whose scores say what the choice of the examples changes. A `zero_shot` run does not depend on its seed: one run of a task is enough.
- **How an example is shown**: what the prompt asks for it, then its answer. For a model that has a chat template, they are earlier turns of the conversation: what was asked, and what the model answered. A model that continues a text reads each example with its answer after what begins an answer (`Réponse : A, C`). The answer of an example is written as the run reads one: the letters of the right answers, `A, C`, or the name of the class. A prompt writes it otherwise with `reference`, as the one of DiaMED, which asks for the code of a chapter and shows it: the run stops when it would not read such an answer as what it is.
- **A run that trains nothing has no value of a training**: `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `gradient_accumulation_steps`, `max_position_embeddings`, `train_ratio`, `--max_train_samples` and `--max_val_samples` are not used, whatever the files and the command line give. `--max_test_samples` tries a command on a few examples. It keeps no model.
- **What the model is computed on**: the first GPU that is visible, the one of a Mac, or the CPU (`--devices cpu`). On a GPU the weights are loaded as they are saved, in half precision for most decoders: a model of 8 billion weights then takes 16 GB of the memory of the GPU, which has to have them. A decoder is saved for a machine without network access as any model: `python -m drbenchmark.model.cli download <model>`.

## The prompts of a task

The prompts of a task are in a file of its recipe, `recipes/<recipe>/prompts/<task>.yaml`: the name of the YAML file of the task, in the directory `prompts/`. The file gives each prompt a name:

```yaml
# recipes/frenchmedmcqa/prompts/mcqa.yaml
default:
  system: |-
    Tu es un assistant spécialisé en pharmacie, qui répond à des questions à choix multiples d'examens de pharmacie.
  user: |-
    {{ question }}
    A. {{ answer_a }}
    B. {{ answer_b }}
    C. {{ answer_c }}
    D. {{ answer_d }}
    E. {{ answer_e }}

    Une ou plusieurs réponses sont justes. Réponds uniquement par la ou les lettres des bonnes réponses, sans explication.
```

| Key              | What it is                                                                                                                     |
|:-----------------|:-------------------------------------------------------------------------------------------------------------------------------|
| `user`           | What the model is asked for an example: a template of [Jinja](https://jinja.palletsprojects.com/templates/)                    |
| `system`         | What the model is told before, for every example (optional)                                                                    |
| `answer`         | What begins the answer, for a model that has no chat template and continues a text (optional: `Réponse :`)                     |
| `max_new_tokens` | The number of tokens that the model may generate for an example (optional: 32)                                                 |
| `reference`      | How the answer of an example is written, when a run shows examples: a template that is also given `reference`, what should be predicted (optional) |

- **A run has one prompt**: the first one of the file, or the one that `--prompt` names. To try another prompt, add it to the file under another name. `--prompt` also takes the path of another file of prompts, whose first prompt is taken.
- **A template is given the columns that the task gives to read**, the ones of `inputs` in its script, and the names of its classes, `labels`. A column of words is a list: `{{ tokens | join(' ') }}`. The other columns of an example are not given: the one that has what the model should predict is among them, and a template that names it stops the run. `{% if clinical_case %} ... {% endif %}` writes a part for the examples that have it, and `{% for label in labels %}` lists the classes.
- **A model that has a chat template** is given `system` and `user` as its template writes them. A template that knows no `system` message is given both in what the model is asked. **A model that has none** continues a text: `system`, `user`, then `answer`.
- **A run is named with what its prompt has**: its texts and its number of tokens, and neither its name nor its file. A prompt whose text changes is another prompt: its runs are computed again, under other names, and the runs of the earlier text stay. The results of a run have its prompt, with its texts.
- **A task without a file of prompts is not a task of a decoder.** The command that trains leaves these pairs out of its runs, and says so: with the models of `models.yaml`, an encoder is evaluated on every task and a decoder on the ones that have prompts.

## How an answer is read

The prediction of an example is read in what the model writes. An answer that cannot be read is a wrong prediction: the run says how many there are, and its results have every answer as the model wrote it. What a model writes between `<think>` and `</think>` is not its answer.

| Kind of task                    | Module of [drbenchmark/model/decoders/](../drbenchmark/model/decoders/) | A prediction                 | What is read                                                                                           |
|:--------------------------------|:------------------------------------------------|:-----------------------------|:-------------------------------------------------------------------------------------------------------|
| The right answers of a question | `multiple_choice`                               | Their letters, `ab`          | `B`, `A, C`, `a et c`, `Réponses : A, C et E`, `La bonne réponse est B.`, one letter on each line      |
| One class for a text            | `sequence_classification`                       | The name of the class        | The name alone, a sentence that names one class, or the beginning of the name of one class, `A00-B99` |

- **The letters** are read on the first line that names one. What follows is not read: an explanation names other answers than the ones that the model chose. In a sentence, only upper-case letters are answers: `a` is also a word.
- **The name of a class** is read whatever its case and its accents, as a word: `negation` is not read in `negation_speculation`. An answer that names several classes is not read.
- **The scores** are the ones of the task. A question whose answer is not read has no right answer. An example whose class is not read is wrong for its class, and is the prediction of no class: the averages are the ones of the classes of the task.

The tasks that a decoder answers today are the questions (FrenchMedMCQA, MediQAl, MedExpQA, FrBMedQA) and the tasks that give one class to a text (CAS, ESSAI, DiaMED, PARHAF, PxCorpus, DEFT-2020, and the number of answers of FrenchMedMCQA).

## The results of a run

The results of a run of a decoder are the ones of any run, `runs/<task>/<run>.json`, and the tools read them: its scores, its arguments, what it was computed with and on, and its predictions. They also have:

| Key                        | What it is                                                                                                        |
|:---------------------------|:------------------------------------------------------------------------------------------------------------------|
| `prompt`                   | The prompt of the run: its name, its file, its digest and its texts, and whether the model has a chat template    |
| `shots`                    | For a run that shows examples: their identifiers in the training set, and their answers as the model read them    |
| `answers.texts`            | What the model wrote for each example, as it wrote it                                                             |
| `answers.unread`           | The number of answers that could not be read                                                                      |
| `answers.too_long`         | The number of examples whose prompt the model cannot read whole, with its answer: they have no answer             |
| `predictions`              | The references and the predictions as a person reads them: letters, or the name of a class. `null` for an answer that was not read |

`collect-and-average-scores` averages the runs of a model on a task when they have the same prompt, and says which runs differ otherwise. `show-prediction-errors` shows an answer that was not read as `(no answer)`. Where the runs are listed with the models that they kept, such a run is `not trained (zero_shot)`: the command that predicts takes the model of a run that fine-tuned one.

## A task for decoders

A task names what a decoder does for it, `decoder`, as it names what an encoder does, `encoder`: a module of [drbenchmark/model/decoders/](../drbenchmark/model/decoders/), which reads an answer (`read`). The tasks of a kind have it from their class. A task that names none has nothing for a decoder, and one that names no `encoder` nothing for an encoder: a task may be one of decoders only.
