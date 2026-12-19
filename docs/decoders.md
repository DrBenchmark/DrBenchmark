# Decoders

A decoder is a model that generates a text, as the large language models: Mistral, Llama, Qwen. The benchmark evaluates it on the same tasks as an encoder, with the same test sets and the same scores. Nothing is added to the model for a task: a run asks it something for each example, and reads the prediction in what it answers. The model is asked as it is, with or without examples, or it is first trained to write the answers of the training set.

```bash
# A model that models.yaml does not have: the run says that it is a decoder
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa cas-cls --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder
# A prompt of the task, by its name in the file of its prompts
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --prompt default
# Five examples of the training set before each question, drawn with each of four seeds
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --shots 5 --nb-run 4
# A model that thinks before it answers is given 512 tokens to think with, before each answer
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models Qwen/Qwen3-8B --architecture decoder --thinking 512
# The model is first trained to write the answers of the training set, with small matrices that are added to its layers
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --method lora
# The same training, shared between four GPUs
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --method lora --devices 4 --strategy ddp
# The same matrices, trained with a magnitude for each output of a layer (DoRA)
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --method dora
# The models of models.yaml: the encoders on every task, and the decoders of its part `decoders:` on the tasks that have prompts
python -m drbenchmark.train.cli --tasks all
```

## What a run does with a decoder

| Input of a run        | Option           | What it is                                                                                           |
|:----------------------|:-----------------|:-----------------------------------------------------------------------------------------------------|
| The model             | `--models`       | A short name of `models.yaml`, a name of the HuggingFace Hub, or the path of a directory             |
| Its architecture      | `--architecture` | `encoder` or `decoder`: the one of the part of `models.yaml` that has the model                       |
| The method            | `--method`       | What the run does with the model: `full_finetuning` for an encoder; `zero_shot`, `one_shot`, `few_shot`, `full_finetuning`, `lora`, `qlora` or `dora` for a decoder |
| The examples          | `--shots`        | For a decoder, the number of examples of the training set that it is shown before each example of the test set |
| How they are chosen   | `--shot_selection` | For a decoder that is shown examples: `random`, `balanced` or `semantic`, with the encoder of `--shot_encoder` |
| The prompt            | `--prompt`       | For a decoder, what the model is asked: a prompt of the task, by its name                            |
| Its thoughts          | `--thinking`     | For a decoder that is not trained, the number of tokens that it may write as its thoughts before each answer |

- **One entry for every run.** The script of a task does not know what its model is: `TASK.train()` gives the run to [drbenchmark/model/methods.py](../drbenchmark/model/methods.py), which gives it to what does its method for a model of its architecture: [drbenchmark/model/encoders/](../drbenchmark/model/encoders/) or [drbenchmark/model/decoders/](../drbenchmark/model/decoders/).
- **The architecture of a model** is the one of its part of `models.yaml`, `encoders:` or `decoders:`. A model that the file does not have is an encoder, unless `--architecture decoder` is given. What the file says of a model cannot be said otherwise.
- **The methods of a decoder**: three of them train nothing, and three train the model first. Whatever its method, the model answers one example of the test set at a time, and always in the same way: the token that it gives its highest score to is taken at each step, and nothing is drawn.

| Method            | What the run does                                                                                         |
|:------------------|:----------------------------------------------------------------------------------------------------------|
| `zero_shot`       | The model is given the prompt of the run, and nothing else: the method of a run that names none (`--shots 0`) |
| `one_shot`        | One example of the training set with its answer, then the prompt (`--shots 1`)                            |
| `few_shot`        | Several examples of the training set with their answers, then the prompt (`--shots`, 2 or more: 5 by default) |
| `full_finetuning` | All the weights of the model are trained to write the answers of the training set                         |
| `lora`            | The weights stay what they are: small matrices that are added to the layers of the model are trained (LoRA) |
| `qlora`           | The same, on weights that are loaded in 4 bits (QLoRA): on a GPU of NVIDIA, with the library `bitsandbytes` |
| `dora`            | The small matrices of `lora`, trained with a magnitude for each output of a layer: the matrices then only change the direction of its weights (DoRA) |

- **The examples that a run shows** are examples of the training set. `--shots` gives their number, and names the method of a run that names none: `--shots 3` is `--method few_shot --shots 3`. `--shot_selection` says how they are chosen:

| `--shot_selection` | The examples of the training set that the model is shown                                                                         |
|:-------------------|:---------------------------------------------------------------------------------------------------------------------------------|
| `random`           | The ones that the seed of the run draws, the same ones before every example of the test set: the choice of a run that names none |
| `balanced`         | The same ones before every example too, taken in the order of the seed so that each class has as many of them as the other ones  |
| `semantic`         | For each example of the test set, the ones that are the closest to it for an encoder (`--shot_encoder`)                          |

- **`random`**: the examples are chosen with the seed of the run, by their identifiers: the same ones on every machine, and the examples of a run that shows fewer of them are the first ones of a run that shows more, with the same seed. Another seed shows other examples: `--nb-run 4` gives four runs, whose scores say what the choice of the examples changes. A `zero_shot` run does not depend on its seed: one run of a task is enough.
- **`balanced`**: the examples are taken one at a time, in the order of the seed: the first one of the class that the examples taken so far have the least. With four classes, `--shots 8` shows two examples of each; a class that has given all its examples leaves the next ones to the classes that still have some, and the examples of a run that shows fewer of them are among the ones of a run that shows more. Another seed balances with other examples. What a class is depends on the kind of the task:

| Kind of task                      | What the examples are balanced with                                                                                                            |
|:----------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|
| One class for an example          | The class                                                                                                                                      |
| A question with answers to choose | The letters of its right answers, together: `ac` is another class than `a`                                                                     |
| Several labels for an example     | Each of its labels: an example that has two counts for both                                                                                    |
| A label for each word             | The kinds of the entities of the sentence, `DISO` for `B-DISO` and `I-DISO`, or of its words for the parts of speech. A sentence without an entity is a class of its own |
| A similarity score                | The whole number that the score is the closest to, from 0 to 5                                                                                 |

- **`semantic`**: an encoder reads the text of each example of the training set and of the test set, which is what the task gives to read of it: its texts, each on a line, the words of a sentence with a space between them, and the first 512 tokens of a text that has more. The vectors that the encoder gives to the tokens of a text are averaged, and two texts are as close as the cosine of their vectors is high. Each example of the test set is shown the `--shots` examples of the training set that are the closest to it, from the least close to the closest: the closest one is the last one that the model reads before what it is asked. A text that the training set has several times is shown once, by the first example that has it. `--shot_encoder` names the encoder as `--models` names a model, by a short name of `models.yaml`, a name of the HuggingFace Hub or a path: `Dr-BERT/DrBERT-7GB` when none is given. It is read as the model of a run is, and has to be saved for a run in offline mode (`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB`). It is loaded first, on what the run is computed on, and leaves its memory to the model of the run. The seed of the run changes nothing to these examples: one run of a task is enough. The numbers of two machines are not the same to their last digit: of two examples that are nearly as close as each other, another machine may take the other one, and the results of a run say which examples it showed.
- **Each choice is another run**, under another name, and another column of the tables: `[few_shot 5]`, `[few_shot 5, balanced]`, `[few_shot 5, semantic]`. The run that draws its examples is the one that it was before there was a choice: `--shot_selection random` is the run without the option, and no name of a run that exists changes. Two `semantic` runs with two encoders are two runs, which the tools do not average. A `one_shot` run shows the closest example with `semantic`, and is refused `balanced`: one example balances nothing.
- **How an example is shown**: what the prompt asks for it, then its answer. For a model that has a chat template, they are earlier turns of the conversation: what was asked, and what the model answered. A model that continues a text reads each example with its answer after what begins an answer (`Réponse : A, C`). The answer of an example is written as the run reads one: the letters of the right answers, `A, C`, or the name of the class. A prompt writes it otherwise with `reference`, as the one of DiaMED, which asks for the code of a chapter and shows it: the run stops when it would not read such an answer as what it is.
- **The thoughts of a model.** Some decoders write what they think before their answer, between the marks `<think>` and `</think>`: Qwen3, DeepSeek-R1, SmolLM3. A run asks its model for its answer alone: the chat template of the model is told so (`enable_thinking`), and what a model still writes between the two marks is not read. A template that begins the thoughts of its model whatever it is told writes the first mark itself: its model thinks in the tokens of its answer, and what it writes there, which has the second mark alone, is read as its answer. Such a model is to be given tokens to think with. `--thinking 512` gives the model 512 tokens to think with before each answer. Its template is told to let it think, the model writes its thoughts, the ones that it begins or the ones that its template began, then its answer, in the tokens of the prompt (`max_new_tokens`), which are counted apart: a long thought takes nothing from the answer. Thoughts that the model does not end within its tokens are ended for it, with the mark that ends them, and it answers after them: the run says how many answers this happened for, and a larger number gives the model more room. A prompt that is long for its model leaves fewer tokens to the thoughts: the ones that the model still reads once the tokens of its answer are counted. A model that begins no thought, as one whose template knows nothing of thoughts, answers as without the option, and is asked once for each answer, as without it. The model needs a chat template: a model that continues a text is not asked to think, and its run stops. A run that gives its model tokens to think with is another run than the one that asks for the answer alone, under another name, and another column of the tables: `[zero_shot, thinking 512]`. It is an option of the runs that ask a model as it is, `zero_shot`, `one_shot` and `few_shot`: a run that trains its model teaches it to write its answer after its prompt, without thoughts, and is refused it. Only these two marks are known: the thoughts of a model that marks them otherwise are not told from its answer.
- **In `config.yaml`**, a method, a number of examples, a prompt and the values of small matrices are the ones of the runs that use them. With encoders and decoders among the models of a command, `method: lora` says what the decoders do, and the encoders are fine-tuned as they are; `shots: 5` is the number of a `few_shot` run, `shot_selection: balanced` the choice of the runs that show several examples, and `architecture: decoder` the architecture of the models that `models.yaml` does not have. On its own command line, a run is refused what it cannot use: `--shots 5` for an encoder. A value that is none, as a method that does not exist, is refused wherever it is written.
- **A run that trains nothing has no value of a training**: `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `gradient_accumulation_steps`, `max_position_embeddings`, `train_ratio`, `--max_train_samples` and `--max_val_samples` are not used, whatever the files and the command line give. `--max_test_samples` tries a command on a few examples. It keeps no model.
- **What the model is computed on**: the first GPU that is visible, the one of a Mac, or the CPU (`--devices cpu`). On a GPU the weights are loaded as they are saved, in half precision for most decoders: a model of 8 billion weights then takes 16 GB of the memory of the GPU, which has to have them. A decoder is saved for a machine without network access as any model: `python -m drbenchmark.model.cli download <model>`.

## Training a decoder

`full_finetuning`, `lora`, `qlora` and `dora` train the model before they ask it for its answers. [drbenchmark/model/decoders/fine_tuning.py](../drbenchmark/model/decoders/fine_tuning.py) does it.

- **What the model learns**: for each example of the training set, it reads what a `zero_shot` run gives it, the prompt of the run, and learns to write the answer of the example, as a `few_shot` run shows one. The loss is the one of the tokens of the answer: the model does not learn to write the prompts. An example that the model cannot read whole, with its answer, is left out, and the run says how many are.
- **The model of the run** is the one of the epoch whose loss on the validation set is the lowest, or of the last epoch for a corpus that has no validation set: the scores of the task are not computed at each epoch. It then answers the test set as a model that is not trained does, with the same prompt, and its answers are read and scored in the same way.
- **The hyper-parameters** of the YAML file of a task are the ones of the fine-tuning of an encoder. A decoder has the ones of its method, unless `config.yaml` or the command line gives others:

| Value                          | `full_finetuning` | `lora`, `qlora`, `dora` | Option                  |
|:-------------------------------|:------------------|:----------------|:--------------------------------|
| Epochs                         | 3                 | 3               | `--epochs`                      |
| Examples of a batch            | 4                 | 4               | `--batch_size`                  |
| Batches before an update       | 4                 | 4               | `--gradient_accumulation_steps` |
| Learning rate                  | 2e-5              | 2e-4            | `--learning_rate`               |
| Weight decay                   | 0                 | 0               | `--weight_decay`                |
| Rank of the small matrices     |                   | 16              | `--lora_r`                      |
| What they are multiplied by, divided by their rank |  | 32            | `--lora_alpha`                  |
| Proportion of their inputs that the training drops |  | 0.05          | `--lora_dropout`                |

- **The small matrices** of `lora`, `qlora` and `dora` are added to every linear layer of the model, but the one that gives the scores of the tokens. They need the library `peft`, which `requirements.txt` has. `qlora` also needs `bitsandbytes`, which it does not have, and a GPU of NVIDIA: `pip install bitsandbytes` there. A run stops, and says so, where the weights cannot be loaded in 4 bits.
- **The magnitudes of `dora`**: the weights of a layer are a direction and, for each of its outputs, a magnitude. `dora` trains the small matrices of `lora`, which then only change the direction, and the magnitudes with them: the values of the matrices are the ones of `lora` (`--lora_r`, `--lora_alpha`, `--lora_dropout`), and its weights stay as they are saved. Each time the model reads a text, a layer first computes the matrix that its two small ones make, and the size of its weights with it: a `dora` run is slower than a `lora` run, the more so as what the model reads is short. On a model of one billion weights, its training took two to three times the time of `lora`, on batches of 4 short sentences, and each token of an answer, which the model writes one at a time, ten times. The run computes exactly what it trained: nothing is merged into the weights of the model. The first versions of `peft` that have DoRA add it to the linear layers of most decoders, and not to the ones of GPT-2: a run then says so, with the command that installs a later version.
- **The precision**: all the weights are trained in single precision, and a model of 8 billion weights then takes 32 GB before its training begins. Under small matrices, the weights are loaded as they are saved on a GPU of NVIDIA, in half precision for most decoders, and in single precision elsewhere. On a GPU of NVIDIA the computations are in half precision. `--half_precision` is the option of the fine-tuning of an encoder ([train.md](./train.md#what-the-runs-are-computed-on)): a decoder has no value for it, and a command line that gives it one is refused.
- **Several GPUs for a training**: `--devices N --strategy ddp` shares the training of `full_finetuning`, `lora` and `dora` between N GPUs, as the fine-tuning of an encoder ([train.md](./train.md)). N processes train together, one per GPU. Each of them loads the model and reads `batch_size / N` examples of a batch: the batch is the one of the run, 4 examples unless it gives another number, which has to be divisible by N. The weights are updated as often as on one GPU, and each GPU only has the memory of its part of a batch. The processes leave the weights that they trained to the run, its small matrices, with their magnitudes, or all its weights, and the run answers the test set alone, on one GPU. It is the same run as on one GPU: it has the same name, and is not computed twice. `qlora` is trained on one GPU, where its weights are loaded in 4 bits, and a run that trains nothing has nothing to share: such a run is refused several GPUs, and says so.
- **`--train_ratio`, `--max_train_samples` and `--max_val_samples`** choose the examples of the training and validation sets, as for an encoder. `--max_position_embeddings` is not used: a prompt is not cut.
- **What a run keeps of its training** is in `models/fine_tuned/<task>/<run>/`, where the run of an encoder keeps its model, and it is written before the model answers the test set: answers that fail do not lose a training.
  - `lora`, `qlora` and `dora` keep their small matrices, without the weights of the model that they are added to: tens of megabytes for a model of several gigabytes (`adapter_config.json`, `adapter_model.safetensors`). `--keep_model false` keeps nothing.
  - `full_finetuning` keeps nothing unless it is given `--keep_model true`: all the weights of a decoder are as large as the model, 32 GB for a model of 8 billion weights in single precision, and each run would keep them.
  - A run that trains nothing has nothing to keep.
  - With the weights, the directory has the tokenizer, a description for programs, `drbenchmark.json` (the task, the model, the method and its values, the prompt with its texts, the scores of the run), and a model card, `README.md`, which says how they are loaded: `PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(<model>), <directory>)` for small matrices. `adapter_config.json` names the model as the run read it, which may be its copy on the machine of the run.
  - `python -m drbenchmark.model.cli list --fine-tuned` shows them with the models that the encoders kept, under what the run did: `model [lora]`. `remove --fine-tuned` leaves them, as no command chooses among them, and `--all` removes them too; `publish --model-dir <directory>` sends one to the HuggingFace Hub.
  - The command that predicts takes the model of a run that fine-tuned an encoder: it does not answer with a decoder yet, and says where what a run kept is.

## The test set of another task

```bash
# Five examples of the training set of QUAERO EMEA before each question of its test set, then before each question of QUAERO MEDLINE
python -m drbenchmark.train.cli --tasks quaero-ner_emea --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --shots 5 --test quaero-ner_medline
# A model that is trained on the French clinical cases of E3C, then asked about the English and the Italian ones
python -m drbenchmark.train.cli --tasks e3c-ner_clinical --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --method lora --test e3c-ner_clinical@en e3c-ner_clinical@it
```

`--test` names tasks whose test set the model of a run is also evaluated on ([train.md](./train.md)). [drbenchmark/model/decoders/elsewhere.py](../drbenchmark/model/decoders/elsewhere.py) does it for a decoder.

- **The model of a run of a decoder is what the run asks with**: its prompt, the names of the classes of its task, the examples of its training set that it shows (`one_shot`, `few_shot`), and the weights that it trained (`full_finetuning`, `lora`, `qlora`, `dora`). The examples of the other task are asked with all of it, as the ones of the run are: the same prompt, which lists the classes of the task of the run, after the same examples, or after the examples of the training set of the run that are the closest to each of them for a `semantic` run.
- **The answers are read as the ones of the run are**, with the classes of its task, and scored as the predictions of an encoder: by the names of the classes. A class of the other corpus that the task of the run does not have is never answered, and counts as an error; a task whose corpus shares no class with it is said and left.
- **The other task gives the columns that the prompt reads**: a prompt that reads `tokens` asks about the examples of a task that gives `tokens` to read. A task that gives other columns is not one for this run, which says so and leaves it: the tasks of one recipe, and the same task in another language, read the same ones.
- **A `zero_shot` run has nothing of its own**: it shows no example and trains nothing, and its model, asked about another task, is the one of every run. The command does not give it tasks to test, and says so.
- **The results of an evaluation** are written as the ones of a run of a decoder, with the runs of the task that is tested: the prompt, every answer as the model wrote it, the examples that it was shown, and `trained_on`, the task of the run. The tools gather them in a column that names both: `model [few_shot 5, trained on quaero-ner_emea]`, `model [lora, trained on e3c-ner_clinical]`.
- **A run that is computed is not computed again**: it asks its model again. A run that showed examples chooses them again, in the same way. A run that trained its model asks what it kept of its training: the small matrices of `lora`, `qlora` and `dora`, or all the weights of `full_finetuning` when `--keep_model true` was given, with the classes that it wrote there. A run that kept nothing of it is only tested by the run that computes it.
- **What is asked again is what the run asked with**, or the run says what changed and stops: the corpus that gives its examples is the one that it read, by the fingerprint of its examples; the examples that it shows and their answers are the ones of its results, as the encoder that chose them for a `semantic` run; and the model of the HuggingFace Hub is at the revision that the run read. The results of such an evaluation say what the model was on when it was asked, which may not be what the run was computed on: a GPU loads the weights in the precision of their files, and a CPU in single precision.
- **A task that a run left is left again, at once**: the same command, given again, starts each computed run with the tasks that it left, as the ones of a list that serves the runs of several tasks. What the run reads a test set with is known without its model, its task and the names of its classes: nothing is loaded for such a task, and a job array has no job for it.
- **What is wrong with a task stops the run before it asks anything**: a corpus that is not saved, or a task of another kind. The run writes its evaluations before its own results, so that a run whose results are there is tested: answers that fail for another task lose the ones of the run, which is then computed again.
- **The command that predicts does not load a decoder**: `--evaluate` with the name of a task says to test the runs of a decoder with the command that trains.

## The prompts of a task

The prompts of a task are in a file of its recipe, `recipes/fr/<recipe>/prompts/<task>.yaml`: the name of the YAML file of the task, in the directory `prompts/`. The file gives each prompt a name:

```yaml
# recipes/fr/frenchmedmcqa/prompts/mcqa.yaml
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
| Several labels for a text       | `multi_label_classification`                    | The names of the classes     | `virology, immunology`, or one name on each line                                                       |
| A similarity score for two sentences | `regression`                               | A score from 0 to 5          | `3`, `3.5`, `3,5`, `Note : 4`, `4/5`                                                                   |
| A label for each word (POS, NER) | `token_classification`                         | The label of each word       | One word on each line, followed by its label: `douleur B-DISO`                                         |

- **The letters** are read on the first line that names one. What follows is not read: an explanation names other answers than the ones that the model chose. In a sentence, only upper-case letters are answers: `a` is also a word.
- **The name of a class** is read whatever its case and its accents, as a word: `negation` is not read in `negation_speculation`. An answer that names several classes is not read.
- **The names of several classes** are read in the first lines of the answer, up to its first empty line, in the same way. An answer that names none is not read.
- **A score** is the number of the first line that has one. A line that has several numbers does not say which one is the score, and a number that is not between 0 and 5 is not one: the answer is not read.
- **The labels of words** are the ones of the corpus, as it names them: `B-DISO`, `I-DISO`, `O`, or `B-NOM` for a part of speech. The model is given the words of the sentence, one on each line, and writes each of them with its label. The words of the answer are matched with the ones of the sentence, in their order, whatever their case and their accents: a word that the answer does not have, or that it writes on the line of another word, is outside of everything (`O`), and the labels of the next words are still their own. A label that is none of the task is not read. Such an answer is as long as its sentence: the model may generate 12 tokens for each word, or the number of the prompt when it is larger.
- **The scores** are the ones of the task. A question whose answer is not read has no right answer. An example whose class is not read is wrong for its class, and is the prediction of no class: the averages are the ones of the classes of the task. An example that has no prediction has none of several classes; each word of a sentence that has none is outside of everything; and a pair of sentences that has none is as wrong as a pair can be: the EDRM counts it as a pair without an answer, and the correlation has the score that is the farthest from its own.

A decoder answers every task of the benchmark: each of the 34 tasks has a prompt, in the file of its recipe.

## The results of a run

The results of a run of a decoder are the ones of any run, `runs/<task>/<run>.json`, and the tools read them: its scores, its arguments, what it was computed with and on, and its predictions. They also have:

| Key                        | What it is                                                                                                        |
|:---------------------------|:------------------------------------------------------------------------------------------------------------------|
| `prompt`                   | The prompt of the run: its name, its file, its digest and its texts, and whether the model has a chat template    |
| `shots`                    | For a run that shows examples: their identifiers in the training set, and their answers as the model read them. For a `semantic` run: `encoder`, the name of its encoder and the commit that was read, and `identifiers`, the examples of each example of the test set in the order they were shown |
| `validation`, `trainer_state` | For a run that trains its model: the loss of the validation set that chose its epoch, and the state of its training, as for an encoder |
| `answers.texts`            | What the model wrote for each example, as it wrote it                                                             |
| `answers.unread`           | The number of answers that could not be read                                                                      |
| `answers.too_long`         | The number of examples whose prompt the model cannot read whole, with its answer: they have no answer             |
| `answers.thoughts`         | For a run that gives its model tokens to think with (`--thinking`): what the model wrote before each answer, `null` for an answer without a thought. `answers.texts` then has what follows the thoughts |
| `answers.thoughts_ended_for_the_model` | For such a run: the number of answers whose thoughts the model did not end within its tokens, and that were ended for it |
| `predictions`              | The references and the predictions: letters, the name of a class, a score, the labels of the words of a sentence, and 0 or 1 for each class of an example that has several, as the run of an encoder writes them. `null` for an answer that was not read |

`collect-and-average-scores` gathers the runs of a decoder by what they did with it, which is written after the name of the model: `mistralai/Mistral-7B-Instruct-v0.3 [zero_shot]`, `[few_shot 5]`, `[few_shot 5, balanced]` for examples that are not drawn with the seed, `[lora]`, `[dora]`, `[zero_shot, thinking 512]` for a model that is given tokens to think with, and `[zero_shot, prompt short]` for another prompt than the first one of the tasks, `default`. A decoder that another optimizer than AdamW trained is named with it after its method, `[lora, muon]` ([train.md](./train.md)). Each of them is a column of the tables, as each encoder is. The runs of a column are averaged when they have the same prompt, and the tool says which runs differ otherwise. A `zero_shot` run does not depend on its seed: its column has one run, and the tables that ask for several runs are asked for one, `--nb-run 1`. `show-prediction-errors` shows an answer that was not read as `(no answer)`. Where the runs are listed with the models that they kept, a run that trains nothing is `not trained (zero_shot)` and a run that trains a decoder `not kept (a decoder)`: the command that predicts takes the model of a run that fine-tuned an encoder.

## A task for decoders

A task names what a decoder does for it, `decoder`, as it names what an encoder does, `encoder`: a module of [drbenchmark/model/decoders/](../drbenchmark/model/decoders/), which reads an answer (`read`) and says how the answer of an example is written (`REFERENCE`). The tasks of a kind have it from their class. A task that names none has nothing for a decoder, and one that names no `encoder` nothing for an encoder: a task may be one of decoders only. Its script then stops the run of a model of the other architecture, with one sentence. The command that trains leaves the tasks that have no prompt out of the runs of a decoder; it does not yet leave a task of decoders only out of the runs of the encoders, which stop in this way.
