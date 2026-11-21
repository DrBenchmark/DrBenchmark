# Predicting

```bash
python -m drbenchmark.predict.cli --list
python -m drbenchmark.predict.cli --task cas-pos --model DrBERT-FS "Le patient présente une toux sèche."
python -m drbenchmark.predict.cli --task cas-pos --model DrBERT-FS --input sentences.txt --output labels.conll
python -m drbenchmark.predict.cli --task cas-pos --model DrBERT-FS --evaluate corpus.conll
python -m drbenchmark.predict.cli --model-dir models/fine_tuned/cas-pos/<run> "Le patient présente une toux sèche."
```

Each run keeps its best model in `models/fine_tuned/<task>/`. The command predicts with one of them, on your own data.

- **Which model**: the one of a task (`--task`) for a model that was fine-tuned (`--model`: its short name, its name on the HuggingFace Hub, or its path). When several runs kept their model, the one with the best score on the validation set is taken, among the runs on the whole training set, or the one of `--seed`. A run that was given a number of examples (`--max_train_samples`, `--max_val_samples`, `--max_test_samples`) is a try: its model is not taken. `--list` shows the runs, their scores and the one that is taken. `--model-dir` gives the directory of a kept model instead, wherever it is: the model of a try too, which the command then says.
- **What the model reads** is built by the script of the task, as when the model was trained.
- **A sentence, a file, or annotated data**: texts on the command line, or typed when none is given; `--input` for the examples of a file; `--evaluate` for annotated examples, which are scored with the metrics of the task.

The formats of the files, what is written and what is kept with a model are described in the [main README](../README.md#using-a-trained-model). The scores are the ones of [metrics.md](./metrics.md): `python -m drbenchmark.metrics.cli` computes them without a model, from two files.

## In Python

```python
from drbenchmark import predict

predict("cas-pos", "DrBERT-FS", ["Le patient présente une toux sèche."])

# To predict several times with the same model, load it once
model = predict.load("cas-pos", "DrBERT-FS")
example = model.example("Le patient présente une toux sèche.")
model.predict([example])
print(predict.list_runs())
```

The notebook [notebooks/predict_demo.ipynb](../notebooks/predict_demo.ipynb) highlights the entities of a sentence that is typed.

The modules are in [drbenchmark/predict/](../drbenchmark/predict/): `cli` (the command), `predictor` (the runs that kept a model, and a model that is loaded with its task), `files` (the examples that are read and the predictions that are written) and `display` (a prediction as it is shown).
