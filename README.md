# JEV from scratch

A from-scratch implementation of JEV, a way to answer multiple-choice style questions by scoring **all choices in a single forward pass** of a language model.

It is built on **Qwen3-0.6B**. It handles three question types in one format:

| type | example |
|---|---|
| `choice` | "What is the intent of this citation?" with options background / method / result |
| `noul` | yes/no, e.g. "Is this movie review positive?" |
| `score` | an ordered scale, e.g. "How positive or negative is this review?" with levels 0 to 4 |

## How it works

Instead of running the model once per choice, the question and every choice are packed into one sequence:

```
<question + state> <option>choice 1</option> <option>choice 2</option> ... The answer is:
```

Two tricks make the choices independent of each other and of their order:

1. **Shared position ids.** The question gets positions `0..q`. Every choice restarts at position `q+1`, so all choices look like they come right after the question. The answer slot continues after the *longest* choice.
2. **Block attention mask.** Question tokens attend causally. Each choice sees the question and itself only, never another choice. The final answer slot sees everything.

The model then reads one hidden vector per choice (at its last content token) and one for the answer slot, and a small head scores them:

```
tokens + shared positions + block mask
   -> Qwen3-0.6B (first 20 of 28 layers, LoRA on the last 12)
   -> hidden state at each choice's last token, and at the answer token
   -> ChoiceHead (2 non-causal attention blocks, no position embeddings)
   -> answer . choice dot products -> one logit per choice -> softmax
```

Only the LoRA adapters (rank 8, on the attention q/k/v/o projections) and the choice head are trained, about 8.3M parameters. The rest of Qwen is frozen.

## Files

| file | what it is |
|---|---|
| `train.ipynb` | the full walkthrough: prompt building, position ids, masks, dataset, model, LoRA, training loop, inference |
| `JEV.py` | inference only: everything needed to load a trained checkpoint and ask questions, with no notebook |
| `checkpoints/` | trained LoRA + head weights (`<preset>.safetensors`) and the config used to build them (`<preset>.json`) |

## Setup

```
pip install torch transformers peft safetensors datasets scikit-learn tqdm numpy
```

A CUDA GPU is recommended. Training with the default settings was run on an 8 GB laptop GPU (batch size 4, gradient accumulation 16).

## Run a trained model

```
python JEV.py --preset full
```

or from Python:

```python
from JEV import load_model, ask

network = load_model("full")

review = "The battery died after two days and support never replied to my emails."
ask(network, review, "Is the customer happy with the product?", task="noul")
ask(network, review, "Which team should handle this?", ["billing", "technical support", "sales"])
ask(network, review, "How urgent is this ticket?", ["not urgent", "somewhat urgent", "very urgent"], task="score")
```

`ask` returns a `{choice: probability}` dict, most likely first.

## Train

1. Download the dataset ([`avbiswas/bev-decision`](https://huggingface.co/datasets/avbiswas/bev-decision)) so that `bev-decision/data/train.parquet` and `bev-decision/data/test.parquet` exist:
   ```
   hf download avbiswas/bev-decision --repo-type dataset --local-dir bev-decision
   ```
2. Open `train.ipynb`, set `PRESET` in the config cell, and run the cells in order.

| preset | data | purpose |
|---|---|---|
| `smoke` | 10 questions, 30 epochs | sanity check: loss should go to about 0, accuracy to about 100% |
| `small` | 20k questions, 1 epoch | a first real model |
| `full` | all ~250k questions, 1 epoch | the long run |

Checkpoints are written to `checkpoints/` periodically and when a run is interrupted, and an interrupted run can be resumed (`RESUME = True`). If you hit CUDA out-of-memory, halve `batch_size` and double `grad_accum`.

## Notes

- Choices are tokenized separately from the question and concatenated, so the index of every choice and of the answer slot is known exactly.
- The `score` task writes the level number into the choice text ("0: Very negative"), because shared positions would otherwise lose the ordering.
- Padding does not change the result, and permuting the choices only permutes the logits. The notebook has tests for both.

## Acknowledgements

TODO: add a link to the JEV paper or lecture this follows, and a license.
