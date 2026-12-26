"""
JEV.py: run a trained JEV model (Qwen backbone + LoRA + choice head) without the notebook.

Everything here is copied from train.ipynb, only what inference needs (no dataset loading, no training loop).

Usage as a script:
    python JEV.py                  # loads checkpoints/full.* and runs the demo questions
    python JEV.py --preset small

Usage as a module:
    from JEV import load_model, ask
    network = load_model("full")
    ask(network, "some text", "Is it positive?", task="noul")
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-0.6B"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

TASK_TYPES = {"choice": 0, "noul": 1, "score": 2}
TASK_NAMES = {v: k for k, v in TASK_TYPES.items()}

# Short natural-language hint per task type
TASK_PROMPTS = {
    "choice": "Choose the best option.",
    "score": "Rate it on the given scale.",
    "noul": "Answer yes or no.",
}


# ---- Step 2: question -> choice strings ----------------------------------------------------------------
def question_to_choices(question):
    """Turn any of the 3 question types into (list of choice strings, label index or None)."""
    if question["type"] == "choice":
        # criteria: {key: description}; label is the KEY of the correct choice
        keys = list(question["criteria"])
        choices = [
            f"{key}: {question['criteria'][key]}" if question["criteria"][key] else key
            for key in keys
        ]
        label = keys.index(question["label"]) if "label" in question else None

    elif question["type"] == "score":
        # criteria: ordered list of levels; label is already an index.
        # Choices share position ids, so the level number is written into the text to keep the ordering.
        choices = [f"{i}: {level}" for i, level in enumerate(question["criteria"])]
        label = question.get("label")

    else:  # "noul": yes/no question, no criteria in the data
        choices = ["No", "Yes"]
        label = int(question["label"]) if "label" in question else None  # false -> 0, true -> 1

    return choices, label


# ---- Step 1 + 3: prompt, positions, mask ----------------------------------------------------------------
def truncate(text, max_tokens):
    """Cut text to at most max_tokens tokens (decode of the first max_tokens)."""
    tokens = tokenizer.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return tokenizer.decode(tokens[:max_tokens])


def build_question(state, instructions, task_type, max_state_tokens):
    # Hint + question come BEFORE the state, so every state token is read knowing what is asked
    return f"{TASK_PROMPTS[task_type]}\nQuestion: {instructions}\n\n{truncate(state, max_state_tokens)}\n"


def tokenize_prompt(question, choices):
    answer_prompt = "The answer is:"

    choice_begin_token = tokenizer.encode("<option>")
    choice_end_token = tokenizer.encode("</option>")

    question_tokens = tokenizer.encode(question)
    choice_tokens = [tokenizer.encode(choice) for choice in choices]
    answer_tokens = tokenizer.encode(answer_prompt)

    final_tokens = list(question_tokens)
    span = {
        "question_end_idx": len(question_tokens) - 1,
        "choices_end_idx": [],
        "answer_end_idx": 0,
    }

    for choice in choice_tokens:
        final_tokens.extend(choice_begin_token)
        final_tokens.extend(choice)
        final_tokens.extend(choice_end_token)
        span["choices_end_idx"].append(len(final_tokens) - 1)

    final_tokens.extend(answer_tokens)
    span["answer_end_idx"] = len(final_tokens) - 1
    return final_tokens, span


def generate_position_ids(span):
    question_end_idx = span["question_end_idx"]
    choice_end_indices = span["choices_end_idx"]
    answer_end_idx = span["answer_end_idx"]

    position_ids = list(range(question_end_idx + 1))

    previous_choice_end_idx = question_end_idx

    for choice_end_idx in choice_end_indices:
        choice_length = choice_end_idx - previous_choice_end_idx

        position_ids.extend(
            range(
                question_end_idx + 1,
                question_end_idx + 1 + choice_length,
            )
        )

        previous_choice_end_idx = choice_end_idx

    answer_start_token_idx = choice_end_indices[-1] + 1
    answer_length = answer_end_idx - answer_start_token_idx + 1

    # Continue after the LONGEST choice (not the last one), so the answer
    # never sits "before" any choice token it attends to.
    answer_position_start = max(position_ids[question_end_idx + 1:]) + 1

    position_ids.extend(
        range(
            answer_position_start,
            answer_position_start + answer_length,
        )
    )

    return position_ids


def attention_mask(span):
    """Returns a [T, T] additive mask: 0.0 = may attend, -inf = blocked.
    Row = query token, column = key token."""
    question_end_idx = span["question_end_idx"]
    choice_end_indices = span["choices_end_idx"]
    answer_end_idx = span["answer_end_idx"]
    T = answer_end_idx + 1

    allowed = torch.zeros(T, T, dtype=torch.bool)

    # 1. Question: ordinary causal attention within the question
    q_len = question_end_idx + 1
    allowed[:q_len, :q_len] = torch.tril(torch.ones(q_len, q_len, dtype=torch.bool))

    # 2. Each choice: sees the whole question + causal attention within itself only
    start = q_len
    for end in choice_end_indices:
        c_len = end - start + 1
        allowed[start:end + 1, :q_len] = True
        allowed[start:end + 1, start:end + 1] = torch.tril(torch.ones(c_len, c_len, dtype=torch.bool))
        start = end + 1

    # 3. Answer slot: sees question + all choices, causal within itself
    a_start = choice_end_indices[-1] + 1
    a_len = answer_end_idx - a_start + 1
    allowed[a_start:, :a_start] = True
    allowed[a_start:, a_start:] = torch.tril(torch.ones(a_len, a_len, dtype=torch.bool))

    mask = torch.zeros(T, T)
    mask[~allowed] = float("-inf")
    return mask


def encode_example(state, instructions, choices, task_type, max_state_tokens, max_choice_tokens):
    question = build_question(state, instructions, task_type, max_state_tokens)
    choices = [truncate(choice, max_choice_tokens) for choice in choices]

    input_ids, span = tokenize_prompt(question, choices)
    position_ids = generate_position_ids(span)
    mask = attention_mask(span)

    # Read each choice's embedding at its LAST CONTENT token, not at the closing ">" of </option>
    choice_end_token_len = len(tokenizer.encode("</option>"))
    choice_read_idx = [end - choice_end_token_len for end in span["choices_end_idx"]]

    return {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_mask": mask,
        "choice_read_idx": choice_read_idx,
        "answer_end_idx": span["answer_end_idx"],
    }


# ---- Step 4: batching -----------------------------------------------------------------------------------
def collate_fn(batch):
    """
    pads tokens to the longest example in the batch and choices to the most choices in the batch. It returns input_ids, position_ids, the 4D attention_mask, choice_read_idx, choice_mask, answer_end_idx, task_type and labels.
    """
    B = len(batch)
    L = max(len(ex["input_ids"]) for ex in batch)        # pad tokens to the longest example in the batch
    C = max(len(ex["choice_read_idx"]) for ex in batch)  # pad choices to the most choices in the batch

    input_ids = torch.full((B, L), tokenizer.pad_token_id, dtype=torch.long)
    position_ids = torch.zeros((B, L), dtype=torch.long)
    # Padded query rows attend only to themselves (identity). A row that is all -inf would give NaN in softmax.
    allowed = torch.eye(L, dtype=torch.bool).repeat(B, 1, 1)
    choice_read_idx = torch.zeros((B, C), dtype=torch.long)
    choice_mask = torch.zeros((B, C), dtype=torch.bool)    # True = real choice, False = padded choice
    answer_end_idx = torch.zeros(B, dtype=torch.long)

    for b, ex in enumerate(batch):
        n, c = len(ex["input_ids"]), len(ex["choice_read_idx"])
        input_ids[b, :n] = torch.tensor(ex["input_ids"])
        position_ids[b, :n] = torch.tensor(ex["position_ids"])
        allowed[b, :n, :n] = torch.isfinite(ex["attention_mask"])   # 0 -> allowed, -inf -> blocked
        choice_read_idx[b, :c] = torch.tensor(ex["choice_read_idx"])
        choice_mask[b, :c] = True
        answer_end_idx[b] = ex["answer_end_idx"]

    # Additive float mask the model expects: 0 where allowed, -inf where blocked. Shape [B, 1, L, L]
    batch_mask = torch.zeros(B, 1, L, L)
    batch_mask[~allowed.unsqueeze(1)] = float("-inf")

    out = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_mask": batch_mask,
        "choice_read_idx": choice_read_idx,
        "choice_mask": choice_mask,
        "answer_end_idx": answer_end_idx,
        "task_type": torch.tensor([ex["task_type"] for ex in batch], dtype=torch.long),
    }
    if all(ex["label"] is not None for ex in batch):
        out["labels"] = torch.tensor([ex["label"] for ex in batch], dtype=torch.long)
    return out


# ---- Step 5: the model ----------------------------------------------------------------------------------
class SelfAttention(nn.Module):
    """Single-head, non-causal attention. Everything real can see everything real."""

    def __init__(self, hidden_dim, new_dim):
        super().__init__()
        self.new_dim = new_dim
        self.q = nn.Linear(hidden_dim, new_dim)
        self.k = nn.Linear(hidden_dim, new_dim)
        self.v = nn.Linear(hidden_dim, new_dim)
        self.o = nn.Linear(new_dim, hidden_dim)

    def forward(self, x, padding_mask):
        # x: [B, T, H], padding_mask: [B, T] (True = real slot)
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = q @ k.transpose(1, 2) / math.sqrt(self.new_dim)                  # [B, T, T]
        scores = scores.masked_fill(~padding_mask[:, None, :], float("-inf"))     # never attend to padded choices
        return self.o(torch.softmax(scores, dim=-1) @ v)


class AttentionBlock(nn.Module):
    """Standard transformer block: attention + MLP, both with layer norm and residual."""

    def __init__(self, hidden_dim, new_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = SelfAttention(hidden_dim, new_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, new_dim), nn.GELU(), nn.Linear(new_dim, hidden_dim))

    def forward(self, x, padding_mask):
        x = x + self.attn(self.norm1(x), padding_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class ChoiceHead(nn.Module):
    def __init__(self, hidden_dim=1024, new_dim=512, num_layers=2, num_task_types=len(TASK_TYPES)):
        super().__init__()
        self.new_dim = new_dim
        self.task_embedding = nn.Embedding(num_task_types, hidden_dim)   # choice / noul / score
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([AttentionBlock(hidden_dim, new_dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.answer_proj = nn.Linear(hidden_dim, new_dim)
        self.choice_proj = nn.Linear(hidden_dim, new_dim)

    def forward(self, choice_embeddings, answer_embedding, choice_mask, task_type):
        # choice_embeddings: [B, C, H], answer_embedding: [B, H], choice_mask: [B, C], task_type: [B]
        task_token = self.task_embedding(task_type).unsqueeze(1)                              # [B, 1, H]
        x = torch.cat([task_token, choice_embeddings, answer_embedding.unsqueeze(1)], dim=1)  # [B, C+2, H]
        x = self.input_norm(x)

        always_real = torch.ones_like(choice_mask[:, :1])                        # task token and answer slot
        padding_mask = torch.cat([always_real, choice_mask, always_real], dim=1)  # [B, C+2]
        for layer in self.layers:
            x = layer(x, padding_mask)
        x = self.final_norm(x)

        answer = self.answer_proj(x[:, -1])      # [B, D]
        choices = self.choice_proj(x[:, 1:-1])   # [B, C, D]
        logits = torch.einsum("bd,bcd->bc", answer, choices) / math.sqrt(self.new_dim)
        return logits.masked_fill(~choice_mask, float("-inf"))   # padded choices get zero probability


class BEVNetwork(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, input_ids, position_ids, attention_mask, choice_read_idx,
                choice_mask, answer_end_idx, task_type, **kwargs):   # **kwargs swallows "labels"
        hidden = self.backbone(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask.to(self.backbone.dtype),
            use_cache=False,
        ).last_hidden_state.float()                                   # [B, T, H]

        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        choice_embeddings = hidden[batch_idx[:, None], choice_read_idx]   # [B, C, H]
        answer_embedding = hidden[batch_idx, answer_end_idx]              # [B, H]

        # The head always runs in fp32: bf16 logits are too coarse for a stable loss
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self.head(choice_embeddings, answer_embedding, choice_mask, task_type)


# ---- Step 7: LoRA ---------------------------------------------------------------------------------------
def build_network(cfg):
    # Load Qwen's backbone (no lm_head): bf16, straight onto the device. Only the first num_layers are kept.
    base = AutoModel.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(device)
    base.layers = base.layers[:cfg["num_layers"]]
    base.config.num_hidden_layers = cfg["num_layers"]
    first = cfg["num_layers"] - cfg["lora_last_k"]
    layer_ids = "|".join(str(i) for i in range(first, cfg["num_layers"]))
    lora_config = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=rf".*layers\.({layer_ids})\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    )
    peft_backbone = get_peft_model(base, lora_config)   # freezes Qwen, adds trainable LoRA weights
    return BEVNetwork(peft_backbone, ChoiceHead(hidden_dim=base.config.hidden_size)).to(device)


# ---- Step 8 (only what inference needs) ------------------------------------------------------------------
def forward_batch(net, b):
    b = {k: v.to(device) for k, v in b.items()}
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = net(**b)
    return logits, b


def load_weights(net, weights_path):
    weights = load_file(weights_path)
    result = net.load_state_dict(weights, strict=False)   # strict=False: frozen Qwen weights aren't in the file
    assert not result.unexpected_keys, result.unexpected_keys
    assert set(weights) == {n for n, p in net.named_parameters() if p.requires_grad}, "checkpoint does not match the model"


# ---- Step 9: using the trained model --------------------------------------------------------------------
def load_model(preset):
    """Rebuild the network from checkpoints/<preset>.json and load checkpoints/<preset>.safetensors into it."""
    cfg = json.load(open(CHECKPOINT_DIR / f"{preset}.json"))
    network = build_network(cfg)
    load_weights(network, str(CHECKPOINT_DIR / f"{preset}.safetensors"))
    network.eval()
    network.cfg = cfg
    print(f"loaded {preset}")
    return network


@torch.no_grad()
def ask(network, state, question, choices=None, task="choice"):
    """
    task="choice": choices is a list of options, or a dict {name: description}
    task="noul":   yes/no question, no choices needed
    task="score":  choices is a list of levels ordered from lowest to highest
    Returns {choice: probability}, most likely first.
    """
    q = {"type": task}
    if task == "choice":
        q["criteria"] = choices if isinstance(choices, dict) else {c: "" for c in choices}
    elif task == "score":
        q["criteria"] = list(choices)
    texts, _ = question_to_choices(q)   # same formatting as in training

    enc = encode_example(state, question, texts, task, network.cfg["max_state_tokens"], network.cfg["max_choice_tokens"])
    network.eval()
    logits, _ = forward_batch(network, collate_fn([{**enc, "task_type": TASK_TYPES[task], "label": None}]))
    probs = logits[0].softmax(-1).tolist()
    names = ["No", "Yes"] if task == "noul" else list(q["criteria"])
    return dict(sorted(((n, round(p, 3)) for n, p in zip(names, probs)), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a trained JEV model on a few demo questions.")
    parser.add_argument("--preset", default="full", help='checkpoint name in checkpoints/: "smoke", "small" or "full"')
    args = parser.parse_args()

    network = load_model(args.preset)

    review = "The battery died after two days and support never replied to my emails."
    print(ask(network, review, "Is the customer happy with the product?", task="noul"))
    print(ask(network, review, "Which team should handle this?", ["billing", "technical support", "sales"]))
    print(ask(network, review, "How urgent is this ticket?", ["not urgent", "somewhat urgent", "very urgent"], task="score"))


# run with 
# source ~/Documents/Code/pytorch_cuda13/venv/bin/activate  
# python JEV.py --preset full