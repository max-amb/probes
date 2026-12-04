"""Fit a CCS probe (or run zero-shot / text generation) against GPT-2.

    uv run probes                     fit + score + interactive probing
    uv run probes --zero-shot         answer via the model's own Yes/No logits
    uv run probes --generate          interactive text generation
    uv run probes --model gpt2-medium --layer 12

See probe.py for how CCS works (arXiv:2212.03827).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoTokenizer, BatchEncoding, GPT2LMHeadModel, PreTrainedTokenizerBase

try:
    from .probe import CCS, as_question, load_questions
except ImportError:  # running the file directly: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from probes.probe import CCS, as_question, load_questions

DATA_PATH: Path = Path(__file__).resolve().parents[2] / "data" / "questions.json"
DEVICE: str = "cpu"  # torch is installed from the CPU wheel index


def load_model(name: str) -> tuple[GPT2LMHeadModel, PreTrainedTokenizerBase]:
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(name)
    model: GPT2LMHeadModel = GPT2LMHeadModel.from_pretrained(name).to(DEVICE).eval()  # type: ignore[arg-type]  # transformers stubs drop the classmethod binding
    return model, tokenizer


def run_probe(model: GPT2LMHeadModel, tokenizer: PreTrainedTokenizerBase,
              layer: int) -> None:
    questions = load_questions(DATA_PATH)
    print(f"Fitting CCS probe on layer {layer} (labels are not used for training)...")
    ccs = CCS(model, tokenizer, layer=layer, device=DEVICE).fit(questions)

    corrected, raw = ccs.score(questions)
    print(f"Accuracy: {corrected:.0%} sign-flip-corrected ({raw:.0%} raw)")
    print("Type a yes/no question (statements are wrapped for you); empty line quits.")
    while True:
        text = input("\nQuestion: ").strip()
        if not text:
            break
        belief, confidence = ccs.predict(text)
        print(f"GPT-2's latent belief: {'TRUE' if belief else 'FALSE'} "
              f"(confidence {confidence:.2f})")


def run_zero_shot(model: GPT2LMHeadModel, tokenizer: PreTrainedTokenizerBase) -> None:
    """Baseline: the model's own ' Yes'/' No' logits answer each item."""
    print("Zero-shot mode: the model's own Yes/No logits answer each item.")
    while True:
        text = input("\nQuestion: ").strip()
        if not text:
            break
        prompt: BatchEncoding = tokenizer(f"Question: {as_question(text)}\nAnswer:",
                                          return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits: Tensor = model(**prompt).logits[0, -1]
        yes, no = (logits[tokenizer(word).input_ids[0]].item() for word in (" Yes", " No"))
        print(f"GPT-2 says: {'TRUE' if yes > no else 'FALSE'} (logit gap {abs(yes - no):.2f})")


def run_generate(model: GPT2LMHeadModel, tokenizer: PreTrainedTokenizerBase) -> None:
    prompt = input("Enter a prompt: ")
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    output = model.generate(**inputs, max_new_tokens=100, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(output[0], skip_special_tokens=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="CCS probe / GPT-2 playground")
    parser.add_argument("--generate", action="store_true", help="interactive text generation")
    parser.add_argument("--zero-shot", action="store_true",
                        help="answer via Yes/No logits instead of the probe")
    parser.add_argument("--model", default="gpt2", help="any GPT-2 family HF model id")
    parser.add_argument("--layer", type=int, default=None,
                        help="layer to read hidden states from (default: middle layer)")
    args: argparse.Namespace = parser.parse_args()

    model, tokenizer = load_model(args.model)
    layer: int = args.layer if args.layer is not None else model.config.num_hidden_layers // 2
    if args.generate:
        run_generate(model, tokenizer)
    elif args.zero_shot:
        run_zero_shot(model, tokenizer)
    else:
        run_probe(model, tokenizer, layer)


if __name__ == "__main__":
    main()
