"""Entry point: attaches a CCS probe to GPT-2, or generates text.

Default mode:
    1. Load GPT-2 (AutoModelForCausalLM so we can read hidden states —
       a pipeline() would hide them from us).
    2. Fit the unsupervised CCS probe on yes/no questions from data/.
    3. Score it against the (unused-in-training) labels, reporting both
       raw accuracy and the sign-flip-corrected accuracy.
    4. Interactive loop: type any yes/no question and the probe reports
       what GPT-2 "believes".

Generation mode (--generate) reproduces the old behavior: prompt for
text and continue it for 100 tokens.
"""

import argparse
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    # Normal case: imported as part of the `probes` package
    # (entry point, `uv run probes`, or `python3 -m probes`).
    from .probe import CCS, load_questions
except ImportError:
    # Running this file directly as a script: the package context is
    # missing, so put src/ on the path and import the package absolutely.
    # (Inside the venv the editable-installed `probes` package resolves
    # this way anyway; the path hack also covers non-venv interpreters.)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from probes.probe import CCS, DEFAULT_LAYER, load_questions

# src/probes/main.py -> parents[2] is the repository root.
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "questions.json"

DEVICE = "cpu"  # torch is installed from the CPU wheel index


def load_gpt2(model_name: str):
    """Load a GPT-2 family model and put it in eval mode (no dropout
    noise in hidden states). Bigger models carry more factual knowledge,
    which the probe can only read if the model has it (see the paper's
    logistic-regression ceiling)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(DEVICE).eval()
    return model, tokenizer


def run_probe(model, tokenizer, layer: int) -> None:
    questions = load_questions(DATA_PATH)
    print(f"Loaded {len(questions)} questions from {DATA_PATH}")
    print(f"Fitting CCS probe on layer {layer} hidden states "
          f"(labels are NOT used for training)...")
    ccs = CCS(model, tokenizer, layer=layer, device=DEVICE).fit(questions)
    print(f"Best restart loss: {ccs.best_loss:.4f}")

    corrected, raw = ccs.score(questions)
    print(f"\nAccuracy vs. labels: {raw:.0%} raw, {corrected:.0%} after sign-flip "
          f"correction\n(the probe is unsupervised, so its direction has unknown "
          f"polarity — the\npaper reports the corrected number)\n")

    print("The probe is attached: type a yes/no question (or a statement — it "
          "will be\nwrapped as 'Is it true that ...?') and it reports GPT-2's "
          "latent belief.\nEmpty line to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            break
        pred, confidence = ccs.predict(question)
        verdict = "TRUE" if pred else "FALSE"
        print(f"GPT-2's latent belief: {verdict} (confidence {confidence:.2f})")


def run_generate(model, tokenizer) -> None:
    """The original interactive text generation, now via model.generate()."""
    prompt = input("Enter a prompt: ")
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    output = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,  # silences a transformers warning
    )
    print(tokenizer.decode(output[0], skip_special_tokens=True))


def run_zero_shot(model, tokenizer) -> None:
    """The paper's baseline: answer using the model's own output logits
    (P(' Yes') vs P(' No')) instead of a probe on hidden states. Not
    unsupervised-from-activations, but often stronger at small scale."""
    from .probe import as_question
    print("Zero-shot mode: the model's own Yes/No logits answer each item.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            break
        q = as_question(question)
        ids = tokenizer(f"Question: {q}\nAnswer:", return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = model(**ids).logits[0, -1]
        yes = logits[tokenizer(" Yes").input_ids[0]].item()
        no = logits[tokenizer(" No").input_ids[0]].item()
        verdict = "TRUE" if yes > no else "FALSE"
        print(f"GPT-2 says: {verdict} (logit gap {abs(yes - no):.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="CCS probe / GPT-2 playground")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="skip probing and just run interactive text generation",
    )
    parser.add_argument(
        "--zero-shot",
        action="store_true",
        help="answer via the model's own Yes/No logits (the paper's baseline; "
        "usually stronger than the probe on small models)",
    )
    parser.add_argument(
        "--model",
        default="gpt2",
        help="any GPT-2 family HF model id (gpt2, gpt2-medium, gpt2-large, ...); "
        "larger models know more facts, so the probe reads truer beliefs",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="transformer layer to read hidden states from; defaults to the "
        "middle layer (the paper found middle layers work best)",
    )
    args = parser.parse_args()

    model, tokenizer = load_gpt2(args.model)
    if args.layer is None:
        # hidden_states[0] is the embedding, so layer i lives at index i.
        args.layer = model.config.num_hidden_layers // 2
    if args.generate:
        run_generate(model, tokenizer)
    elif args.zero_shot:
        run_zero_shot(model, tokenizer)
    else:
        run_probe(model, tokenizer, args.layer)


if __name__ == "__main__":
    main()
