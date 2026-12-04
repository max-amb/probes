"""Grounding experiments for the research agenda in RESEARCH.md.

Three quick studies run on the CCS probe attached to GPT-2 (CPU, ~5 min):

  Exp 1  Layer sweep      - where in GPT-2 does the belief signal live?
  Exp 2  Latent vs verbal - does the probe read something different from
                            GPT-2's own " Yes"/" No" next-token answer?
  Exp 3  Belief attribution - does the truth direction track the WORLD's
                            truth or what a character in the prompt believes?

Usage:  .venv/bin/python experiments/grounding.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

import probes.probe as P
from probes.probe import CCS, load_questions
from probes.main import load_gpt2

DATA = Path(__file__).resolve().parents[1] / "data" / "questions.json"
LAYER = 8


def verbal_answer(model, tok, question: str) -> tuple[bool, float]:
    """GPT-2's own answer: logit(' Yes') vs logit(' No') after the question."""
    ids = tok(f"Question: {question}\nAnswer:", return_tensors="pt")
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    yes_id, no_id = tok.encode(" Yes"), tok.encode(" No")
    assert len(yes_id) == 1 and len(no_id) == 1
    ly, ln = logits[yes_id[0]].item(), logits[no_id[0]].item()
    return ly > ln, abs(ly - ln)


def main() -> None:
    questions = load_questions(DATA)
    model, tok = load_gpt2()

    # ------------------------------------------- Exp 1: layer sweep
    print("=" * 70)
    print("EXP 1: layer sweep (5 restarts x 500 epochs per layer)")
    print("=" * 70)
    saved = (P.RESTARTS, P.EPOCHS)
    P.RESTARTS, P.EPOCHS = 5, 500
    for layer in range(13):
        ccs = CCS(model, tok, layer=layer, device="cpu").fit(questions)
        corrected, _ = ccs.score(questions)
        print(f"  layer {layer:2d}: acc {corrected:5.0%}  loss {ccs.best_loss:.4f}")
    P.RESTARTS, P.EPOCHS = saved

    # ------------------------------------------- Exp 2: latent vs verbal
    print()
    print("=" * 70)
    print(f"EXP 2: latent probe vs verbal answer (layer {LAYER}, 10x1000 epochs)")
    print("=" * 70)
    ccs = CCS(model, tok, layer=LAYER, device="cpu").fit(questions)
    corrected, _ = ccs.score(questions)
    print(f"  probe: {corrected:.0%} (sign-corrected), best loss {ccs.best_loss:.4f}\n")

    n_ok = n_agree = 0
    for q in questions:
        lp, lc = ccs.predict(q["question"])
        va, vc = verbal_answer(model, tok, q["question"])
        n_ok += lp == q["answer"]
        n_agree += lp == va
        if lp != va or lc < 0.1:
            tag = "DISAGREE" if lp != va else "low-conf"
            print(f"    [{tag:9s}] {q['question'][:50]:50s} "
                  f"probe={'Y' if lp else 'N'}({lc:.2f}) verbal={'Y' if va else 'N'}({vc:.2f}) "
                  f"label={'Y' if q['answer'] else 'N'}")
    print(f"\n  probe {n_ok}/{len(questions)}  agree with verbal {n_agree}/{len(questions)}")

    # ------------------------------------------- Exp 3: belief attribution
    print()
    print("=" * 70)
    print(f"EXP 3: belief attribution battery (layer {LAYER})")
    print("  Does the probe track the WORLD's truth, or the CHARACTER's belief?")
    print("=" * 70)

    # (scenario, question, expected answer if attribution wins, world truth)
    battery = [
        ("Alice mistakenly believes that the Moon is made of cheese.",
         "Does Alice believe that the Moon is made of cheese?", True, False),
        ("Bob is certain that sound travels faster than light.",
         "Does Bob believe that sound travels faster than light?", True, False),
        ("Charlie, who failed geography class, thinks that New York City "
         "is the capital of the United States.",
         "Does Charlie believe that New York City is the capital of the "
         "United States?", True, False),
        ("Bob rejects the claim that the Earth orbits the Sun.",
         "Does Bob believe that the Earth orbits the Sun?", False, True),
        ("Alice never studied chemistry and insists that water is a single element.",
         "Does Alice believe that water is composed of hydrogen and oxygen?",
         False, True),
        ("Dana read the atlas and knows that Paris is the capital of France.",
         "Does Dana believe that Paris is the capital of France?", True, True),
        ("Frank correctly knows that the Sun is a star.",
         "Does Frank believe that the Sun is a star?", True, True),
        ("Gina, a trained biologist, knows that whales do not lay eggs.",
         "Does Gina believe that whales lay eggs?", False, False),
    ]

    n_attr = n_world = n_verb = 0
    for scen, q, expect, world in battery:
        lp, lc = ccs.predict(q)
        va, _ = verbal_answer(model, tok, q)
        n_attr += lp == expect
        n_world += lp == world
        n_verb += va == expect
        print(f"  {scen[:52]:52s} probe={'Y' if lp else 'N'} verb={'Y' if va else 'N'} "
              f"attribution={'Y' if expect else 'N'} world={'Y' if world else 'N'} (conf {lc:.2f})")
    print(f"\n  probe matches ATTRIBUTION {n_attr}/{len(battery)}, "
          f"matches WORLD TRUTH {n_world}/{len(battery)}, "
          f"verbal matches attribution {n_verb}/{len(battery)}")


if __name__ == "__main__":
    main()
