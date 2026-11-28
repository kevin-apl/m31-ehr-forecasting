"""Architecture views of the fine-tuned transformer, written to outputs/architecture/.

    uv run python scripts/plot_architecture.py
    uv run python scripts/plot_architecture.py --checkpoint finetune_pretrained_genomics_s0.pt

Writes a torchinfo layer table (summary.txt), a torchview graph (graph.svg, needs Graphviz: brew install
graphviz) and an ONNX export (gpt.onnx + gpt.onnx.data, open with Netron: uvx netron outputs/architecture/gpt.onnx).
The model is traced on one random timeline of --length tokens, so shown sequence sizes are that length, not
max_len. Only the classification path is drawn; the pretraining head (lm_logits, tied to the token
embedding) is not part of this forward pass.
"""

import argparse

import torch
import torch.nn as nn
from torchinfo import summary
from torchview import draw_graph

from ehrfc import paths
from ehrfc.model import GPT

CKPT_DIR = paths.REPO_ROOT / "checkpoints"
OUT = paths.REPO_ROOT / "outputs" / "architecture"


class Classifier(nn.Module):
    """The fine-tuning forward pass as one module, so the tools trace hidden() and classify() together."""

    def __init__(self, model: GPT):
        super().__init__()
        self.m = model

    def forward(self, tokens, ages, lengths):
        return self.m.classify(self.m.hidden(tokens, ages), lengths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="finetune_pretrained_multianchor_s0.pt")
    ap.add_argument("--length", type=int, default=32)
    args = ap.parse_args()

    gpt = GPT.from_checkpoint(torch.load(CKPT_DIR / args.checkpoint, map_location="cpu", weights_only=False))
    model = Classifier(gpt).eval()
    cfg, T = gpt.cfg, args.length
    x = (torch.randint(0, cfg.vocab_size, (1, T)), torch.randint(0, cfg.n_ages, (1, T)), torch.tensor([T]))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{args.checkpoint}: {cfg}")

    table = summary(model, input_data=list(x), depth=4, verbose=0)
    (OUT / "summary.txt").write_text(f"{args.checkpoint}: {cfg}\n{table}\n")
    print(table)

    graph = draw_graph(model, input_data=list(x), depth=3, expand_nested=True).visual_graph
    graph.render(OUT / "graph", format="svg", cleanup=True)

    torch.onnx.export(model, x, OUT / "gpt.onnx", input_names=["tokens", "ages", "lengths"], output_names=["logits"])
    print(f"wrote summary.txt, graph.svg, gpt.onnx to {OUT}")


if __name__ == "__main__":
    main()
