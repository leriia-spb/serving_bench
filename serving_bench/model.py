"""Экспорт BERT-base в ONNX: фиксированная длина (по умолчанию 128), динамический батч, на выходе pooler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import model_file, spec_file

BERT_ID = "google-bert/bert-base-uncased"


def export_bert(seq_len: int = 128, name: str | None = None, force: bool = False) -> dict:
    import torch
    from transformers import BertModel, logging as hf_logging

    from .engine import OnnxEngine

    hf_logging.set_verbosity_error()
    name = name or f"bert-base-{seq_len}"
    out, spec_path = model_file(name), spec_file(name)
    if out.exists() and spec_path.exists() and not force:
        return json.loads(spec_path.read_text(encoding="utf-8"))

    class Pooler(torch.nn.Module):
        def __init__(self, bert):
            super().__init__()
            self.bert = bert

        def forward(self, input_ids):
            return self.bert(input_ids=input_ids).pooler_output

    torch.manual_seed(0)
    bert = BertModel.from_pretrained(BERT_ID, attn_implementation="eager").eval()
    model = Pooler(bert)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokens = torch.randint(0, bert.config.vocab_size, (4, seq_len))
    # после экспорта модуль остаётся в train-режиме (dropout включён), поэтому эталон считаем до него
    with torch.inference_mode():
        reference = model(tokens).numpy()
    torch.onnx.export(
        model, torch.randint(0, bert.config.vocab_size, (1, seq_len)), str(out),
        input_names=["input_ids"], output_names=["output"],
        dynamic_axes={"input_ids": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    got = OnnxEngine(out, "cpu").run(tokens.numpy())
    spec = {
        "name": name, "source": BERT_ID, "seq_len": seq_len,
        "hidden": int(bert.config.hidden_size), "vocab": int(bert.config.vocab_size),
        "size_mb": round(out.stat().st_size / 1e6, 1),
        "parity_max_abs": float(np.abs(got - reference).max()),
    }
    spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return spec


def write_tiny_model(path: Path | str, seq_len: int = 8, vocab: int = 100, hidden: int = 4) -> Path:
    """Gather → ReduceMean → Tanh: настоящая ONNX-модель, чтобы гонять CPU-путь без BERT."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    emb = np.random.default_rng(0).standard_normal((vocab, hidden)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["emb", "input_ids"], ["x"], axis=0),
            helper.make_node("ReduceMean", ["x"], ["m"], axes=[1], keepdims=0),
            helper.make_node("Tanh", ["m"], ["output"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", seq_len])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", hidden])],
        [numpy_helper.from_array(emb, "emb")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path
