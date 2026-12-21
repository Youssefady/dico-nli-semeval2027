"""Export the RoBERTa-base encoder shipped inside spaCy's `en_core_web_trf` 3.8.0 pipeline
into a standard Hugging Face `RobertaModel` + `RobertaTokenizerFast` directory.

Why: the encoder is distributed via GitHub/PyPI-installable wheels, so this route
works in environments where huggingface.co is not reachable, and it is fully
version-pinned. NOTE: these weights are RoBERTa-base (Liu et al., 2019) further
fine-tuned by Explosion on OntoNotes tagging/parsing/NER, i.e. not identical to
the vanilla `roberta-base` checkpoint on the Hugging Face Hub.

The script verifies the conversion numerically (max abs diff of hidden states).

Usage: python scripts/convert_spacy_roberta.py --out models/spacy-roberta-base
"""
from __future__ import annotations

import argparse
import json
import tempfile
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/spacy-roberta-base")
    a = ap.parse_args()
    import spacy
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

    nlp = spacy.load("en_core_web_trf")
    tmodel, enc = None, None
    for n in nlp.get_pipe("transformer").model.walk():
        if n.shims:
            tmodel = n.shims[0]._model
        if n.name == "byte_bpe_encoder":
            enc = n.attrs["byte_bpe_processor"]
    sd = tmodel.state_dict()
    L = 12
    cfg = RobertaConfig(vocab_size=50265, hidden_size=768, num_hidden_layers=L, num_attention_heads=12,
                        intermediate_size=3072, max_position_embeddings=514, type_vocab_size=1,
                        layer_norm_eps=1e-5, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    hf = RobertaModel(cfg, add_pooling_layer=False)
    new = {}
    p = "curated_encoder."
    e = p + "embeddings.inner."
    new["embeddings.word_embeddings.weight"] = sd[e + "word_embeddings.weight"]
    new["embeddings.position_embeddings.weight"] = sd[e + "position_embeddings.weight"]
    new["embeddings.token_type_embeddings.weight"] = sd[e + "token_type_embeddings.weight"]
    new["embeddings.LayerNorm.weight"] = sd[e + "layer_norm.weight"]
    new["embeddings.LayerNorm.bias"] = sd[e + "layer_norm.bias"]
    for i in range(L):
        s = f"{p}layers.{i}."
        t = f"encoder.layer.{i}."
        w, b = sd[s + "mha.input.weight"], sd[s + "mha.input.bias"]
        for j, name in enumerate(["query", "key", "value"]):
            new[t + f"attention.self.{name}.weight"] = w[j * 768:(j + 1) * 768]
            new[t + f"attention.self.{name}.bias"] = b[j * 768:(j + 1) * 768]
        new[t + "attention.output.dense.weight"] = sd[s + "mha.output.weight"]
        new[t + "attention.output.dense.bias"] = sd[s + "mha.output.bias"]
        new[t + "attention.output.LayerNorm.weight"] = sd[s + "attn_output_layernorm.weight"]
        new[t + "attention.output.LayerNorm.bias"] = sd[s + "attn_output_layernorm.bias"]
        new[t + "intermediate.dense.weight"] = sd[s + "ffn.intermediate.weight"]
        new[t + "intermediate.dense.bias"] = sd[s + "ffn.intermediate.bias"]
        new[t + "output.dense.weight"] = sd[s + "ffn.output.weight"]
        new[t + "output.dense.bias"] = sd[s + "ffn.output.bias"]
        new[t + "output.LayerNorm.weight"] = sd[s + "ffn_output_layernorm.weight"]
        new[t + "output.LayerNorm.bias"] = sd[s + "ffn_output_layernorm.bias"]
    missing, unexpected = hf.load_state_dict(new, strict=False)
    missing = [m for m in missing if "position_ids" not in m]
    assert not missing and not unexpected, (missing, unexpected)

    # tokenizer files
    tmp = Path(tempfile.mkdtemp())
    (tmp / "vocab.json").write_text(json.dumps(enc.vocab if isinstance(enc.vocab, dict) else enc.vocab()))
    merges = enc.merges if not callable(enc.merges) else enc.merges()
    (tmp / "merges.txt").write_text("#version: 0.2\n" + "\n".join(f"{x} {y}" for x, y in merges) + "\n")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, decoders
    from transformers import PreTrainedTokenizerFast
    vocab = enc.vocab if isinstance(enc.vocab, dict) else enc.vocab()
    bpe = models.BPE(vocab=vocab, merges=[tuple(m) for m in merges])
    core = Tokenizer(bpe)
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    core.decoder = decoders.ByteLevel()
    core.post_processor = processors.RobertaProcessing(("</s>", vocab["</s>"]), ("<s>", vocab["<s>"]),
                                                       add_prefix_space=True, trim_offsets=True)
    tok = PreTrainedTokenizerFast(tokenizer_object=core, bos_token="<s>", eos_token="</s>", sep_token="</s>",
                                  cls_token="<s>", unk_token="<unk>", pad_token="<pad>", mask_token="<mask>")
    # sanity: identical piece ids to spaCy's own byte-BPE encoder
    probe = "A gray cat sleeps on the red winter coat"
    ours_ids = tok(probe)["input_ids"]
    spacy_ids = list(enc.encode_as_ids(" " + probe)) if hasattr(enc, "encode_as_ids") else None
    print("[convert] ids ours ", ours_ids)
    print("[convert] ids spaCy", spacy_ids)

    # numerical check against the curated-transformers implementation
    hf.eval()
    tmodel.eval()
    text = "A gray cat sleeps on the red winter coat"
    ids = tok(text, return_tensors="pt")["input_ids"]
    assert ids.shape[1] > 8, "tokenizer broken"
    with torch.no_grad():
        ours = hf(input_ids=ids).last_hidden_state
        ref = tmodel.curated_encoder(ids, attention_mask=None)
        ref = ref.last_hidden_layer_states
    diff = (ours - ref).abs().max().item()
    print(f"[convert] max |hf - curated| = {diff:.2e}")
    assert diff < 1e-3, "conversion mismatch"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hf.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"[convert] saved to {out}")


if __name__ == "__main__":
    main()
