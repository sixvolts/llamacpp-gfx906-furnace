#!/usr/bin/env python3
"""Offline unit tests for fork-specific Python divergences from mainline llama.cpp.

Covers:
  - gguf-py fork constants, writer methods, and tensor mappings
  - scripts/moe-cache-tune.py (--ple, --shard, model_files, expert_mib)
  - conversion/qwen4exp.py & conversion/qwen.py static + optional live-import sanity
  - scripts/draft-vocab/build-draft-vocab.py (when present in repo) synthetic GGUF vocab slicing
"""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
sys.path.insert(0, str(REPO_ROOT))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestGgufForkConstants(unittest.TestCase):
    def test_dflash_dspark_constants(self):
        import gguf
        from gguf.constants import Keys, MODEL_ARCH, MODEL_TENSOR

        self.assertTrue(hasattr(Keys.LLM, "SELECTOR_SOFTCAP_AFTER_CORRECTION"))
        self.assertTrue(hasattr(Keys.LLM, "HAS_MARKOV_CONTEXT"))
        self.assertTrue(hasattr(MODEL_ARCH, "DFLASH"))
        self.assertTrue(hasattr(MODEL_TENSOR, "DSPARK_JOINT_PROJ"))
        self.assertTrue(hasattr(MODEL_TENSOR, "DFLASH_ATTN_CONV_BASE"))
        self.assertFalse(hasattr(Keys.SSM, "GATE_SILU"), "dead SSM.GATE_SILU must stay removed")

        # Verify GGUFWriter methods exist and write cleanly to a temp file
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "tiny.gguf"
            w = gguf.GGUFWriter(out, "dflash")
            w.add_selector_softcap_after_correction(True)
            w.add_has_markov_context(True)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.close()

            r = gguf.GGUFReader(out)
            self.assertIn("dflash.selector_softcap_after_correction", r.fields)
            self.assertIn("dflash.has_markov_context", r.fields)
            self.assertTrue(bool(r.fields["dflash.selector_softcap_after_correction"].contents()))
            self.assertTrue(bool(r.fields["dflash.has_markov_context"].contents()))


class TestMoeCacheTune(unittest.TestCase):
    def test_shard_args_and_model_files(self):
        mod = load_module("moe_cache_tune", REPO_ROOT / "scripts" / "moe-cache-tune.py")

        args = ["-m", "/tmp/base-00001-of-00002.gguf", "--ple", "/tmp/ple.gguf", "--shard", "/tmp/ov.gguf"]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLAMA_ARG_SHARD", None)
            shards = mod.shard_args(args)
        self.assertEqual(shards, ["/tmp/ple.gguf", "/tmp/ov.gguf"])

        import gguf
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            s1 = tdp / "m-00001-of-00003.gguf"
            s2 = tdp / "m-00002-of-00003.gguf"
            s3 = tdp / "m-00003-of-00003.gguf"
            ple_override = tdp / "ple-override.gguf"

            for p, tname in [
                (s1, "blk.0.ffn_gate_exps.weight"),
                (s2, "blk.1.ffn_down_exps.weight"),
                (s3, "per_layer_token_embd.weight"),
                (ple_override, "per_layer_token_embd.weight"),
            ]:
                w = gguf.GGUFWriter(p, "qwen4exp")
                w.add_tensor(tname, np.zeros((32, 32), dtype=np.float32))
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()

            self.assertTrue(mod.is_ple_only(str(s3)))
            self.assertTrue(mod.is_ple_only(str(ple_override)))
            self.assertFalse(mod.is_ple_only(str(s1)))

            # Passing an external PLE-only override should drop the backbone PLE-only shard (s3)
            # and append ple_override
            files = mod.model_files(str(s1), [str(ple_override)])
            self.assertEqual(files, [str(s1), str(s2), str(ple_override)])

            mib = mod.expert_mib(str(s1), [str(ple_override)])
            self.assertGreater(mib, 0.0)


class TestConversionForks(unittest.TestCase):
    def test_qwen_rope_bias_and_qwen4exp_ast(self):
        qwen_py = REPO_ROOT / "conversion" / "qwen.py"
        qwen4exp_py = REPO_ROOT / "conversion" / "qwen4exp.py"
        self.assertTrue(qwen_py.is_file(), f"missing {qwen_py}")
        self.assertTrue(qwen4exp_py.is_file(), f"missing {qwen4exp_py}")

        # Always verify syntax & key fork symbols via AST (works offline without transformers)
        qwen_tree = ast.parse(qwen_py.read_text(encoding="utf-8"), filename=str(qwen_py))
        qwen4_tree = ast.parse(qwen4exp_py.read_text(encoding="utf-8"), filename=str(qwen4exp_py))

        qwen4_classes = {n.name for n in ast.walk(qwen4_tree) if isinstance(n, ast.ClassDef)}
        self.assertIn("Qwen4ExpTextModel", qwen4_classes)

        rope_suffixes: list[str] = []
        for node in ast.walk(qwen_tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "_ROPE_PERMUTE_SUFFIXES":
                        if isinstance(node.value, (ast.Tuple, ast.List)):
                            rope_suffixes = [
                                elt.value for elt in node.value.elts
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                            ]
        self.assertIn("self_attn.q_proj.bias", rope_suffixes)
        self.assertIn("self_attn.k_proj.bias", rope_suffixes)

        # If transformers & torch are available, also verify live import
        if importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"):
            from conversion import qwen, qwen4exp
            self.assertTrue(hasattr(qwen4exp, "Qwen4ExpTextModel"))
            self.assertIn("self_attn.q_proj.bias", qwen.DFlashModel._ROPE_PERMUTE_SUFFIXES)


class TestBuildDraftVocab(unittest.TestCase):
    def test_synthetic_mtp_vocab_slice(self):
        script = REPO_ROOT / "scripts" / "draft-vocab" / "build-draft-vocab.py"
        if not script.exists():
            self.skipTest("build-draft-vocab.py not present in this fork")

        import gguf
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tgt = tdp / "target.gguf"
            dft = tdp / "draft.gguf"
            out = tdp / "draft-sliced.gguf"
            ranking = tdp / "ranking.txt"

            n_vocab, n_embd = 32, 16
            toks = [f"tok{i}" for i in range(n_vocab)]
            scores = [0.0] * n_vocab
            ttypes = [1] * n_vocab
            ttypes[0] = 3  # control token (non-normal, always kept)

            def write_fake(path: Path, is_draft: bool):
                w = gguf.GGUFWriter(path, "qwen35")
                w.add_token_list(toks)
                w.add_token_scores(scores)
                w.add_token_types(ttypes)
                w.add_block_count(1)
                w.add_embedding_length(n_embd)
                if is_draft:
                    w.add_uint32("qwen35.nextn_predict_layers", 1)
                    w.add_tensor(
                        "blk.0.nextn.shared_head_head.weight",
                        np.arange(n_vocab * n_embd, dtype=np.float32).reshape(n_vocab, n_embd),
                    )
                else:
                    w.add_tensor(
                        "output.weight",
                        np.arange(n_vocab * n_embd, dtype=np.float32).reshape(n_vocab, n_embd),
                    )
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()

            write_fake(tgt, False)
            write_fake(dft, True)
            ranking.write_text("\n".join(str(i) for i in reversed(range(1, n_vocab))) + "\n")

            res = subprocess.run(
                [sys.executable, str(script), str(dft), str(tgt), str(out), "--k", "12", "--ranking", str(ranking)],
                capture_output=True, text=True, timeout=60, check=False,
            )
            self.assertEqual(res.returncode, 0, f"stderr: {res.stderr}\nstdout: {res.stdout}")
            r = gguf.GGUFReader(out)
            names = {t.name: t for t in r.tensors}
            self.assertIn("d2t", names)
            self.assertEqual(int(names["d2t"].shape[0]), 12)
            # Token 0 (control) must always be preserved, and copied rows must match target output.weight
            d2t_vals = [int(x) for x in names["d2t"].data]
            self.assertIn(0, d2t_vals)
            self.assertIn("blk.0.nextn.shared_head_head.weight", names)
            sliced_head = np.array(names["blk.0.nextn.shared_head_head.weight"].data).reshape(12, n_embd)
            full_head = np.arange(n_vocab * n_embd, dtype=np.float32).reshape(n_vocab, n_embd)
            np.testing.assert_allclose(sliced_head, full_head[d2t_vals], atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
