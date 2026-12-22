"""Check GGUF conversion and verification without loading a model or requiring CUDA."""
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import museglimmer_gguf as mg  # noqa: E402
from model_file import ModelWriter  # noqa: E402


class NativeLayouts(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = pathlib.Path(self.directory.name) / "blocks"

    def part(self, array):
        self.path.write_bytes(b"prefix" + array.tobytes())
        return self.path, 6, array.nbytes

    def test_rotary(self):
        x = np.random.default_rng(17).integers(256, size=(2, 128, 110), dtype=np.uint8)
        p = self.part(x)
        expected = np.concatenate([x[:, ::2], x[:, 1::2]], axis=1)
        self.assertEqual(mg.split_half_rows(p, 256), expected.tobytes())
        with self.assertRaises(ValueError):
            mg.split_half_rows(p, 127)

    def test_features(self):
        x = np.random.default_rng(17).integers(256, size=(256, 5, 144), dtype=np.uint8)
        p = self.part(x)
        result = [b"".join(part.chunks) for part in mg.feature_blocks(p, 256)]
        self.assertEqual(result, [x[:, i, :].tobytes() for i in range(5)])
        with self.assertRaises(ValueError):
            list(mg.feature_blocks(p, 512))

    def test_tensor_types_and_shapes(self):
        def tensor(name, typ, *shape):
            return SimpleNamespace(name=name, type_id=typ, shape=shape)

        head = tensor("output.weight", 14, 6656, 202048)
        for tensors, draft, msg in [
            ([head], False, "missing tensor"),
            ([head, head], False, "duplicate tensor"),
            ([tensor("output.weight", 15, 6656, 202048)], False, "unexpected"),
            ([tensor("fc.weight", 12, 6656, 33280)], True, "unexpected"),
            ([tensor("fc.weight", 21, 33280, 6656)], True, "unexpected"),
            ([tensor("selector_hidden.weight", 15, 6656, 256)], True, "unexpected"),
        ]:
            with self.subTest(tensors=tensors), self.assertRaisesRegex(ValueError, msg):
                mg.check_tensors(SimpleNamespace(tensors=tensors), draft)

    def test_mixed_gsq_types_and_quantized_drafter_are_accepted(self):
        def tensor(name, typ, *shape):
            return SimpleNamespace(name=name, type_id=typ, shape=shape)

        h, f, v = 6656, 19968, 202048
        layers = {"attn_q.weight": (11, h, 4096), "attn_k.weight": (8, h, 256), "attn_v.weight": (8, h, 256),
                  "attn_output.weight": (18, 4096, h), "ffn_gate.weight": (10, h, f), "ffn_up.weight": (16, h, f),
                  "ffn_down.weight": (19, f, h), "attn_norm.weight": (0, h), "ffn_norm.weight": (0, h),
                  "attn_q_norm.weight": (0, 128), "attn_k_norm.weight": (0, 128), "attn_gate.weight": (23, h, 4096),
                  "post_attention_norm.weight": (0, h), "post_ffw_norm.weight": (0, h)}
        tensors = [tensor("output.weight", 23, h, v), tensor("output_norm.weight", 0, h),
                   tensor("token_embd.weight", 30, h, v)]
        tensors += [tensor(f"blk.{i}.{k}", t, *s) for i in range(52) for k, (t, *s) in layers.items()]
        mg.check_tensors(SimpleNamespace(tensors=tensors), False)

        dlayers = {"attn_q.weight": (12, h, 4096), "attn_k.weight": (12, h, 1024), "attn_v.weight": (14, h, 1024),
                   "attn_output.weight": (12, 4096, h), "ffn_gate.weight": (12, h, f), "ffn_up.weight": (12, h, f),
                   "ffn_down.weight": (14, f, h), "attn_norm.weight": (0, h), "ffn_norm.weight": (0, h),
                   "attn_q_norm.weight": (0, 128), "attn_k_norm.weight": (0, 128),
                   "attn_conv_base": (0, h, 2, 2), "attn_conv_proj.weight": (12, h, 1664),
                   "ffn_conv_base": (0, h, 2, 2), "ffn_conv_proj.weight": (12, h, 1664)}
        dtensors = [tensor("enc.output_norm.weight", 0, h, 1, 1, 1), tensor("fc.weight", 12, 5 * h, h, 1, 1),
                    tensor("output_norm.weight", 0, h, 1, 1, 1),
                    tensor("selector_hidden.weight", 12, h, 256, 1, 1),
                    tensor("selector_predecessor.weight", 12, 256, v, 1, 1),
                    tensor("selector_successor.weight", 12, 256, v, 1, 1)]
        dtensors += [tensor(f"blk.{i}.{k}", t, *s) for i in range(5) for k, (t, *s) in dlayers.items()]
        mg.check_tensors(SimpleNamespace(tensors=dtensors), True)

    def test_verify(self):
        path = str(self.path.with_suffix(".basalt"))
        part = self.part(np.arange(8, dtype=np.uint8))
        writer = ModelWriter(path)
        writer.add_parts("gguf", [part])
        meta = {"name": "test", "arch": "museglimmer", "gguf_kv": {"general.name": "test"},
                "tensors": {"x": {"offset": 0, "bytes": 8}}}
        writer.add_bytes("meta", json.dumps(meta).encode())
        writer.close()

        def verify():
            mg.verify(path, {"x": {"bytes": 8}}, [part], {}, [])

        verify()
        self.part(np.zeros(8, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "tensor mismatch"):
            verify()
        start, _ = mg.ModelFile(path, one_file=True).section("gguf")
        with open(path, "r+b") as f:
            f.seek(start)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify()


if __name__ == "__main__":
    unittest.main()
