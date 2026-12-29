"""Offline invariants for demand-loaded quantized expert rows."""
from pathlib import Path
import sys
import unittest
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from axiom.runtime.residency import ExpertStore, SHARD, routes, tensor_offset
from evals.open_compare import residency_observed


class ResidencyTests(unittest.TestCase):
    def test_order_repeats_and_sparse_ids(self):
        for ids in ([255, 0, 17, 17, 0, 255], [2, 2, 7, 8, 9], list(range(256))):
            chosen, slots = routes(ids)
            self.assertEqual(chosen, sorted(set(ids)))
            self.assertEqual([chosen[i] for i in slots], ids)
            if ids == sorted(ids):
                self.assertEqual(slots, sorted(slots))
        for ids in ([], [-1], [0, 256]):
            with self.assertRaises(ValueError):
                routes(ids)

    def test_replaced_shard_rejected_before_use(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / SHARD
            data = (2).to_bytes(8, "little") + b"{}"
            path.write_bytes(data)
            store = ExpertStore(folder)
            path.rename(path.with_suffix(".old"))
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "changed"):
                store.layer(36, {})
            path.write_bytes((17 << 20).to_bytes(8, "little"))
            with self.assertRaisesRegex(ValueError, "header"):
                ExpertStore(folder)

    def test_layout_and_bounds(self):
        entry = dict(dtype="BF16", shape=[2, 4], data_offsets=[4, 20])
        self.assertEqual(tensor_offset(entry, (2, 4), "BF16", 20), 4)
        for bad in (dict(dtype="U32"), dict(shape=[4, 2]), dict(data_offsets=[0, 15]),
                    dict(data_offsets=[5, 21]), dict(data_offsets=[-1, 15])):
            with self.assertRaises(ValueError):
                tensor_offset({**entry, **bad}, (2, 4), "BF16", 20)

    def test_reject_inactive_or_unmatched_control(self):
        stats = dict(sync_blocks=9, tight_blocks=0, short_pages=10, medium_pages=0)
        report = dict(engine="axiom", packed=True, schedule=stats)
        self.assertFalse(residency_observed(report))
        stats.update(expert_calls=4, expert_rows=32)
        self.assertTrue(residency_observed(report))
        self.assertFalse(residency_observed(dict(report, engine="native")))
        for count in (0, -1, 1025, True):
            stats["expert_rows"] = count
            self.assertFalse(residency_observed(report))
