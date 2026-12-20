#!/usr/bin/env python3
"""CPU verification suite for Atlas KV Geometry & Eviction Falsifier.

Validates Conway-Sloane ``D_4``/``E_8`` and Walsh-Hadamard mathematical
invariants, gnomonic cube-map equivalence to per-block absmax scalar ``Z``,
Fischer PVQ combinatorial bitrates, sealed evidence JSON integrity, absence
of private host path leaks, and the repository ``SHA256SUMS.txt`` manifest.
"""
import hashlib
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


class TestPolytopeAndVaultInvariants(unittest.TestCase):
    """Unit tests for CPU lattice math and sealed evidence integrity."""

    def test_conway_sloane_d4_e8_and_hadamard(self) -> None:
        """Verify ``D_4``/``E_8`` shaping gains and Hadamard orthogonality."""
        import pvft_d4_e8_polytope_kv_v100 as mod

        res = mod.run_lattice_math_selftest()
        self.assertTrue(res["all_invariants_pass"])
        self.assertLess(res["D4_vs_Z4_mse_pct"], -7.0)
        self.assertLess(res["E8_vs_Z8_mse_pct"], -13.0)
        self.assertLess(res["hadamard_256_orth_err"], 1e-5)

    def test_cubemap_redundancy_and_pvq_budget(self) -> None:
        """Verify cube-map equivalence to block-8 scalar Z and PVQ rates."""
        import torch
        import pvft_d4_e8_polytope_kv_v100 as mod

        g = torch.Generator().manual_seed(7)
        x = torch.randn((1, 2, 16, 64), generator=g)
        q_blk, _ = mod.quantize_scalar_blk(
            x, d=8, bits=2, use_hadamard=False
        )
        q_cm, bpd_cm = mod.quantize_cubemap_gnomonic(
            x, d=8, bits=2, use_hadamard=False
        )
        self.assertLess(float((q_blk - q_cm).abs().max().item()), 1e-6)
        self.assertAlmostEqual(bpd_cm, 2.25, places=4)

        _, bpd_k6 = mod.quantize_pvq_l1_pyramid(
            x, d=8, k_budget=6, use_hadamard=False
        )
        _, bpd_k16 = mod.quantize_pvq_l1_pyramid(
            x, d=8, k_budget=16, use_hadamard=False
        )
        self.assertLess(bpd_k6, 1.85)
        self.assertLess(bpd_k16, 3.00)

    def test_sealed_json_results_and_zero_private_leaks(self) -> None:
        """Confirm all sealed evidence JSONs parse cleanly with no leaks."""
        expected = [
            "results/pvft_d4_e8_polytope_kv_01_results.json",
            "results/pvft_mall_kv_01_4b_results.json",
            "results/pvft_inverse_anchor_kv_01_results.json",
            "results/brine_pool_kv_falsifications_20261219.json",
        ]
        for rel in expected:
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            txt = p.read_text(encoding="utf-8")
            obj = json.loads(txt)
            self.assertIsInstance(obj, dict)
            for forbidden in ("/home/", "orwel", "wtatum"):
                self.assertNotIn(
                    forbidden, txt.lower(), f"Leak {forbidden} in {rel}"
                )

    def test_key_numbers_match_reported_verdicts(self) -> None:
        """Confirm sealed JSON verdicts match headline reported metrics."""
        poly_p = ROOT / "results/pvft_d4_e8_polytope_kv_01_results.json"
        poly = json.loads(poly_p.read_text(encoding="utf-8"))
        self.assertEqual(
            poly["kill_gates"]["G6_CUBEMAP_GNOMONIC_BEATS_MATCHED_BLK8_Z"][
                "verdict"
            ],
            "FALSIFIED",
        )
        self.assertAlmostEqual(
            poly["kill_gates"]["G3_HAD_E8_MATCHED_BPE_BEATS_HAD_Z"][
                "e8_mse_cut_b2_pct"
            ],
            15.32,
            places=2,
        )

        mall_p = ROOT / "results/pvft_mall_kv_01_4b_results.json"
        mall = json.loads(mall_p.read_text(encoding="utf-8"))
        self.assertEqual(
            mall["kill_gates"][
                "G3_STRIPMALL_PVS_BAY_BEATS_ALL_ENCLOSED_25PCT"
            ]["verdict"],
            "SURVIVED",
        )
        self.assertAlmostEqual(
            mall["kill_gates"]["G1B_NONSINK_DEAD_MALL_COEXTINCTION"][
                "damage_ratio_nonsink_anchor_vs_peripheral"
            ],
            0.11,
            places=2,
        )

        inv_p = ROOT / "results/pvft_inverse_anchor_kv_01_results.json"
        inv = json.loads(inv_p.read_text(encoding="utf-8"))
        self.assertEqual(
            inv["kill_gates"][
                "G1_OPPOSITE_SIGNAL_SURVIVES_POSITION_DECONFOUND"
            ]["verdict"],
            "FALSIFIED_POSITION_BIAS",
        )
        self.assertAlmostEqual(
            inv["kill_gates"][
                "G1_OPPOSITE_SIGNAL_SURVIVES_POSITION_DECONFOUND"
            ]["posnorm_top5_vs_bot5_ratio"],
            2.393,
            places=3,
        )

    def test_sha256sums_manifest(self) -> None:
        """Verify every file listed in ``SHA256SUMS.txt`` matches its hash."""
        manifest = ROOT / "SHA256SUMS.txt"
        self.assertTrue(manifest.is_file())
        lines = [
            ln.strip()
            for ln in manifest.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertGreaterEqual(len(lines), 8)
        for ln in lines:
            expected_sha, rel = ln.split(None, 1)
            actual = hashlib.sha256(
                (ROOT / rel.strip()).read_bytes()
            ).hexdigest()
            self.assertEqual(actual, expected_sha, f"SHA mismatch on {rel}")


if __name__ == "__main__":
    unittest.main()
