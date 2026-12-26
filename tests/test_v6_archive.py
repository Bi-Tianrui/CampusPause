"""Only the 16 required reference fits may be requested in a clean checkout."""

import unittest


class Reference(unittest.TestCase):
    def test_reference_scope_and_order(self):
        from energy.v6.archive import reference_jobs

        rows = reference_jobs()
        self.assertEqual(len(rows), 16)
        self.assertEqual(
            {(policy, fold, spec.name) for policy, fold, spec in rows},
            {
                ("main", fold, f"residual_{g}_28_day")
                for g in ("Q1", "F6")
                for fold in ("G1", "G2", "G3", "G4", "G5", "T1", "T2", "T3")
            },
        )
