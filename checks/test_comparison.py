import unittest


class Comparison(unittest.TestCase):
    def test_predictions_react_only_to_allowed_fields_and_scoring_can_be_overridden(self):
        from campuspause.comparison import compare

        f = {"profile": "low", "q4": 2, "q2": 2, "q3": 3, "q5": 2, "q6_7": 2, "q6_6": 3}
        a = compare(f)
        b = compare(dict(f, q5=5, q3=5, q6_6=5))
        for name in ("off", "light", "smooth", "three"):
            self.assertEqual(a[name], b[name])
        self.assertNotAlmostEqual(a["full"]["p"], b["full"]["p"])
        self.assertAlmostEqual(a["light"]["p"], 0.48272951)
        self.assertAlmostEqual(a["full"]["p"], 0.49162261)
        strong = compare(dict(f, q2=5, q3=5, q5=5))
        self.assertNotEqual(strong["three"]["p"], a["three"]["p"])
        self.assertEqual(strong["light"]["first"], "short_walk")
        self.assertEqual(strong["full"]["first"], "long_walk")
        self.assertEqual(strong["light"]["override"], "long_walk")
        self.assertEqual(strong["full"]["wet"], "stretch")
        self.assertEqual(strong["full"]["returns"]["wet"], "17:10")
        for changed in [{"pid": "bad"}, {"profile": "personal"}, {"q4": True}, {"q5": 6}, {"q6_7": "a"}]:
            with self.assertRaises(ValueError):
                compare(dict(f, **changed))

    def test_control_covers_every_fixed_history_and_b3_input(self):
        from campuspause.comparison import control_table

        data = control_table()
        self.assertEqual(data["model"], "residual_B3_28_day")
        self.assertEqual(
            set(data["cases"]),
            {
                f"{profile}-{q4}-{q2}-{duration}"
                for profile in ("low", "steady")
                for q4 in range(1, 6)
                for q2 in range(1, 6)
                for duration in range(1, 7)
            },
        )
        self.assertTrue(all(0 <= p <= 1 for p in data["cases"].values()))
