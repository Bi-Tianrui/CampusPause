"""Arithmetic tests use only hypothetical minutes and synthetic weather."""

from unittest import TestCase
from random import Random
from campuspause.planning import plan, needs_weather
from campuspause.clock import clock, minutes
from campuspause.itinerary import merge_costs, question


class Itinerary(TestCase):
    def make(self, **changes):
        facts = dict(
            start="15:00",
            end="16:30",
            activity="swim",
            pool="open",
            duration=30,
            travel=24,
            prep=15,
            legs=dict(outbound=9, inbound=15, before=5, after=10),
            exclusive=True,
        )
        facts.update(changes)
        return facts

    def compute(self, **changes):
        return plan(self.make(**changes), {"short_first": True}, {"wet": False})

    def test_asymmetry_and_latest(self):
        p = self.compute(buffer=7, latest="leave")
        first = p["first"]
        self.assertEqual([i["minutes"] for i in first["timeline"]], [9, 5, 30, 10, 15])
        self.assertEqual(first["activity_start"], "15:14")
        self.assertEqual(first["activity_end"], "15:44")
        self.assertEqual(first["return_at"], "16:09")
        self.assertEqual(first["latest_depart"], "15:14")
        self.assertEqual(first["latest_leave"], "16:08")
        self.assertEqual(first["spare"], 14)
        self.assertEqual(first["total"], 69)

    def test_pool_gates_whole_visit(self):
        hours = {"start": "15:22", "end": "16:12"}
        first = self.compute(pool_hours=hours)["first"]
        self.assertEqual(first["wait"], 13)
        self.assertEqual(first["timeline"][0]["start"], "15:13")
        self.assertEqual(first["activity_start"], "15:27")
        self.assertEqual(first["return_at"], "16:22")
        self.assertEqual(first["spare"], 8)
        self.assertEqual(first["latest_leave"], "16:12")
        fail = self.compute(pool_hours=dict(hours, end="16:06"))
        self.assertIsNone(fail["first"])
        self.assertIn("开放", fail["excluded"][0]["reason"])

    def test_venue_and_disjoint_slots(self):
        # The longer gap is outside opening hours, but a shorter later one fits.
        agenda = {"blocks": [dict(name="例会", start="16:30", end="17:00")]}
        p = self.compute(end="18:15", pool_hours={"start": "17:10", "end": "18:00"}, agenda=agenda)
        self.assertEqual(p["first"]["timeline"][0]["start"], "17:01")
        self.assertEqual(p["first"]["return_at"], "18:10")
        segments = p["agenda"]["segments"]
        self.assertEqual(sum(i["minutes"] for i in segments), 195)
        occupied = next(i for i in segments if i["type"] == "activity")
        self.assertEqual(occupied["minutes"], 69)
        self.assertEqual(occupied["start"], "17:01")

    def test_backup_pool_in_another_gap(self):
        facts = dict(
            start="09:00",
            end="12:00",
            activity="read",
            duration=150,
            alternative="swim",
            alternative_costs=dict(duration=35, travel=10, prep=5),
            pool="open",
            pool_hours=dict(start="11:00", end="12:00"),
            agenda={"blocks": [dict(name="组会", start="10:30", end="11:00")]},
            exclusive=True,
        )
        p = plan(facts, None, None)
        self.assertEqual(p["first"]["return_at"], "11:50")
        self.assertEqual(p["agenda"]["slot_start"], "11:00")
        facts["alternative_costs"]["shorter"] = 15
        facts["pool_hours"]["start"] = "10:00"
        self.assertEqual(plan(facts, None, None)["first"]["duration"], 35)
        facts.update(duration=80)
        self.assertEqual(plan(facts, None, None)["first"]["kind"], "read")
        facts.update(activity="run", duration=35)
        self.assertEqual(plan(facts, None, {"wet": True})["first"]["kind"], "swim")
        self.assertEqual(plan(facts, None, {"wet": False})["first"]["kind"], "run")

    def test_declined_venue_cannot_choose_the_gap(self):
        f = self.make(
            start="09:00",
            end="12:00",
            pool_hours=dict(start="11:00", end="12:00"),
            duration=30,
            travel=10,
            prep=5,
            legs={},
            agenda={"blocks": [dict(name="组会", start="10:30", end="11:00")]},
            place="outside_only",
            alternative="run",
            alternative_costs=dict(duration=55),
        )
        self.assertTrue(needs_weather(f))
        self.assertEqual(plan(f, None, {"wet": False})["first"]["return_at"], "10:15")
        f.update(
            place="any", avoid=["swim"], alternative="read", alternative_costs=dict(duration=80)
        )
        self.assertEqual(plan(f, None, None)["first"]["return_at"], "10:20")

    def test_latest_demands_a_complete_budget(self):
        f = self.make(activity="read", latest="leave", legs={"outbound": 6}, travel=None)
        self.assertIn("返程", question(f))
        self.assertIn(
            "返程",
            question(
                self.make(latest="depart", pool_hours=dict(start="15:00", end="16:00"), legs={})
            ),
        )
        follow = merge_costs(f, {"legs": {"inbound": 11}})
        self.assertEqual(follow["travel"], 17)
        self.assertIsNone(question(follow))
        self.assertNotIn("outbound", merge_costs(follow, {"travel": 22}).get("legs", {}))
        self.assertIn(
            "去程", question(self.make(activity="walk", latest="depart", travel=None, legs={}))
        )
        self.assertIsNone(question(self.make(legless=True, latest="depart", travel=0, legs={})))

    def test_only_named_substitutions(self):
        p = self.compute(end="16:00", shorter=20)
        self.assertEqual(p["first"]["duration"], 20)
        self.assertEqual(p["excluded"][0]["shortage"], 9)
        self.assertIsNone(self.compute(end="16:00")["first"])
        self.assertFalse(needs_weather(self.make(end="15:50", activity="run", shorter=15)))
        facts = dict(
            activity="walk",
            walk_minutes={"short_walk": 13, "long_walk": 23},
            walk_choices=["long_walk", "short_walk"],
            legs={},
            travel=8,
            prep=0,
            duration=None,
        )
        a = self.compute(**facts)
        self.assertEqual((a["first"]["duration"], a["backup"]["duration"]), (23, 13))
        self.assertFalse(a["changed_by_model"])
        b = self.compute(**facts, end="15:30")
        self.assertEqual(b["first"]["duration"], 13)
        self.assertFalse(b["changed_by_model"])

    def test_invalid_inputs(self):
        for patch in (
            dict(legs={"outbound": -1, "inbound": 25}),
            dict(shorter=0),
            dict(legs={"before": True, "after": 14}),
            dict(legs={"outbound": 1, "inbound": 9}),
            dict(pool_hours=dict(start="19:20", end="11:11")),
            dict(walk_minutes={"read": 4}),
            dict(walk_choices=["study"]),
        ):
            with self.subTest(patch):
                with self.assertRaises(ValueError):
                    self.compute(**patch)

    def test_generated_day_budgets(self):
        rng = Random(81103)
        for _ in range(550):
            t = rng.randint(570, 1160)
            length = rng.randint(15, 175)
            out, back, prep, post, reserve = (rng.randint(0, 20) for j in range(5))
            d = rng.randint(5, 75)
            op = t + rng.randint(-10, 35)
            close = op + rng.randint(1, 130)
            p = self.compute(
                start=clock(t),
                end=clock(t + length),
                travel=out + back,
                prep=prep + post,
                duration=d,
                buffer=reserve,
                legs=dict(outbound=out, inbound=back, before=prep, after=post),
                pool_hours=dict(start=clock(op), end=clock(close)),
            )
            # Independent brute-force oracle. Neither waiting nor the margin is exercise.
            ok = [
                i
                for i in range(t, t + length)
                if i + out >= op
                and i + out + prep + d + post <= close
                and i + out + prep + d + post + back + reserve <= t + length
            ]
            first = p["first"]
            self.assertEqual(bool(first), bool(ok))
            if ok:
                self.assertEqual(minutes(first["timeline"][0]["start"]), min(ok))
                self.assertEqual(minutes(first["latest_depart"]), max(ok))
                self.assertEqual(minutes(first["latest_leave"]), max(ok) + out + prep + d + post)
                self.assertEqual(first["total"] + first["spare"] + first["wait"] + reserve, length)
