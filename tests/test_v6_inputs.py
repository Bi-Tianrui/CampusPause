import hashlib
from pathlib import Path
import tempfile
import unittest

from energy.source import REV, REPO


class SleepAccess(unittest.TestCase):
    def test_unknown_ids_never_cause_a_request_even_with_a_plausible_filename(self):
        from energy.v6.acquire import select_sleep, fetch_one, SLEEP

        sha = "0" * 40
        info = [
            dict(name=k + ".csv", path=f"{SLEEP}/{k}.csv", type="file", sha=sha)
            for k in ("abc", "def")
        ]
        allowed = select_sleep(info, {"abc": sha})
        self.assertEqual(allowed, {"abc": sha})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                fetch_one(
                    "def", allowed, Path(tmp), get=lambda url: self.fail("disallowed network")
                )
            self.assertFalse(list(Path(tmp).iterdir()))
        info[0]["path"] += "/../other"
        with self.assertRaises(ValueError):
            select_sleep(info, {"abc": sha})

    def test_pinned_git_and_large_file_checks_run_again_offline(self):
        from energy.v6.acquire import fetch_one

        data = (
            b"local_start_date_time,local_end_date_time,is_main_sleep,minutes_asleep,efficiency\n"
        )
        oid = hashlib.sha256(data).hexdigest()
        blob = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(data)}\n".encode()
        info = {"abc": hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()}

        def get(url):
            self.assertIn(f"{REPO}/{REV}/Cleaned_Raw_Data/Fitbit/Sleep_Summary/abc.csv", url)
            return blob if url.startswith("https://raw.") else data

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertTrue(fetch_one("abc", info, folder, get=get)["lfs"])
            (folder / "abc.csv").write_bytes(data + b"changed")
            with self.assertRaises(ValueError):
                fetch_one("abc", info, folder, offline=True)


class DiaryTraining(unittest.TestCase):
    def test_all_extensions_and_history_stop_before_the_prediction_day(self):
        import pandas as pd
        from energy.v6.data import build_features

        daily = pd.DataFrame(
            dict(
                pid=["p"] * 9,
                day=pd.date_range("2022-01-01", periods=9),
                q4=[2] * 7 + [3, 1],
                q2=3,
                q3=2,
                q5=3,
                q6_6=2,
                q6_7=3,
                q7=[1] * 8 + [5],
                q8=3,
                q9=1,
            )
        )
        keys = daily.iloc[[-1]][["pid", "day"]].reset_index(drop=True)
        daily.loc[:4, "q3"] = float("nan")
        a = build_features(daily, keys)
        self.assertEqual(a.complete.tolist(), [2])
        self.assertEqual(a.frames["F9"]["q7"].tolist(), [1])
        self.assertEqual(a.frames["Q1"]["q4"].tolist(), [3])
        daily.loc[8, ["q3", "q4", "q7"]] = 4
        b = build_features(daily, keys)
        for k in a.frames:
            pd.testing.assert_frame_equal(a.frames[k], b.frames[k])


class SleepWindows(unittest.TestCase):
    def test_waking_date_sync_seconds_and_future_records(self):
        from energy.v6.sleep import clean_main, snapshot
        import pandas as pd

        keys = pd.DataFrame(
            dict(
                pid=["p", "p", "p", "p", "q"],
                day=pd.to_datetime(
                    ["2022-01-18", "2022-01-19", "2022-01-20", "2022-01-21", "2022-01-18"]
                ),
            )
        )

        def row(day, when, mins=400, main=True):
            end = pd.Timestamp("2022-01-%02d %s" % (day, when))
            return dict(
                pid="p",
                local_end_date_time=end,
                is_main_sleep=main,
                minutes_asleep=mins,
                minutes_in_bed=mins + 10,
                efficiency=90,
                local_date_time=end.normalize(),
                local_start_date_time=end - pd.Timedelta(minutes=mins + 10),
            )

        records = [
            row(3, "08:00", 800),
            row(4, "08:00", 360),
            row(6, "09:45", 400),
            row(7, "08:30", 420),
            row(18, "08:30", 450),
            row(18, "08:30", 450),
            row(19, "08:30:01"),
            row(20, "12:15"),
            row(21, "07:00", 0),
            row(21, "08:00", 400, False),
        ]
        clean, _ = clean_main(pd.DataFrame(records))
        a = snapshot(clean, keys, {"p"}, 9, 30)
        self.assertEqual(a.ok.tolist(), [True, False, False, False, False])
        self.assertEqual(a.reason.tolist(), ["ready", "delay", "late", "invalid", "no_file"])
        self.assertEqual(a.values.loc[0, "n_history"], 3)
        self.assertEqual(a.values.loc[0, "delta_sleep"], 50)
        self.assertEqual(a.values.loc[0, "delta_wake"], 0)
        b = snapshot(clean, keys, {"p"}, 12, 30)
        self.assertEqual(b.ok.tolist(), [True, True, False, False, False])
        # The 11:00 observation overlaps the 08:30 one but was not available at 09:00.
        clean, _ = clean_main(pd.DataFrame(records + [row(18, "11:00", 500)]))
        self.assertTrue(snapshot(clean, keys, {"p"}, 9, 30).ok[0])
        self.assertEqual(snapshot(clean, keys, {"p"}, 12, 30).reason[0], "conflict")
